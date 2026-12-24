# The pairwise sentence generator of run_ce.py (MultiRC/FEVER), with BERT or with a
# public relevance model as its encoder: frozen, fine-tuned, or ranking by its own score
import json
import os
import sys

import numpy as np
import pytest
import torch

import datasets_ce
import run_ce

from conftest import FILLER, NEGATIVE, POSITIVE, load_script

MAX_LENGTH = 64


def write_split(path, rng, num_documents):
    # [sentences, label, annotated sentences, query]; some documents are cut off by MAX_LENGTH
    with open(path, "w") as f:
        for i in range(num_documents):
            label = i % 2
            sentences = [rng.choice(FILLER, size = rng.integers(3, 9)).tolist() for _ in range(rng.integers(2, 14))]
            evidence = int(rng.integers(len(sentences)))
            sentences[evidence][0] = str(rng.choice(POSITIVE if label else NEGATIVE))
            f.write(json.dumps([sentences, label, [evidence], ["was", "the", "movie", "good"]]) + "\n")


@pytest.fixture(autouse = True)
def load_in_this_process(monkeypatch):
    # macOS starts a new Python process for every data loader worker, which takes seconds each time
    loader = datasets_ce.DataLoader
    monkeypatch.setattr(datasets_ce, "DataLoader", lambda **options: loader(**{**options, "num_workers": 0}))


@pytest.fixture(scope = "module")
def ce_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("ce")
    rng = np.random.default_rng(0)
    for split, size in [("train", 48), ("valid", 16), ("test", 24)]:
        write_split(path / f"{split}.jsonl", rng, size)
    return str(path)


@pytest.fixture(scope = "module")
def ranker_path(tmp_path_factory, model_path):
    # a tiny cross-encoder with one output, smaller than the predictor's encoder
    from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification
    path = tmp_path_factory.mktemp("tiny_ranker")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.save_pretrained(path)
    torch.manual_seed(3)
    BertForSequenceClassification(BertConfig(
        vocab_size = len(tokenizer), hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 2, intermediate_size = 32,
        max_position_embeddings = 128, num_labels = 1)).save_pretrained(path)
    return str(path)


def run(monkeypatch, model_path, ce_path, save_path, *argv, train = True):
    argv = ["run_ce", "--evaluate", "--device", "cpu", "--model", model_path, "--data_path", ce_path, "--save_path", save_path,
            "--max_length", MAX_LENGTH, "--batch_size", 8, "--selection_method", "sentences", "--seed", 1, "--num_epochs", 2,
            "--validations_per_epoch", 1, "--generator", "pairwise", *(["--train"] if train else []), *argv]
    monkeypatch.setattr(sys, "argv", [str(arg) for arg in argv])
    run_ce.main(run_ce.parse_args())


def load(save_path, name):
    with open(os.path.join(save_path, name)) as f:
        return json.load(f)


def generator_state(save_path):
    return torch.load(os.path.join(save_path, "checkpoints", "bb_model.pt"))


def same(state, reference, prefix):
    return all(torch.equal(state[f"{prefix}{key}"], value) for key, value in reference.items())


@pytest.fixture(scope = "module")
def ranker(ranker_path):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(ranker_path).eval()


@pytest.mark.parametrize("frozen", [True, False])
def test_encoder_is_trained_only_if_not_frozen(monkeypatch, tmp_path, model_path, ce_path, ranker_path, ranker, frozen):
    # a high rate, so that every trained weight moves within the 12 updates
    run(monkeypatch, model_path, ce_path, tmp_path, "--pair_encoder", ranker_path, "--bb_lr", 1e-3, "--bb_head_lr", 1e-2,
        *(["--freeze_encoder_bb"] if frozen else []))
    state = generator_state(tmp_path)
    assert same(state, ranker.base_model.state_dict(), "encoder.") == frozen
    # the relevance model's own score is kept, and never trained
    assert same(state, ranker.classifier.state_dict(), "relevance.")
    results = load(tmp_path, "results.json")
    assert 0 <= results["rationales"]["micro"]["F1"] <= 1 and len(load(tmp_path, "per_example.json")["pred"]) == 24


def test_learning_rates(model_path, ranker_path, ce_path):
    generator = make_generator(model_path, ranker_path, freeze_encoder = False)
    groups = run_ce.generator_parameters(generator, 2e-5, 1e-3)
    heads = {id(param) for module in (generator.token_predictor, generator.predictor) for param in module.parameters()}
    assert [group["lr"] for group in groups] == [2e-5, 1e-3]
    assert {id(param) for param in groups[1]["params"]} == heads
    assert len(groups[0]["params"]) + len(groups[1]["params"]) == len(list(generator.parameters()))
    # without a separate rate, the optimizer gets the parameters as before
    assert [id(p) for p in run_ce.generator_parameters(generator, 2e-5)] == [id(p) for p in generator.parameters()]


def make_generator(model_path, ranker_path, **options):
    from models_ce import PairwiseSentenceGenerator, TopkSentenceSelector
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return PairwiseSentenceGenerator(2, model_path, tokenizer, TopkSentenceSelector(0.2, MAX_LENGTH, tokenizer.pad_token_id, "cpu"),
                                     pair_encoder = ranker_path, **options)


def test_plain_bert_generator_without_the_new_options(model_path, ce_path):
    # frozen_x: a frozen BERT and two linear layers, recomputed here from its parts
    from models_ce import PairwiseSentenceGenerator, TopkSentenceSelector
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    generator = PairwiseSentenceGenerator(2, model_path, tokenizer, TopkSentenceSelector(0.2, MAX_LENGTH, tokenizer.pad_token_id, "cpu")).eval()
    bert = AutoModel.from_pretrained(model_path).eval()
    # (the tiny model is saved without a pooler, which frozen_x does not use)
    assert same(generator.state_dict(), {key: value for key, value in bert.state_dict().items() if not key.startswith("pooler.")}, "encoder.")
    assert {key.split(".")[0] for key in generator.state_dict()} == {"encoder", "token_predictor", "predictor"}
    assert not any(param.requires_grad for param in generator.encoder.parameters())
    batch = next(iter(datasets_ce.DataLoaderFactory(ce_path, 0, 8, tokenizer, MAX_LENGTH, shuffle = False).create_dataloader("test", False)))
    with torch.no_grad():
        predictions, attention = generator(batch)
        for i, query in enumerate(batch.examples.queries):
            token_sentences = generator.selector.map_to_tokens_from_batch(batch, i)
            visible = sorted(set(token_sentences[token_sentences >= 0].tolist()))
            sentences = [[w for w, s in zip(batch.examples.evidences[i], batch.sentence_mask[i]) if s == sentence] for sentence in visible]
            pairs = tokenizer(text = [query] * len(visible), text_pair = sentences, is_split_into_words = True, truncation = True,
                              max_length = 128, padding = True, return_tensors = "pt")
            states = bert(**pairs).last_hidden_state[:, 0]
            weights = torch.softmax(generator.token_predictor[1](states).squeeze(-1), 0)
            assert torch.allclose(predictions[i], torch.softmax(generator.predictor[1](weights @ states), -1), atol = 1e-5)
            # every token carries the attention of its sentence, and nothing else gets any
            expected = torch.zeros(attention.shape[1])
            for position, sentence in enumerate(token_sentences.tolist()):
                if sentence >= 0:
                    expected[batch.evidences_start_no_cls(i) + position] = weights[visible.index(sentence)]
            assert torch.allclose(attention[i, :, 0], expected, atol = 1e-5)


def test_untrained_ranking_is_the_public_models_score(monkeypatch, tmp_path, model_path, ce_path, ranker_path, ranker):
    # one run with a trained ranking, evaluated again with the model's own score ("relevance" probe),
    # and one that never trains the ranking
    trained, probe, untrained = tmp_path / "trained", tmp_path / "probe", tmp_path / "untrained"
    options = ["--pair_encoder", ranker_path, "--freeze_encoder_bb", "--bb_head_lr", 1e-2]
    run(monkeypatch, model_path, ce_path, trained, *options)
    probe.mkdir()
    os.symlink(trained / "checkpoints", probe / "checkpoints")
    run(monkeypatch, model_path, ce_path, probe, *options, "--pair_scorer", "relevance", train = False)
    run(monkeypatch, model_path, ce_path, untrained, *options, "--pair_scorer", "relevance")

    # the expected selection, computed here from the public model alone
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ranker_path)
    hits, selected = [], []
    with open(os.path.join(ce_path, "test.jsonl")) as f:
        for line in f:
            sentences, _, evidence, query = json.loads(line)
            # sentences with a word inside the joint input: [CLS] query [SEP] document [SEP]
            space, visible = MAX_LENGTH - len(query) - 3, []
            for i, sentence in enumerate(sentences):
                if space <= 0:
                    break
                visible.append(i)
                space -= len(tokenizer(sentence, is_split_into_words = True, add_special_tokens = False).input_ids)
            pairs = tokenizer(text = [query] * len(visible), text_pair = [sentences[i] for i in visible], is_split_into_words = True,
                              padding = True, return_tensors = "pt")
            with torch.no_grad():
                scores = ranker(**pairs).logits.squeeze(-1)
            k = max(1, int(round(0.2 * len(visible))))
            top = {visible[i] for i in scores.topk(k).indices.tolist()}
            hits.append(len(top & set(evidence)))
            selected.append(k)
    for path in (probe, untrained):
        per_example = load(path, "per_example.json")
        assert per_example["num_selected"] == selected and per_example["tp"] == hits
    assert "token_predictor.1.weight" in generator_state(untrained)


def test_pairs_keep_their_order(model_path, ranker_path):
    # chunks are sorted by length inside encode_pairs; 150 pairs make three chunks
    generator = make_generator(model_path, ranker_path, scorer = "relevance").eval()
    rng = np.random.default_rng(0)
    sentences = [rng.choice(FILLER, size = rng.integers(1, 40)).tolist() for _ in range(150)]
    queries, device = [["was", "the", "movie", "good"]] * 150, torch.device("cpu")
    states, scores = generator.encode_pairs(queries, sentences, device)
    single = [generator.encode_pairs(queries[:1], [sentence], device) for sentence in sentences]
    assert torch.allclose(states, torch.cat([state for state, _ in single]), atol = 1e-5)
    assert torch.allclose(scores, torch.cat([score for _, score in single]), atol = 1e-5)


def test_relevance_score_has_no_dropout_in_training(model_path, ranker_path):
    fixed = make_generator(model_path, ranker_path, scorer = "relevance").train()
    trained = make_generator(model_path, ranker_path).train()
    pairs = [["was", "the", "movie", "good"]] * 3, [["the", "plot", "was", "bad"], ["great", "actor"], ["a", "story"]]
    device = torch.device("cpu")
    assert not fixed.encoder.training and fixed.predictor.training and trained.encoder.training
    assert torch.equal(fixed.encode_pairs(*pairs, device)[1], fixed.encode_pairs(*pairs, device)[1])
    assert not torch.equal(trained.encode_pairs(*pairs, device)[0], trained.encode_pairs(*pairs, device)[0])


def test_gradients_reach_a_fine_tuned_encoder_only_in_training(model_path, ranker_path):
    pairs = [["was", "the", "movie", "good"]] * 2, [["the", "plot", "was", "bad"], ["great", "actor"]]
    device = torch.device("cpu")
    tuned = make_generator(model_path, ranker_path, freeze_encoder = False)
    assert tuned.encode_pairs(*pairs, device)[0].requires_grad
    with torch.no_grad():
        assert not tuned.encode_pairs(*pairs, device)[0].requires_grad
    assert not make_generator(model_path, ranker_path).encode_pairs(*pairs, device)[0].requires_grad


def test_invalid_options(monkeypatch, tmp_path, model_path, ce_path, ranker_path):
    with pytest.raises(ValueError):
        make_generator(model_path, ranker_path, freeze_encoder = False, scorer = "relevance")
    with pytest.raises(ValueError):
        # a model with two outputs has no single relevance score
        make_generator(model_path, model_path)
    with pytest.raises(ValueError):
        run(monkeypatch, model_path, ce_path, tmp_path, "--generator", "joint", "--pair_encoder", ranker_path)


def test_paused_run_equals_an_uninterrupted_one(monkeypatch, tmp_path, model_path, ce_path, ranker_path):
    options = ["--pair_encoder", ranker_path, "--bb_lr", 1e-3, "--bb_head_lr", 1e-2, "--patience", 2]
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    run(monkeypatch, model_path, ce_path, whole, *options)
    # pause after a few batches of the first and of the second epoch
    clock = run_ce.time.time
    for batches in (3, 5):
        calls = iter(range(10 ** 6))
        # every batch asks for the time once with --pause_at alone
        monkeypatch.setattr(run_ce.time, "time", lambda: 0 if next(calls) < batches else 100)
        with pytest.raises(SystemExit) as stop:
            run(monkeypatch, model_path, ce_path, parts, *options, "--pause_at", 50)
        assert stop.value.code == run_ce.PAUSED
        monkeypatch.setattr(run_ce.time, "time", clock)
    run(monkeypatch, model_path, ce_path, parts, *options)
    for name in ("results.json", "per_example.json"):
        assert load(whole, name) == load(parts, name)
    assert load(whole, "checkpoints/metrics.json") == load(parts, "checkpoints/metrics.json")
    first, second = generator_state(whole), generator_state(parts)
    assert all(torch.equal(first[key], second[key]) for key in first)


@pytest.fixture
def kaggle(tmp_path, monkeypatch):
    script = load_script("kaggle_run", "kaggle_run.py")
    for name, value in [("OUT", str(tmp_path / "runs")), ("DATA_DIR", str(tmp_path / "data")), ("INPUTS", str(tmp_path / "input")),
                        ("BATCH", 16)]:
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(script, "clone", lambda: None)
    script.calls = []
    monkeypatch.setattr(script, "python", lambda name, *args, ok_codes = (0,): script.calls.append([name, *map(str, args)]) or 0)
    for dataset in ("multirc", "fever", "hatexplain"):
        path = tmp_path / "data" / dataset / "word_statistics"
        path.mkdir(parents = True)
        (path / "train_replacement_probs.pkl").write_bytes(b"")
    return script


def parsed(call, module):
    # the options as the training script reads them
    argv, sys.argv = sys.argv, call
    try:
        return vars(module.parse_args())
    finally:
        sys.argv = argv


@pytest.mark.parametrize("dataset", ["multirc", "fever"])
def test_kaggle_stages(kaggle, dataset):
    kaggle.DATASET = dataset
    kaggle.run("rel_frozen", "rel_tuned", "rel_untrained")
    frozen, tuned, untrained = [parsed(call, run_ce) for call in kaggle.calls]
    differ = lambda a, b: {key for key in a if a[key] != b[key]} - {"save_path", "pause_at"}
    # the decisive comparison changes one thing
    assert differ(frozen, tuned) == {"freeze_encoder_bb"} and frozen["freeze_encoder_bb"]
    assert differ(frozen, untrained) == {"pair_scorer"} and untrained["pair_scorer"] == "relevance"
    assert frozen["pair_revision"] == kaggle.REL_REVISION and frozen["bb_head_lr"] == 1e-3 and frozen["bb_lr"] == 2e-5
    assert (frozen["batch_size"], frozen["num_epochs"], frozen["patience"], frozen["validations_per_epoch"]) == (16, 5, 2, 1)
    assert os.path.basename(frozen["save_path"]) == f"{dataset}_rel_frozen_seed1"


def test_kaggle_hatexplain_stages(kaggle):
    import run_words
    kaggle.DATASET = "hatexplain"
    kaggle.run("frozen", "frozen_lr", "frozen_lr@w3")
    old, new, phrases = [parsed(call, run_words) for call in kaggle.calls]
    differ = lambda a, b: {key for key in a if a[key] != b[key]} - {"save_path"}
    assert differ(old, new) == {"bb_lr"} and new["bb_lr"] == 1e-3 and new["freeze_encoder_bb"]
    assert differ(new, phrases) == {"selection_window"} and phrases["selection_window"] == 3
    names = [os.path.basename(options["save_path"]) for options in (old, new, phrases)]
    assert names == ["hatexplain_frozen_e30_seed1", "hatexplain_frozen_lr_e30_seed1", "hatexplain_frozen_lr_w3_e30_seed1"]


def test_kaggle_probes_of_a_relevance_run(kaggle, tmp_path):
    # the probes rebuild the generator from the run's config, and only frozen, trained rankings are also
    # evaluated with the public model's own score
    kaggle.DATASET = "multirc"
    kaggle.run("rel_frozen", "rel_tuned", "rel_untrained", "frozen_x")
    options = {os.path.basename(config["save_path"]): config for config in (parsed(call, run_ce) for call in kaggle.calls)}
    for name, config in options.items():
        path = tmp_path / "runs" / name
        (path / "checkpoints").mkdir(parents = True)
        for model in ("bb_model.pt", "rp_model.pt"):
            (path / "checkpoints" / model).write_bytes(b"")
        (path / "config.json").write_text(json.dumps(config))
        (path / "results.json").write_text(json.dumps({"accuracy": 0.5, "rationales": {"micro": {"prec": 0.5, "rec": 0.5, "F1": 0.5}}}))
    kaggle.calls.clear()
    kaggle.run("probe")
    probes = {os.path.basename(config["save_path"]): config for config in (parsed(call, run_ce) for call in kaggle.calls)}
    assert sorted(probes) == ["multirc_frozen_x_seed1__random", "multirc_rel_frozen_seed1__random", "multirc_rel_frozen_seed1__relevance",
                              "multirc_rel_tuned_seed1__random", "multirc_rel_untrained_seed1__random"]
    assert probes["multirc_rel_frozen_seed1__relevance"]["pair_scorer"] == "relevance"
    for name, config in probes.items():
        trained = options[name.split("__")[0]]
        same_options = ["generator", "pair_encoder", "pair_revision", "freeze_encoder_bb", "pair_max_length"]
        assert [config[key] for key in same_options] == [trained[key] for key in same_options]
        assert config["random_selection"] == name.endswith("__random") and not config["train"]


def test_kaggle_continued_session_does_not_probe_probes(kaggle, tmp_path):
    # part 1 finished and probed rel_frozen but paused rel_tuned; its probe folders link to the checkpoints
    kaggle.DATASET = "fever"
    kaggle.run("rel_frozen")
    config = parsed(kaggle.calls[0], run_ce)
    results = json.dumps({"accuracy": 0.5, "rationales": {"micro": {"prec": 0.5, "rec": 0.5, "F1": 0.5}}})
    runs = tmp_path / "input" / "notebook" / "runs"
    for name in ("fever_rel_frozen_seed1", "fever_rel_tuned_seed1"):
        (runs / name / "checkpoints").mkdir(parents = True)
        for model in ("bb_model.pt", "rp_model.pt"):
            (runs / name / "checkpoints" / model).write_bytes(b"")
        (runs / name / "config.json").write_text(json.dumps(config))
    (runs / "fever_rel_frozen_seed1" / "results.json").write_text(results)
    (runs / "fever_rel_tuned_seed1" / "checkpoints" / "resume.pt").write_bytes(b"")
    probe = runs / "probe" / "fever_rel_frozen_seed1__random"
    probe.mkdir(parents = True)
    (probe / "results.json").write_text(results)
    os.symlink(runs / "fever_rel_frozen_seed1" / "checkpoints", probe / "checkpoints")
    kaggle.calls.clear()
    kaggle.run("restore", "probe")
    # only the probe that part 1 had not run; rel_tuned is still paused
    assert [os.path.basename(parsed(call, run_ce)["save_path"]) for call in kaggle.calls] == ["fever_rel_frozen_seed1__relevance"]
