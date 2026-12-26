import hashlib
import os
import shutil

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, BertConfig, BertForMaskedLM

import averaging
import run_words
from averaging import AveragedGenerator, train_alone
from models import BlackBoxPredictor

import test_pairwise
from test_pairwise import ce_path
from test_pipeline import common, load, run


@pytest.fixture(scope = "module")
def data(tmp_path_factory, data_path):
    path = tmp_path_factory.mktemp("averaging") / "data"
    shutil.copytree(data_path, path)
    return str(path)


@pytest.fixture(scope = "module")
def small_model_path(tmp_path_factory, model_path):
    # another encoder with the same vocabulary
    path = tmp_path_factory.mktemp("smaller_bert")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.save_pretrained(path)
    torch.manual_seed(1)
    BertForMaskedLM(BertConfig(vocab_size = len(tokenizer), hidden_size = 16, num_hidden_layers = 1, num_attention_heads = 2,
                               intermediate_size = 32, max_position_embeddings = 64)).save_pretrained(path)
    return str(path)


@pytest.fixture(scope = "module")
def generators(tmp_path_factory, data, model_path, small_model_path):
    # two generators trained alone, one of them with a smaller encoder
    paths = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        for seed, options in [(1, []), (2, ["--generator_model", small_model_path])]:
            paths.append(str(tmp_path_factory.mktemp("generators") / f"alone_seed{seed}"))
            run(run_words, monkeypatch, "--train", "--evaluate", "--generator_only", "--num_epochs", 2, "--seed", seed, "--bb_lr", 1e-3,
                "--mask_special_tokens", "--save_attention", *options, *common(model_path, data, paths[-1]))
    return paths


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_generator_alone_has_no_predictor(generators):
    for path in generators:
        assert os.listdir(os.path.join(path, "checkpoints")).count("rp_model.pt") == 0
        results = load(path, "results.json")
        assert results["accuracy"] is None and results["comp_suff"] is None
        assert 0 <= results["accuracy_attention_predictor"] <= 1 and 0 <= results["rationales"]["micro"]["F1"] <= 1
        metrics = load(os.path.join(path, "checkpoints"), "metrics.json")
        assert len(metrics) == 2 and all("rp" not in entry for entry in metrics)
        assert metrics[1]["bb"]["train_loss"] < metrics[0]["bb"]["train_loss"]


def test_averaged_run_is_the_mean_of_its_generators(monkeypatch, tmp_path, data, model_path, generators):
    before = [digest(os.path.join(path, "checkpoints", "bb_model.pt")) for path in generators]
    save_path = str(tmp_path / "average")
    run(run_words, monkeypatch, "--train", "--evaluate", "--generators", *generators, "--num_epochs", 2, "--seed", 0, "--rp_lr", 1e-3,
        "--mask_special_tokens", "--save_attention", *common(model_path, data, save_path))
    # the generators are used, not trained
    assert [digest(os.path.join(path, "checkpoints", "bb_model.pt")) for path in generators] == before
    assert sorted(os.listdir(os.path.join(save_path, "checkpoints"))) == ["metrics.json", "rp_model.pt"]
    results = load(save_path, "results.json")
    assert 0 <= results["accuracy"] <= 1 and results["comp_suff"] is not None
    metrics = load(os.path.join(save_path, "checkpoints"), "metrics.json")
    assert all("bb" not in entry for entry in metrics) and metrics[1]["rp"]["train_loss"] < metrics[0]["rp"]["train_loss"]
    average, *members = (np.load(os.path.join(path, "attention.npz")) for path in (save_path, *generators))
    np.testing.assert_allclose(average["attention"], np.mean([member["attention"] for member in members], axis = 0), atol = 1e-6)
    assert not np.allclose(members[0]["attention"], members[1]["attention"], atol = 1e-3)
    # evaluated again from its checkpoint, it gives the same results
    again = str(tmp_path / "again")
    os.makedirs(again)
    os.symlink(os.path.join(save_path, "checkpoints"), os.path.join(again, "checkpoints"))
    run(run_words, monkeypatch, "--evaluate", "--generators", *generators, "--mask_special_tokens", "--seed", 0, *common(model_path, data, again))
    assert load(again, "results.json") == results


def test_student_learns_the_mean_attention_of_its_teachers(monkeypatch, tmp_path, data, model_path, small_model_path, generators):
    before = [digest(os.path.join(path, "checkpoints", "bb_model.pt")) for path in generators]
    save_path = str(tmp_path / "student")
    options = ["--generator_only", "--imitate", *generators, "--generator_model", small_model_path, "--seed", 5, "--mask_special_tokens", "--save_attention"]
    run(run_words, monkeypatch, "--train", "--evaluate", *options, "--num_epochs", 6, "--bb_lr", 2e-3, "--bb_head_lr", 2e-2, *common(model_path, data, save_path))
    assert [digest(os.path.join(path, "checkpoints", "bb_model.pt")) for path in generators] == before
    assert os.listdir(os.path.join(save_path, "checkpoints")).count("rp_model.pt") == 0
    losses = [entry["bb"]["valid_loss"] for entry in load(os.path.join(save_path, "checkpoints"), "metrics.json")]
    assert min(losses) < 0.5*losses[0]
    # its attention is closer to the mean of the teachers than uniform attention is
    student, *teachers = (np.load(os.path.join(path, "attention.npz")) for path in (save_path, *generators))
    target = np.mean([teacher["attention"] for teacher in teachers], axis = 0)
    ends = np.cumsum(student["lengths"])
    uniform = np.concatenate([np.full(length, target[end - length:end].sum()/length) for length, end in zip(student["lengths"], ends)])
    assert np.abs(student["attention"] - target).mean() < 0.7*np.abs(uniform - target).mean()
    # it can take their place: the predictor is trained on its selections
    run(run_words, monkeypatch, "--train", "--evaluate", "--generators", save_path, "--num_epochs", 1, "--mask_special_tokens", "--save_attention", *common(model_path, data, str(tmp_path / "single")))
    np.testing.assert_allclose(np.load(tmp_path / "single" / "attention.npz")["attention"], student["attention"], atol = 1e-6)


def test_teachers_count_by_their_evidence_for_the_label(monkeypatch, tmp_path, data, model_path, small_model_path, generators):
    # the first teacher looks for class 1 only, the second for class 0 only: every text has one teacher
    seen, forward = [], AveragedGenerator.forward
    monkeypatch.setattr(AveragedGenerator, "forward", lambda self, *args, labels = None, **kwargs: seen.append((labels, forward(self, *args, labels = labels, **kwargs)[1], [
        member(*args, **kwargs)[1] for member in self.members])) or forward(self, *args, labels = labels, **kwargs))
    run(run_words, monkeypatch, "--train", "--evaluate", "--generator_only", "--imitate", *generators, "--teacher_random_positive", 0, 1, "--generator_model", small_model_path,
        "--num_epochs", 1, "--seed", 5, "--mask_special_tokens", *common(model_path, data, str(tmp_path / "student")))
    assert {int(label) for labels, _, _ in seen for label in labels} == {0, 1}
    for labels, target, members in seen:
        for i, label in enumerate(labels):
            torch.testing.assert_close(target[i], members[0 if label == 1 else 1][i], atol = 1e-6, rtol = 0)


def test_weights_of_an_average(model_path):
    torch.manual_seed(0)
    members = [BlackBoxPredictor(num_labels = 2, model = model_path, freeze_encoder = False) for _ in range(3)]
    inputs = {"input_ids": torch.tensor([[2, 6, 7, 8, 3], [2, 6, 7, 8, 3]]), "token_type_ids": torch.zeros(2, 5, dtype = torch.long), "attention_mask": torch.ones(2, 5, dtype = torch.long)}
    average = AveragedGenerator(members, [0.0, 0.75, 0.5])
    attention = [member(**inputs)[1] for member in members]
    # the same text with either label
    for labels in (torch.tensor([1, 0]), torch.tensor([0, 1])):
        result = average(**inputs, labels = labels)[1]
        for i, label in enumerate(labels):
            weights = [1.0, 0.25, 0.5] if label == 1 else [0.0, 0.75, 0.5]
            torch.testing.assert_close(result[i], sum(w*a[i] for w, a in zip(weights, attention))/sum(weights))
    with pytest.raises(ValueError, match = "labels"):
        average(**inputs)
    with pytest.raises(ValueError, match = "labels"):
        AveragedGenerator(members)(**inputs, labels = labels)
    with pytest.raises(ValueError, match = "2 shares for 3 generators"):
        AveragedGenerator(members, [0.0, 1.0])


@pytest.mark.parametrize("options, message", [(["--imitate", "somewhere"], "--generator_only"), (["--bb_head_lr", 1e-3], "--imitate"), (["--generator_only", "--bb_head_lr", 1e-3], "--imitate"),
                                              (["--generator_only", "--teacher_random_positive", 0.5], "--imitate")])
def test_student_options(monkeypatch, tmp_path, data, model_path, options, message):
    with pytest.raises(ValueError, match = message):
        run(run_words, monkeypatch, "--train", "--num_epochs", 1, *options, *common(model_path, data, str(tmp_path / "run")))


def test_imitation_loss():
    attention = torch.tensor([[[0.2], [0.3], [0.5]], [[0.1], [0.9], [0.0]]])
    assert averaging.imitation_loss(attention, attention) == 0
    target = torch.tensor([[[0.5], [0.25], [0.25]], [[0.0], [1.0], [0.0]]])
    expected = (0.5*np.log(0.5/0.2) + 0.25*np.log(0.25/0.3) + 0.25*np.log(0.25/0.5) + np.log(1/0.9))/2
    assert averaging.imitation_loss(attention, target).item() == pytest.approx(expected, rel = 1e-5)


def test_one_generator_is_averaged_with_itself(model_path):
    member = BlackBoxPredictor(num_labels = 2, model = model_path, freeze_encoder = False)
    average = AveragedGenerator([member, member])
    average.train()
    assert not any(module.training for module in average.modules())
    assert not any(param.requires_grad for param in average.parameters())
    inputs = {"input_ids": torch.tensor([[2, 6, 7, 8, 3]]), "token_type_ids": torch.zeros(1, 5, dtype = torch.long), "attention_mask": torch.ones(1, 5, dtype = torch.long)}
    for one, mean in zip(member(**inputs), average(**inputs)):
        torch.testing.assert_close(one, mean)


@pytest.mark.parametrize("masked", [True, False])
def test_every_text_is_encoded_once(model_path, masked):
    torch.manual_seed(0)
    members = [BlackBoxPredictor(num_labels = 2, model = model_path, freeze_encoder = False) for _ in range(2)]
    average, calls = AveragedGenerator(members), []
    members[0].register_forward_hook(lambda *_: calls.append(1))
    texts = [[2, 6, 7, 8, 3], [2, 9, 3], [2, 6, 7, 9, 10, 11, 3]]

    def batch(indices, length):
        ids = torch.tensor([texts[i] + [0]*(length - len(texts[i])) for i in indices])
        mask = (ids != 0).long()
        selectable = (mask.bool() & (ids != 3))[:, 1:] if masked else None
        return {"input_ids": ids, "token_type_ids": torch.zeros_like(ids), "attention_mask": mask, "selectable": selectable}

    def expected(inputs):
        with torch.no_grad():
            outputs = [member(**inputs) for member in members]
        return [torch.stack([output[i] for output in outputs]).mean(0) for i in range(2)]

    # other batches, another order and more padding
    for indices, length in [([0, 1], 5), ([2], 7), ([1, 2, 0], 7), ([1], 3), ([0], 9)]:
        inputs = batch(indices, length)
        calls.clear()
        for part, reference in zip(average(**inputs), expected(inputs)):
            torch.testing.assert_close(part, reference)
        calls_of_average = len(calls) - 1
        # padding matters only if it receives attention
        assert calls_of_average == (1 if (indices, length) in [([0, 1], 5), ([2], 7)] or not masked else 0)
    calls.clear()
    average(**batch([0], 9))
    assert calls == []


@pytest.mark.parametrize("options", [["--generator_only", "--inject_noise"], ["--generators", "somewhere", "--inject_noise"],
                                     ["--generators", "somewhere", "--generator_only"]])
def test_options_that_exclude_each_other(monkeypatch, tmp_path, data, model_path, options):
    with pytest.raises(ValueError):
        run(run_words, monkeypatch, "--train", *options, *common(model_path, data, str(tmp_path / "run")))


def test_generator_and_predictor_need_the_same_wordpieces(monkeypatch, tmp_path, data, model_path):
    other = str(tmp_path / "other_vocabulary")
    shutil.copytree(model_path, other)
    tokenizer = AutoTokenizer.from_pretrained(other)
    tokenizer.add_tokens(["documentary"])
    tokenizer.save_pretrained(other)
    with pytest.raises(ValueError, match = "vocabulary"):
        run(run_words, monkeypatch, "--train", "--generator_only", "--generator_model", other, *common(model_path, data, str(tmp_path / "run")))


def train_a_line(num_epochs = 50, patience = 2, time_limit_hours = None, valid_losses = None):
    model, saved, metrics = torch.nn.Linear(1, 1, bias = False), [], []
    torch.nn.init.zeros_(model.weight)
    losses = iter(valid_losses or [])

    def get_loss(batch):
        if not model.training and valid_losses is not None:
            return torch.tensor(next(losses))
        return ((model(batch) - 2*batch)**2).mean()

    train_alone(model, "bb", get_loss, 0.1, [torch.ones(4, 1)]*5, [torch.ones(4, 1)], num_epochs, patience,
                save = lambda model: saved.append(model.weight.item()), save_metrics = lambda entries: metrics.append(list(entries)), time_limit_hours = time_limit_hours)
    return saved, metrics[-1]


def test_training_alone_keeps_the_best_epoch():
    saved, metrics = train_a_line(num_epochs = 40, patience = 40)
    assert saved[-1] == pytest.approx(2, abs = 0.05)
    # epochs 1 and 2 improve, 3 and 4 do not: training stops, and epoch 2 is the last one saved
    saved, metrics = train_a_line(patience = 2, valid_losses = [0.5, 0.4, 0.6, 0.45, 0.1])
    assert len(saved) == 2 and len(metrics) == 4 and metrics[-1]["patience_left"] == 0


def test_time_limit_saves_the_unfinished_model():
    saved, metrics = train_a_line(time_limit_hours = 0)
    assert len(saved) == 1 and metrics[-1]["stopped_by_time_limit"]


@pytest.mark.parametrize("options", [["--generator", "joint"], ["--generator", "joint", "--document_attention"], ["--generator", "pairwise"]])
def test_saved_sentence_scores_give_the_reported_selection(monkeypatch, tmp_path, model_path, ce_path, options):
    test_pairwise.run(monkeypatch, model_path, ce_path, str(tmp_path), "--num_epochs", 1, "--save_attention", *options)
    dump, reported = np.load(tmp_path / "attention.npz"), load(str(tmp_path), "per_example.json")
    ends = np.cumsum(dump["lengths"])
    assert len(ends) == 24 and np.isneginf(dump["attention"]).any()
    for i, end in enumerate(ends):
        scores, gold = (dump[key][end - dump["lengths"][i]:end] for key in ("attention", "gold"))
        visible = int((scores > -np.inf).sum())
        selected = np.argsort(-scores, kind = "stable")[:max(1, round(0.2*visible))]
        assert (gold[selected].sum(), len(selected), gold.sum()) == (reported["tp"][i], reported["num_selected"][i], reported["num_gold"][i])
