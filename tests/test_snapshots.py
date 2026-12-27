import json
import os

import numpy as np
import pytest
import torch

import agreement
import run_words
import snapshots
from test_kaggle_round6 import names, usr
from test_pairwise import kaggle, parsed
from test_pipeline import common, load, run


def train(monkeypatch, path, data_path, model_path, *options):
    run(run_words, monkeypatch, "--train", "--evaluate", "--save_attention", "--num_epochs", 1, "--seed", 1, "--mask_special_tokens",
        *options, *common(model_path, data_path, path))
    weights = {name: torch.load(os.path.join(path, "checkpoints", f"{name}_model.pt"), map_location = "cpu") for name in ("bb", "rp")}
    with np.load(os.path.join(path, "attention.npz")) as saved:
        return weights, {name: saved[name] for name in saved.files}


@pytest.mark.parametrize("options", [["--freeze_encoder_bb", "--selection_window", 3], ["--inject_noise", "--noise_p", 0.2, "--standard_loss"]])
def test_the_training_stays_the_same(monkeypatch, tmp_path, data_path, model_path, options):
    plain, attention = train(monkeypatch, str(tmp_path / "plain"), data_path, model_path, *options)
    watched, same = train(monkeypatch, str(tmp_path / "watched"), data_path, model_path, *options, "--snapshots", 2, "--snapshot_subset", 10)
    assert not os.path.exists(tmp_path / "plain" / "snapshots.npz") and os.listdir(tmp_path / "watched").count("snapshots.npz") == 1
    for model in plain:
        assert all(torch.equal(plain[model][name], watched[model][name]) for name in plain[model])
    assert all(np.array_equal(attention[name], same[name]) for name in attention)
    assert load(str(tmp_path / "plain"), "results.json") == load(str(tmp_path / "watched"), "results.json")


def test_contents(monkeypatch, tmp_path, data_path, model_path):
    path = str(tmp_path / "run")
    with open(os.path.join(data_path, "train.jsonl")) as f:
        updates = -(-len(f.readlines())//8)
    _, evaluated = train(monkeypatch, path, data_path, model_path, "--snapshots", updates, "--snapshot_subset", 10)
    with np.load(os.path.join(path, "snapshots.npz")) as saved:
        steps = [0, *range(max(1, updates//5), updates + 1, max(1, updates//5))]
        assert saved["updates"].tolist() == steps and steps[-1] == updates and len(saved["sizes"]) == len(saved["labels"]) == 10
        assert saved["attention"].shape == (len(steps), saved["sizes"].sum()) and saved["word_ids"].shape == (saved["sizes"].sum(),)
        for name in ("generator", "predictor", "random"):
            assert saved[name].shape == saved[f"{name}_p"].shape == (len(steps), 10)
            assert np.array_equal(saved[name], saved[f"{name}_p"] > 0.5) and 0 < saved[f"{name}_p"].min() < saved[f"{name}_p"].max() < 1
        assert saved["verdicts"].shape == (len(steps), 10, 2) and saved["verdicts"][..., 1].min() > 0
        last, sizes = saved["attention"][-1], saved["sizes"]
    # the last snapshot is what the finished model does on the same texts
    texts = [scores for scores, _ in agreement.load_run(os.path.join(path, "attention.npz"))[:10]]
    assert [len(scores) for scores in texts] == sizes.tolist() and np.allclose(np.concatenate(texts), last, atol = 1e-6)


def test_modes_and_random_numbers(model_path, data_path):
    from models import BlackBoxPredictor, RationaleExtractor, RationalePredictor, SelectorFactory, get_selectable
    from movies import DataLoaderFactory
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    loader = DataLoaderFactory(data_path = data_path, batch_size = 4, tokenizer = tokenizer, max_length = 32, shuffle = False, subset = 6).create_dataloader("test", False)
    bb, rp = [cls(num_labels = 2, model = model_path, freeze_encoder = False).train() for cls in (BlackBoxPredictor, RationalePredictor)]
    state = torch.get_rng_state()
    watcher = snapshots.Snapshots("unused", 10, loader, tokenizer, SelectorFactory(0.2, 32, tokenizer.pad_token_id, "cpu", 0, 1).create_selector("words"),
                                  RationaleExtractor(tokenizer, "cpu"), lambda reviews: get_selectable(reviews, tokenizer), "cpu")
    taken = []
    watcher.take = lambda update, *models: taken.append(update)
    for update in range(1, 46):
        watcher.after(update, bb, rp)
    # five times as often at the start
    assert taken == [*range(2, 21, 2), 30, 40] and torch.equal(state, torch.get_rng_state()) and bb.training and rp.training


@pytest.mark.parametrize("generator", ["BlackBoxPredictor", "StrengthPredictor"])
def test_probabilities_and_verdicts(tmp_path, model_path, data_path, generator):
    import models
    from movies import DataLoaderFactory
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    loader = DataLoaderFactory(data_path = data_path, batch_size = 4, tokenizer = tokenizer, max_length = 32, shuffle = False, subset = 6).create_dataloader("test", False)
    torch.manual_seed(3)
    bb, rp = [getattr(models, name)(num_labels = 2, model = model_path, freeze_encoder = False).train() for name in (generator, "RationalePredictor")]
    watcher = snapshots.Snapshots(str(tmp_path / "s.npz"), 10, loader, tokenizer, models.SelectorFactory(0.2, 32, tokenizer.pad_token_id, "cpu", 0, 1).create_selector("words"),
                                  models.RationaleExtractor(tokenizer, "cpu"), lambda reviews: models.get_selectable(reviews, tokenizer), "cpu")
    before = {name: value.clone() for name, value in bb.state_dict().items()}
    watcher.take(0, bb, rp)
    watcher.take(5, bb, rp)
    assert not bb.encoder._forward_hooks and bb.training and all(torch.equal(before[name], value) for name, value in bb.state_dict().items())
    with np.load(tmp_path / "s.npz") as saved:
        saved = {name: saved[name] for name in saved.files}
    assert all(np.array_equal(saved[name][0], saved[name][1]) for name in saved if len(saved[name]) == 2 and name != "updates")
    # by hand, one text at a time
    bb.eval()
    rows = [row for batch in loader for row in zip(batch.reviews_tokenized.input_ids, batch.reviews_tokenized.attention_mask, batch.reviews_tokenized.token_type_ids)]
    cuts = np.cumsum(saved["sizes"])[:-1]
    with torch.no_grad():
        for (ids, mask, types), attention, p, (mean, spread) in zip(rows, np.split(saved["attention"][0], cuts), saved["generator_p"][0], saved["verdicts"][0]):
            length = len(attention)
            states = bb.encoder(input_ids = ids[None], attention_mask = mask[None], token_type_ids = types[None])[0][0, 1:1 + length]
            single = (bb.predictor[1](states) @ torch.tensor([-1., 1.])).numpy()
            assert single.mean() == pytest.approx(mean, abs = 1e-4) and single.std() == pytest.approx(spread, abs = 1e-4)
            # the attention weighs the verdicts of the tokens into that of the text
            assert (attention*single).sum() == pytest.approx(np.log(p/(1 - p)), abs = 1e-4)


def test_reading(tmp_path, capsys):
    # generator 0 finds nothing, then the evidence of class 1, then that of both classes
    rng, texts, attention = np.random.default_rng(0), [], [[], [], []]
    for i in range(40):
        label, start = i % 2, int(rng.integers(0, 80))
        texts.append([["w"]*100, label, [[start, start + 20]]])
        gold = np.isin(np.arange(100), np.arange(start, start + 20))
        for step, found in enumerate((False, label == 1, True)):
            attention[step].append(rng.random(100) + 5*gold*found)
    with open(tmp_path / "test.jsonl", "w") as f:
        f.write("\n".join(json.dumps(text) for text in texts))
    labels = np.array([text[1] for text in texts])
    os.makedirs(tmp_path / "run")
    np.savez(tmp_path / "run" / "snapshots.npz", sizes = [100]*40, labels = labels, word_ids = np.tile(np.arange(100), 40), updates = [0, 5, 10],
             attention = np.array([np.concatenate(step) for step in attention]), generator = [1 - labels, labels, labels], predictor = [labels]*3,
             random = [np.ones(40, int), np.zeros(40, int), labels])
    args = ["snapshots.py", str(tmp_path / "run"), "--data_path", str(tmp_path), "--save_path", str(tmp_path / "out.json")]
    nothing, half, both = snapshots.main(parsed_reader(args))[str(tmp_path / "run")]
    assert max(map(abs, nothing["margins"])) < 10 and nothing["looks_for"] == [0] and nothing["accuracy_generator"] == 0
    assert abs(half["margins"][0]) < 10 and half["margins"][1] == pytest.approx(80) and half["looks_for"] == [1] and half["f1"] > 50
    assert both["margins"] == pytest.approx([80, 80]) and both["f1"] == pytest.approx(100) and both["looks_for"] == [0, 1] and both["update"] == 10
    assert "80.0" in capsys.readouterr().out and json.load(open(tmp_path / "out.json"))
    with open(tmp_path / "test.jsonl", "w") as f:
        f.write("\n".join(json.dumps([text[0], 1 - text[1], text[2]]) for text in texts))
    with pytest.raises(ValueError, match = "not recorded"):
        snapshots.main(parsed_reader(args))


def parsed_reader(args):
    import argparse
    return argparse.Namespace(**parsed(args, snapshots))


@pytest.mark.parametrize("options", [["--generator_only"], ["--selection_method", "random"]])
def test_refused_where_they_make_no_sense(monkeypatch, tmp_path, data_path, model_path, options):
    with pytest.raises(ValueError, match = "--snapshots"):
        run(run_words, monkeypatch, "--train", "--snapshots", 2, *options, *common(model_path, data_path, str(tmp_path / "run")))


def test_kaggle(usr, monkeypatch):
    monkeypatch.setattr(usr, "need", lambda *args: None)
    usr.run("a2r_ce", "ni_ce", "frozen", "smoke_loss")
    configs = [parsed(call, run_words) for call in usr.calls]
    assert [config["snapshots"] for config in configs] == [250]*3 + [25]*4 and [config["snapshot_subset"] for config in configs] == [200]*3 + [32]*4
    # runs on the selections of finished generators have nothing to watch
    usr.calls.clear()
    monkeypatch.setattr(usr, "finished_generators", lambda name: ["x"])
    usr.train_run("average_mini", "--generators", "x", "--save_attention")
    assert parsed(usr.calls[0], run_words)["snapshots"] == 0
