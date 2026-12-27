import json
import os
import sys

import pytest
import torch

import run_words

from test_kaggle_round6 import names, usr
from test_pairwise import kaggle, parsed


STAGES = ("a2r_mini", "a2r_mini_ce", "a2r_half", "a2r_half_ce")


def test_only_the_generator_differs_from_a2r(usr, monkeypatch):
    calls = []
    monkeypatch.setattr(usr, "python", lambda *args, ok_codes = (0,): calls.append(parsed([str(a) for a in args], run_words)))
    for stage in ("a2r", "a2r_ce", *STAGES):
        assert stage in usr.PARALLEL_STAGES and stage in usr.OWN_SEED_STAGES
        usr.run(f"{stage}@s3")
    assert names(calls) == [f"{stage}_tail_seed3" for stage in ("a2r", "a2r_ce", *STAGES)]
    released, standard, mini, mini_ce, half, half_ce = calls
    for config, plain, changed in ((mini, released, {"generator_model", "generator_revision"}), (mini_ce, standard, {"generator_model", "generator_revision"}),
                                   (half, released, {"generator_layers"}), (half_ce, standard, {"generator_layers"})):
        assert {name for name in config if config[name] != plain[name]} == changed | {"save_path"}
    assert (mini["generator_model"], mini["generator_revision"]) == usr.GENERATORS["mini"] and half["generator_layers"] == 6


def test_smoke_runs(usr, monkeypatch):
    usr.run("smoke_mini")
    configs = [parsed(call, run_words) for call in usr.calls]
    assert names(configs) == ["smoke_usr_a2r_mini", "smoke_usr_a2r_half"]
    assert all((config["train_subset"], config["test_subset"], config["num_epochs"], config["snapshots"]) == (400, 100, 1, 25) for config in configs)
    assert [(config["generator_model"], config["generator_layers"]) for config in configs] == [(usr.GENERATORS["mini"][0], None), (None, 6)]


@pytest.mark.parametrize("config, expected", [
    ({"generator_model": "small", "generator_revision": "abc"}, ["--generator_model", "small", "--generator_revision", "abc"]),
    ({"generator_layers": 6}, ["--generator_layers", 6]),
    ({"generator_model": None, "generator_layers": None}, [])
])
def test_evaluation_builds_the_same_generator(usr, tmp_path, config, expected):
    (tmp_path / "config.json").write_text(json.dumps({"model": "bert-base-uncased", **config}))
    assert usr.training_options(str(tmp_path)) == ["--model", "bert-base-uncased", *expected]


def test_training_and_evaluation(monkeypatch, tmp_path, data_path, model_path):
    # a generator with fewer layers than the predictor, trained with snapshots and evaluated again from its folder
    run = tmp_path / "run"
    common = ["--data_path", str(data_path), "--model", str(model_path), "--generator_layers", "1", "--batch_size", "2", "--device", "cpu", "--seed", "1"]
    monkeypatch.setattr(sys, "argv", ["run_words.py", "--train", "--evaluate", *common, "--num_epochs", "1", "--snapshots", "1", "--save_attention", "--save_path", str(run)])
    run_words.main(run_words.parse_args())
    generator, predictor = (torch.load(run / "checkpoints" / f"{role}_model.pt", map_location = "cpu") for role in ("bb", "rp"))
    layers = lambda state: {int(name.split("layer.")[1].split(".")[0]) for name in state if "layer." in name}
    assert layers(generator) == {0} and len(layers(predictor)) > 1 and os.path.exists(run / "snapshots.npz")
    again = tmp_path / "again"
    again.mkdir()
    os.symlink(run / "checkpoints", again / "checkpoints")
    monkeypatch.setattr(sys, "argv", ["run_words.py", "--evaluate", *common, "--save_attention", "--save_path", str(again)])
    run_words.main(run_words.parse_args())
    first, second = (json.loads((path / "results.json").read_text()) for path in (run, again))
    assert first["rationales"] == second["rationales"] and first["accuracy"] == second["accuracy"]
