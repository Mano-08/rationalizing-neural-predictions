import os

import numpy as np
import pytest
import torch

import averaging
import run_words
from models import BlackBoxPredictor, StrengthPredictor
from test_kaggle_round6 import names, usr
from test_pairwise import kaggle, parsed
from test_pipeline import common, load, run


def build(cls, model_path, num_labels = 2, seed = 3):
    torch.manual_seed(seed)
    return cls(num_labels = num_labels, model = model_path, freeze_encoder = False).eval()


def inputs(seed = 0):
    ids = torch.randint(6, 25, (4, 20), generator = torch.Generator().manual_seed(seed))
    return ids, torch.zeros_like(ids), torch.ones_like(ids)


def test_attention_follows_the_strength_of_the_verdict(model_path):
    model = build(StrengthPredictor, model_path)
    selectable = torch.ones(4, 19, dtype = torch.bool)
    selectable[:, -5:] = False
    with torch.no_grad():
        # what the classifier says about every token alone, for class 1 (positive) or class 0 (negative)
        states = model.encoder(input_ids = inputs()[0])[0][:, 1:]
        logits = model.predictor(states)
        verdicts = logits[..., 1] - logits[..., 0]
        prediction, attention = model(*inputs(), selectable = selectable)
    assert attention.shape == (4, 19, 1) and torch.allclose(attention.sum(1), torch.ones(4, 1)) and not attention[:, -5:].any()
    allowed = attention[:, :-5, 0]
    assert torch.equal(allowed.argsort(-1), verdicts[:, :-5].abs().argsort(-1))
    assert torch.allclose(prediction, torch.softmax(model.predictor((states*attention).sum(1)), -1), atol = 1e-6)


def test_it_treats_both_classes_alike(model_path):
    # if the classes trade places, the attention stays and the verdict turns around
    model = build(StrengthPredictor, model_path)
    prediction, attention = model(*inputs())
    with torch.no_grad():
        model.predictor[1].weight.copy_(model.predictor[1].weight.flip(0).clone())
        model.predictor[1].bias.copy_(model.predictor[1].bias.flip(0).clone())
    turned, same = model(*inputs())
    assert torch.allclose(attention, same, atol = 1e-6) and torch.allclose(turned, prediction.flip(1), atol = 1e-6)


def test_nothing_else_differs_from_the_usual_generator(model_path):
    usual, strength = build(BlackBoxPredictor, model_path), build(StrengthPredictor, model_path)
    after = torch.rand(3)
    build(BlackBoxPredictor, model_path)
    assert torch.equal(torch.rand(3), after)   # what is initialized next starts as in any other run
    a, b = usual.state_dict(), strength.state_dict()
    assert set(a) - set(b) == {"token_predictor.1.weight", "token_predictor.1.bias"} and set(b) - set(a) == {"scale"}
    assert all(torch.equal(a[name], b[name]) for name in set(a) & set(b))
    # the scores are as long as those of a usual scorer in the classifier's direction
    states = torch.randn(5, a["predictor.1.weight"].shape[1])
    direction, bias = a["predictor.1.weight"][1] - a["predictor.1.weight"][0], a["predictor.1.bias"][1] - a["predictor.1.bias"][0]
    unit = direction/direction.norm()
    assert torch.allclose(strength.score(states), a["token_predictor.1.weight"].norm()*(states @ unit + bias/direction.norm()).abs(), atol = 1e-6)


def test_two_classes_only(model_path):
    with pytest.raises(ValueError, match = "two classes"):
        build(StrengthPredictor, model_path, num_labels = 3)


def test_training_evaluation_and_averaging(monkeypatch, tmp_path, data_path, model_path):
    path = str(tmp_path / "strength")
    run(run_words, monkeypatch, "--train", "--evaluate", "--num_epochs", 1, "--seed", 1, "--mask_special_tokens", "--save_attention", "--strength_attention",
        *common(model_path, data_path, path))
    assert load(path, "config.json")["strength_attention"] is True
    weights = torch.load(os.path.join(path, "checkpoints", "bb_model.pt"), map_location = "cpu")
    start = build(StrengthPredictor, model_path, seed = 1).state_dict()
    assert not torch.equal(weights["encoder.encoder.layer.0.output.dense.weight"], start["encoder.encoder.layer.0.output.dense.weight"])
    # the same rationales if the finished run is evaluated again
    again = str(tmp_path / "again")
    os.makedirs(again)
    os.symlink(os.path.join(path, "checkpoints"), os.path.join(again, "checkpoints"))
    run(run_words, monkeypatch, "--evaluate", "--seed", 1, "--mask_special_tokens", "--save_attention", "--strength_attention", *common(model_path, data_path, again))
    first, second = (np.load(os.path.join(p, "attention.npz")) for p in (path, again))
    assert all(np.array_equal(first[key], second[key]) for key in first.files)
    assert load(path, "results.json")["rationales"] == load(again, "results.json")["rationales"]
    # and as a member of an average
    monkeypatch.setattr(averaging, "check_vocabulary", lambda *args: None)
    member = averaging.load_generators([path], None, "cpu").members[0]
    assert isinstance(member, StrengthPredictor) and torch.equal(member.scale, weights["scale"])


@pytest.mark.parametrize("options", [["--generators", "a"], ["--imitate", "a", "--generator_only"], ["--start_side", 1]])
def test_it_is_for_a_generator_that_learns_from_labels(monkeypatch, tmp_path, data_path, model_path, options):
    with pytest.raises(ValueError, match = "strength_attention"):
        run(run_words, monkeypatch, "--train", "--strength_attention", *options, *common(model_path, data_path, str(tmp_path / "run")))


def test_notebook_stage(usr, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(usr, "python", lambda *args, ok_codes = (0,): calls.append(parsed([str(a) for a in args], run_words)))
    for stage in ("a2r", "a2r_abs"):
        assert stage in usr.PARALLEL_STAGES
        usr.run(stage)
    assert names(calls) == ["a2r_tail_seed1", "a2r_abs_tail_seed1"]
    assert {name for name in calls[1] if calls[1][name] != calls[0][name]} == {"strength_attention", "save_path"}
    # an evaluation of the finished run has to build the same generator
    run_path = tmp_path / "a2r_abs_tail_seed1"
    run_path.mkdir()
    (run_path / "config.json").write_text('{"model": "bert-base-uncased", "strength_attention": true}')
    assert "--strength_attention" in usr.training_options(str(run_path))
