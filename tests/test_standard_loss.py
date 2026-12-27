import os

import pytest
import torch
import torch.nn.functional as F

import run_words
from models import BlackBoxPredictor, RationalePredictor, classification_loss, js_div, standard_objective
from test_kaggle_round6 import names, usr
from test_pairwise import kaggle, parsed
from test_pipeline import common, load, run


def predictions(seed, n = 6):
    logits = torch.randn(n, 2, generator = torch.Generator().manual_seed(seed), dtype = torch.float64)*3
    return logits.requires_grad_(), torch.randint(0, 2, (n,), generator = torch.Generator().manual_seed(seed + 1))


def test_classification_loss():
    logits, labels = predictions(0)
    probabilities = torch.softmax(logits, -1)
    p = probabilities[torch.arange(len(labels)), labels]
    assert torch.allclose(classification_loss(probabilities, labels), torch.log(1 + torch.exp(1 - 2*p)).mean())
    assert torch.allclose(classification_loss(probabilities, labels, standard = True), F.cross_entropy(logits, labels))


def test_only_the_standard_loss_corrects_confident_mistakes():
    gradients = {}
    for standard in (False, True):
        logits = torch.tensor([[0.0, 8.0]], requires_grad = True)
        classification_loss(torch.softmax(logits, -1), torch.tensor([0]), standard).backward()
        gradients[standard] = logits.grad[0, 0].abs().item()
    assert gradients[False] < 0.001 and gradients[True] > 0.99
    # a probability that underflows to zero gives neither infinity nor NaN
    logits = torch.tensor([[0.0, 200.0]], requires_grad = True)
    classification_loss(torch.softmax(logits, -1), torch.tensor([0]), True).backward()
    assert torch.isfinite(logits.grad).all()


def test_standard_objective():
    (a, labels), (b, _) = predictions(1), predictions(7)
    P, Q = torch.softmax(a, -1), torch.softmax(b, -1)
    M = (P + Q)/2
    divergence = 0.5*((P*(P/M).log()).sum(-1) + (Q*(Q/M).log()).sum(-1))
    assert torch.allclose(standard_objective(P, Q, labels, 0.1), F.cross_entropy(a, labels) + 0.1*divergence.mean())
    assert torch.allclose(standard_objective(P, P, labels, 0.1), F.cross_entropy(a, labels))
    # it does not depend on how the texts are divided into batches, unlike the released closeness term
    halves = [standard_objective(P[i:i + 3], Q[i:i + 3], labels[i:i + 3], 0.1) for i in (0, 3)]
    assert torch.allclose(sum(halves)/2, standard_objective(P, Q, labels, 0.1))
    assert torch.allclose(js_div(P[:3], Q[:3]) + js_div(P[3:], Q[3:]), js_div(P, Q))


def test_the_objective_in_the_code_of_the_original_a2r():
    # run_movie_arc2_token_level_neurips21.ipynb of github.com/Gorov/Understanding_Interlocking: the closeness term there
    gradients = {}
    for name in ("theirs", "ours"):
        (a, labels), (b, _) = predictions(3), predictions(9)
        P, Q = torch.softmax(a, -1), torch.softmax(b, -1).detach()
        if name == "theirs":
            loss = F.cross_entropy(a, labels) + F.kl_div(torch.log(P), Q, reduction = "batchmean") + F.kl_div(torch.log(Q), P, reduction = "batchmean")
        else:
            loss = standard_objective(P, Q, labels, 1.0, "two_way_kl")
        loss.backward()
        gradients[name] = loss.item(), a.grad
    assert gradients["ours"][0] == pytest.approx(gradients["theirs"][0]) and torch.allclose(gradients["ours"][1], gradients["theirs"][1])
    # for predictions that differ little, 8 times the Jensen-Shannon divergence
    P, Q, labels = torch.tensor([[0.7, 0.3]], dtype = torch.float64), torch.tensor([[0.699, 0.301]], dtype = torch.float64), torch.tensor([0])
    alone = standard_objective(P, Q, labels, 0)
    ratio = (standard_objective(P, Q, labels, 1.0, "two_way_kl") - alone)/(standard_objective(P, Q, labels, 1.0) - alone)
    assert ratio.item() == pytest.approx(8, abs = 0.01)


def test_the_released_loss_stays_the_default(model_path):
    (a, labels), (b, _) = predictions(2), predictions(8)
    P, Q = torch.softmax(a, -1), torch.softmax(b, -1)
    for cls, own in ((BlackBoxPredictor, P), (RationalePredictor, Q)):
        torch.manual_seed(0)
        model = cls(num_labels = 2, model = model_path, freeze_encoder = False)
        arguments = dict(att_pred = P, hard_pred = Q, labels = labels, proximity = 0.1)
        assert torch.equal(model.get_loss(**arguments), F.cross_entropy(own, labels) + 0.1*js_div(P, Q))
        model.standard_loss = True
        assert torch.allclose(model.get_loss(**arguments), standard_objective(own, Q if own is P else P, labels, 0.1))
        model.closeness = "two_way_kl"
        assert torch.allclose(model.get_loss(**arguments), standard_objective(own, Q if own is P else P, labels, 0.1, "two_way_kl"))


@pytest.mark.parametrize("options", [[], ["--generator_only"], ["--inject_noise", "--noise_p", "0.2"]])
def test_training(monkeypatch, tmp_path, data_path, model_path, options):
    weights, losses = {}, {}
    for name, loss in (("released", []), ("standard", ["--standard_loss"])):
        path = str(tmp_path / name)
        run(run_words, monkeypatch, "--train", "--evaluate", "--num_epochs", 1, "--seed", 1, "--mask_special_tokens", *options, *loss, *common(model_path, data_path, path))
        assert load(path, "config.json")["standard_loss"] is bool(loss)
        weights[name] = torch.load(os.path.join(path, "checkpoints", "bb_model.pt"), map_location = "cpu")["encoder.encoder.layer.1.output.dense.weight"]
    assert not torch.equal(weights["released"], weights["standard"])


def test_training_with_the_objective_of_the_original_a2r(monkeypatch, tmp_path, data_path, model_path):
    weights = {}
    for closeness in ("js", "two_way_kl"):
        path = str(tmp_path / closeness)
        run(run_words, monkeypatch, "--train", "--evaluate", "--num_epochs", 1, "--seed", 1, "--standard_loss", "--closeness", closeness, "--proximity", 1.0, *common(model_path, data_path, path))
        assert load(path, "config.json")["closeness"] == closeness
        weights[closeness] = torch.load(os.path.join(path, "checkpoints", "bb_model.pt"), map_location = "cpu")["encoder.encoder.layer.1.output.dense.weight"]
    assert torch.isfinite(weights["two_way_kl"]).all() and not torch.equal(weights["js"], weights["two_way_kl"])
    with pytest.raises(ValueError, match = "--standard_loss"):
        run(run_words, monkeypatch, "--train", "--num_epochs", 1, "--closeness", "two_way_kl", *common(model_path, data_path, str(tmp_path / "wrong")))


def test_two_seeds_side_by_side(usr, tmp_path, monkeypatch):
    monkeypatch.setattr(usr, "get_devices", lambda: ["cuda:0", "cuda:1"])
    monkeypatch.setattr(usr, "STATUS_EVERY", 1)
    monkeypatch.setattr(usr, "need", lambda *args: None)
    usr.run(["a2r_ce@s1", "a2r_ce@s2"], ["a2r_ce@s3", "ni_ce@s1"])
    configs = sorted((parsed(call, run_words) for call in usr.calls), key = lambda config: config["save_path"])
    assert names(configs) == ["a2r_ce_tail_seed1", "a2r_ce_tail_seed2", "a2r_ce_tail_seed3", "ni_ce_tail_seed1"]
    assert [config["seed"] for config in configs] == [1, 2, 3, 1] and all(config["standard_loss"] for config in configs)
    assert {config["device"] for config in configs[:2]} == {"cuda:0", "cuda:1"}
    assert sorted(os.listdir(tmp_path / "runs" / "logs")) == ["a2r_ce_s1.log", "a2r_ce_s2.log", "a2r_ce_s3.log", "ni_ce_s1.log"]
    # the seed belongs to the stage: what comes next uses SEED again
    usr.calls.clear()
    usr.run("a2r_neg@s4", "a2r")
    assert names([parsed(call, run_words) for call in usr.calls]) == ["a2r_neg_tail_seed4", "a2r_tail_seed1"]


def test_stage_options(usr):
    assert usr.split_stage("frozen") == ("frozen", None, None) and usr.split_stage("released@w5@s3") == ("released", 5, 3)
    for stage in ("frozen@w4", "frozen@w", "a2r@s0", "a2r@s", "a2r@x2", "student_mini@s2"):
        with pytest.raises(ValueError, match = "Stage"):
            usr.split_stage(stage)


def test_one_deviation_of_the_released_code_at_a_time(usr, monkeypatch):
    calls = []
    monkeypatch.setattr(usr, "python", lambda *args, ok_codes = (0,): calls.append(parsed([str(a) for a in args], run_words)))
    monkeypatch.setattr(usr, "need", lambda *args: None)
    monkeypatch.setattr(usr, "BATCH", 16)
    for stage in ("a2r", "a2r_weak", "a2r_strong", "a2r_alone"):
        assert stage in usr.PARALLEL_STAGES
        usr.run(f"{stage}@s2")
    assert names(calls) == [f"{stage}_tail_seed2" for stage in ("a2r", "a2r_weak", "a2r_strong", "a2r_alone")]
    assert [(config["standard_loss"], config["proximity"]) for config in calls] == [(False, 0.1), (False, pytest.approx(0.00625)), (True, pytest.approx(1.6)), (False, 0)]
    for changed, config in zip(({"proximity"}, {"standard_loss", "proximity"}, {"proximity"}), calls[1:]):
        assert {name for name in config if config[name] != calls[0][name]} == changed | {"save_path"}


def test_what_makes_generators_one_sided(usr, monkeypatch):
    calls = []
    monkeypatch.setattr(usr, "python", lambda *args, ok_codes = (0,): calls.append(parsed([str(a) for a in args], run_words)))
    monkeypatch.setattr(usr, "need", lambda *args: None)
    monkeypatch.setattr(usr, "BATCH", 16)
    stages = ("a2r_ce@s2", "a2r_orig@s2", "released@s2", "released_ce@s2", "frozen@w5", "frozen_ce@w5@s1")
    for stage in stages:
        assert stage.split("@")[0] in usr.PARALLEL_STAGES
        usr.run(stage)
    assert names(calls) == ["a2r_ce_tail_seed2", "a2r_orig_tail_seed2", "ni_released_tail_seed2", "ni_released_ce_tail_seed2", "frozen_tail_w5_seed1", "frozen_ce_tail_w5_seed1"]
    assert (calls[1]["standard_loss"], calls[1]["closeness"], calls[1]["proximity"]) == (True, "two_way_kl", 1.0)
    for one, other, changed in ((0, 1, {"closeness", "proximity"}), (2, 3, {"standard_loss"}), (4, 5, {"standard_loss"})):
        assert {name for name in calls[one] if calls[one][name] != calls[other][name]} == changed | {"save_path"}
    calls.clear()
    usr.run("smoke_cause")
    assert names(calls) == ["smoke_usr_a2r_orig", "smoke_usr_a2r_strong"]
    assert [(config["closeness"], config["proximity"]) for config in calls] == [("two_way_kl", 1.0), ("js", pytest.approx(1.6))] and all(config["standard_loss"] for config in calls)


def test_smoke_runs(usr, monkeypatch):
    monkeypatch.setattr(usr, "need", lambda *args: None)
    usr.run("smoke_loss")
    configs = [parsed(call, run_words) for call in usr.calls]
    assert names(configs) == [f"smoke_usr_{name}" for name in ("a2r_ce", "ni_ce", "a2r_neg", "a2r_abs")]
    assert all((config["train_subset"], config["test_subset"], config["num_epochs"]) == (400, 100, 1) for config in configs)
    options = [(config["standard_loss"], config["inject_noise"], config["start_side"], config["strength_attention"]) for config in configs]
    assert options == [(True, False, None, False), (True, True, None, False), (False, False, 0, False), (False, False, None, True)]


def test_notebook_stages(usr, monkeypatch):
    calls = []
    monkeypatch.setattr(usr, "python", lambda *args, ok_codes = (0,): calls.append(parsed([str(a) for a in args], run_words)))
    monkeypatch.setattr(usr, "need", lambda *args: None)
    for stage in ("a2r", "a2r_ce", "ni", "ni_ce"):
        assert stage in usr.PARALLEL_STAGES
        usr.run(stage)
    assert names(calls) == ["a2r_tail_seed1", "a2r_ce_tail_seed1", "ni_tail_seed1", "ni_ce_tail_seed1"]
    for plain, standard in ((0, 1), (2, 3)):
        assert {name for name in calls[standard] if calls[standard][name] != calls[plain][name]} == {"standard_loss", "save_path"}
