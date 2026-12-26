import copy
import os

import pytest
import torch

import run_words
from models import BlackBoxPredictor, start_with_side
from test_kaggle_round6 import names, usr
from test_pairwise import kaggle, parsed
from test_pipeline import common, load, run


@pytest.mark.parametrize("side", [0, 1])
def test_attention_follows_the_evidence_for_the_side(model_path, side):
    torch.manual_seed(3)
    model = BlackBoxPredictor(num_labels = 2, model = model_path, freeze_encoder = False).eval()
    before = copy.deepcopy(model.state_dict())
    start_with_side(model, side)
    after = model.state_dict()
    assert [name for name in before if not torch.equal(before[name], after[name])] == ["token_predictor.1.weight"]
    assert after["token_predictor.1.weight"].norm().item() == pytest.approx(before["token_predictor.1.weight"].norm().item(), rel = 1e-5)
    # the attention ranks the tokens by what the classifier would say about each of them alone
    input_ids = torch.randint(6, 25, (4, 20))
    with torch.no_grad():
        states = model.encoder(input_ids = input_ids)[0][:, 1:]
        logits = model.predictor(states)
        attention = model(input_ids, torch.zeros_like(input_ids), torch.ones_like(input_ids))[1].squeeze(-1)
    evidence = logits[..., side] - logits[..., 1 - side]
    assert torch.equal(attention.argsort(-1), evidence.argsort(-1))


def test_only_two_classes_have_sides(model_path):
    model = BlackBoxPredictor(num_labels = 3, model = model_path, freeze_encoder = False)
    with pytest.raises(ValueError, match = "two classes"):
        start_with_side(model, 1)


def test_runs_differ_in_their_start_only(monkeypatch, tmp_path, data_path, model_path):
    # after a few small steps, the scorer still points to the side it was given
    cosines = {}
    for side in (None, 0, 1):
        path = str(tmp_path / f"side_{side}")
        run(run_words, monkeypatch, "--train", "--evaluate", "--num_epochs", 1, "--seed", 1, "--mask_special_tokens", "--save_attention",
            *([] if side is None else ["--start_side", side]), *common(model_path, data_path, path))
        assert load(path, "config.json")["start_side"] == side
        weights = torch.load(os.path.join(path, "checkpoints", "bb_model.pt"), map_location = "cpu")
        classifier = weights["predictor.1.weight"]
        cosines[side] = torch.cosine_similarity(weights["token_predictor.1.weight"][0], classifier[1] - classifier[0], dim = 0).item()
    assert cosines[1] > 0.99 and cosines[0] < -0.99 and abs(cosines[None]) < 0.9


@pytest.mark.parametrize("options", [["--generators", "a"], ["--imitate", "a", "--generator_only"]])
def test_side_needs_a_generator_that_learns_from_labels(monkeypatch, tmp_path, data_path, model_path, options):
    monkeypatch.setattr(run_words, "load_generators", lambda *args: torch.nn.Linear(1, 1))
    with pytest.raises(ValueError, match = "start_side"):
        run(run_words, monkeypatch, "--train", "--start_side", 1, *options, *common(model_path, data_path, str(tmp_path / "run")))


def test_notebook_stages(usr, monkeypatch):
    calls = []
    monkeypatch.setattr(usr, "python", lambda *args, ok_codes = (0,): calls.append(parsed([str(a) for a in args], run_words)))
    for stage in ("a2r", "a2r_neg", "a2r_pos"):
        assert stage in usr.PARALLEL_STAGES
        usr.run(stage)
    assert names(calls) == ["a2r_tail_seed1", "a2r_neg_tail_seed1", "a2r_pos_tail_seed1"]
    assert [call["start_side"] for call in calls] == [None, 0, 1]
    # nothing else differs from the usual A2R
    changed = {name for call in calls[1:] for name in call if call[name] != calls[0][name]}
    assert changed == {"start_side", "save_path"}
    usr.DATASET = "multirc"
    with pytest.raises(RuntimeError, match = "not available"):
        usr.stage_a2r_pos()
