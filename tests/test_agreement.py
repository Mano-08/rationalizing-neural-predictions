import json
import os
import sys

import numpy as np
import pytest

import agreement
import run_words

from test_averaging import data, generators, small_model_path
from test_pipeline import common, load, run


def documents(rng, num_documents = 60, length = 40):
    # the human annotation, and the part of the scores that all seeds share
    gold = [rng.random(length) < 0.2 for _ in range(num_documents)]
    return gold, [g + rng.normal(size = length) for g in gold]


def seeds_of(rng, gold, shared, noise, num_runs):
    return [[(s + noise*rng.normal(size = len(s)), g) for s, g in zip(shared, gold)] for _ in range(num_runs)]


@pytest.mark.parametrize("window", [1, 3])
def test_scores_of_one_run_match_the_pipeline(monkeypatch, tmp_path, data, model_path, window):
    save_path = str(tmp_path / f"a2r_seed1")
    run(run_words, monkeypatch, "--train", "--evaluate", "--num_epochs", 1, "--seed", 1, "--mask_special_tokens", "--save_attention",
        "--selection_window", window, *common(model_path, data, save_path))
    report = agreement.compare([agreement.load_run(os.path.join(save_path, "attention.npz"))], 0.2, window, iou = True)
    results = load(save_path, "results.json")
    assert report["single"] == [pytest.approx(100*results["rationales"]["micro"]["F1"])]
    assert report["random"] == pytest.approx(100*results["reference"]["random"]["F1"])
    assert report["iou"]["mean_single"] == pytest.approx(100*results["micro_iou"]["0.1"]["f1"])


def test_average_matches_the_averaged_run(monkeypatch, tmp_path, data, model_path, generators):
    save_path = str(tmp_path / "average")
    run(run_words, monkeypatch, "--train", "--evaluate", "--generators", *generators, "--num_epochs", 1, "--seed", 0,
        "--mask_special_tokens", "--save_attention", *common(model_path, data, save_path))
    report = agreement.compare([agreement.load_run(os.path.join(path, "attention.npz")) for path in generators], 0.2, iou = True)
    assert report["iou"]["averaged"] == pytest.approx(100*load(save_path, "results.json")["micro_iou"]["0.1"]["f1"])
    assert report["averaged"] == pytest.approx(100*load(save_path, "results.json")["rationales"]["micro"]["F1"])
    assert report["gain"] == pytest.approx(report["averaged"] - np.mean(report["single"]))
    assert report["curve"][0] == pytest.approx(report["mean_single"]) and report["curve"][-1] == pytest.approx(report["averaged"])


def test_identical_runs_agree_and_gain_nothing():
    rng = np.random.default_rng(0)
    gold, shared = documents(rng)
    report = agreement.compare([list(zip(shared, gold))]*3, 0.2)
    assert report["overlap"] == pytest.approx(1) and report["kappa"] == pytest.approx(1)
    assert report["kappa_curve"] == pytest.approx([1, 1]) and report["predicted_curve"] == pytest.approx([report["mean_single"]]*2)
    assert report["ceiling"] == pytest.approx(report["mean_single"])
    assert report["gain"] == pytest.approx(0) and report["gain_interval"] == pytest.approx([0, 0])


def test_unrelated_runs_agree_as_much_as_chance():
    rng = np.random.default_rng(0)
    gold, _ = documents(rng, 400)
    report = agreement.compare([[(rng.normal(size = len(g)), g) for g in gold] for _ in range(3)], 0.2)
    assert report["overlap"] == pytest.approx(0.2, abs = 0.02) and report["kappa"] == pytest.approx(0, abs = 0.02)
    assert abs(report["gain"]) < 2 and report["mean_single"] == pytest.approx(report["random"], abs = 1.5)


def test_noisier_runs_agree_less_and_gain_more():
    rng = np.random.default_rng(0)
    gold, shared = documents(rng, 200)
    quiet, noisy = [agreement.compare(seeds_of(rng, gold, shared, noise, 5), 0.2) for noise in (0.3, 2)]
    assert quiet["kappa"] > noisy["kappa"] and noisy["gain"] > quiet["gain"] > 0 and noisy["gain_interval"][0] > 0
    assert noisy["curve"] == sorted(noisy["curve"]) and noisy["kappa_curve"] == sorted(noisy["kappa_curve"])
    assert noisy["kappa_curve"][0] == pytest.approx(noisy["kappa"]) and noisy["curve"][0] == pytest.approx(noisy["mean_single"])


def test_gain_is_predicted_without_annotation():
    # annotated with a probability that is linear in the share of seeds that select a token
    rng = np.random.default_rng(0)
    _, shared = documents(rng, 1500)
    votes = np.zeros((1500, 40))

    def draw():
        top = np.argpartition(-(np.array(shared) + 1.5*rng.normal(size = votes.shape)), 8, axis = 1)[:, :8]
        selected = np.zeros(votes.shape, dtype = bool)
        np.put_along_axis(selected, top, True, 1)
        return selected

    for _ in range(300):
        votes += draw()/300
    gold = list(rng.random(votes.shape) < 0.05 + 0.6*votes)
    report = agreement.compare(seeds_of(rng, gold, shared, 1.5, 5), 0.2, num_samples = 100)
    assert report["vote_value"] == pytest.approx(0.6, abs = 0.05)
    assert report["predicted_curve"] == pytest.approx(report["curve"][:4], abs = 0.7)
    assert report["curve"][3] - report["curve"][0] > 4
    # the assumption behind the prediction holds here
    assert [group["votes"] for group in report["calibration"]] == [0, 1, 2, 3, 4]
    assert sum(group["units"] for group in report["calibration"]) == 5*votes.size
    for group in report["calibration"]:
        assert group["annotated"] == pytest.approx(0.05 + 0.6*group["selected"], abs = 0.02)
    # an average of very many runs agrees with a fresh one at most sqrt(kappa) well, and stays below the ceiling
    best = [agreement.select(document, 0.2) for document in votes]
    fresh, by_chance = draw(), 8**2/40
    agreements = np.mean([np.sum(s & t) - by_chance for s, t in zip(best, fresh)])/(8 - by_chance)
    assert report["kappa_curve"][3] < agreements < np.sqrt(report["kappa"])
    assert report["averaged"] < agreement.f1(agreement.count(best, gold)) < report["ceiling"]


def test_calibration_groups():
    # units a, b, c, d; three runs select {a, b}, {a, c}, {a, b}; a and c are annotated
    runs = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]], dtype = bool)
    groups = agreement.calibrate(list(runs), np.array([1, 0, 1, 0], dtype = bool))
    # no vote from the others: c (selected by the run left out) and three times d; one vote: twice b (selected), twice c (not); two votes: b (not), three times a (selected)
    assert groups == [{"votes": 0, "units": 4, "selected": 0.25, "annotated": 0.25}, {"votes": 1, "units": 4, "selected": 0.5, "annotated": 0.5},
                      {"votes": 2, "units": 4, "selected": 0.75, "annotated": 0.75}]


def test_iou_counts_partially_matched_spans():
    mask = lambda *ones: np.isin(np.arange(20), ones)
    # spans 0-1 (IOU 1/4 with 1-3), 8 (no match) and 10-14 (IOU 1/9 with 14-18): 7 of 8 tokens
    counts = agreement.count_iou([mask(0, 1, 8, 10, 11, 12, 13, 14)], [mask(1, 2, 3, 14, 15, 16, 17, 18)])
    assert counts.tolist() == [[7, 8, 8]]
    assert agreement.count_iou([mask(0)], [mask()]).tolist() == [[0, 1, 0]]


def test_decomposition_recovers_agreement_and_vote_value():
    # scores = shared part + noise of the seed; the true vote shares come from very many seeds
    rng = np.random.default_rng(0)
    gold, shared = documents(rng, 80, 60)
    draw = lambda: [agreement.select(s + 1.5*rng.normal(size = len(s)), 0.2) for s in shared]
    votes = sum(np.array(draw(), dtype = float) for _ in range(1500))/1500
    p = np.concatenate([v - v.mean() for v in votes])
    g = np.concatenate([standard - standard.mean() for standard in np.array(gold, dtype = float)])
    kappa, value = np.sum(p*p)/(len(gold)*(12 - 12**2/60)), np.sum(p*g)/np.sum(p*p)
    reports = [agreement.compare(seeds_of(rng, gold, shared, 1.5, 5), 0.2, num_samples = 200) for _ in range(12)]
    assert np.mean([report["kappa"] for report in reports]) == pytest.approx(kappa, abs = 0.01)
    assert np.mean([report["vote_value"] for report in reports]) == pytest.approx(value, abs = 0.03)
    for report in reports:
        # the decomposition of the reported F1 is exact
        assert report["mean_single"] - report["random"] == pytest.approx(report["constant"]*report["kappa"]*report["vote_value"])
        assert report["vote_value_interval"][0] < report["vote_value"] < report["vote_value_interval"][1]
    # the jackknife error is of the size of the real variation between sets of seeds
    for key in ("kappa", "vote_value"):
        assert 0.4 < np.mean([report[f"{key}_seed_error"] for report in reports])/np.std([report[key] for report in reports], ddof = 1) < 2.5


def test_sentences_that_were_cut_off_are_never_selected():
    scores = np.array([0.1, 0.3, 0.2, -np.inf, -np.inf, -np.inf])
    assert agreement.select(scores, 0.2).tolist() == [False, True, False, False, False, False]
    assert agreement.select(scores, 0.7).sum() == 2
    with pytest.raises(ValueError, match = "sentences"):
        agreement.compare([[(scores, scores > 0.2)]], 0.2, window = 3)


def test_annotated_sentences_that_were_cut_off_count_as_misses():
    rng = np.random.default_rng(0)
    gold = [np.r_[rng.random(20) < 0.2, True, False] for _ in range(300)]
    runs = [[(np.r_[g[:20] + rng.normal(size = 20), -np.inf, -np.inf], g) for g in gold] for _ in range(3)]
    report = agreement.compare(runs, 0.2, num_samples = 100)
    # a random selection of 4 of the 20 visible sentences
    visible = sum(g[:20].sum() for g in gold)
    assert report["random"] == pytest.approx(200*0.2*visible/(300*4 + visible + 300))
    assert report["mean_single"] - report["random"] == pytest.approx(report["constant"]*report["kappa"]*report["vote_value"])
    # the cut-off sentences change the constant only
    alone = agreement.compare([[(scores[:20], g[:20]) for scores, g in run] for run in runs], 0.2, num_samples = 100)
    assert (alone["kappa"], alone["vote_value"]) == pytest.approx((report["kappa"], report["vote_value"])) and alone["constant"] > report["constant"]


def test_groups_and_table(monkeypatch, tmp_path, capsys):
    rng = np.random.default_rng(0)
    gold, shared = documents(rng, 20)
    for name, seed in [("a2r_tail", 1), ("a2r_tail", 2), ("ni_tail", 1), ("smoke", 1)]:
        path = tmp_path / f"v{seed}" / f"{name}_seed{seed}__tail"
        path.mkdir(parents = True)
        scores = [s + rng.normal(size = len(s)) for s in shared]
        np.savez_compressed(path / "attention.npz", lengths = np.array([len(s) for s in scores]), attention = np.concatenate(scores), gold = np.concatenate(gold))
    out = str(tmp_path / "agreement.json")
    monkeypatch.setattr(sys, "argv", ["agreement", str(tmp_path), "--num_samples", "50", "--save_path", out])
    agreement.main(agreement.parse_args())
    with open(out) as f:
        reports = json.load(f)
    assert sorted(reports) == ["a2r_tail__tail", "ni_tail__tail"] and reports["a2r_tail__tail"]["seeds"] == [1, 2]
    assert "averaged" in reports["a2r_tail__tail"] and "averaged" not in reports["ni_tail__tail"]
    assert "a2r_tail__tail" in capsys.readouterr().out
    # the same run twice is ambiguous
    os.makedirs(tmp_path / "v3")
    os.symlink(tmp_path / "v1" / "ni_tail_seed1__tail", tmp_path / "v3" / "ni_tail_seed1__tail")
    copy = tmp_path / "v3" / "copy" / "ni_tail_seed1__tail"
    copy.mkdir(parents = True)
    (copy / "attention.npz").write_bytes((tmp_path / "v1" / "ni_tail_seed1__tail" / "attention.npz").read_bytes())
    with pytest.raises(ValueError, match = "Two runs"):
        agreement.find_groups([str(tmp_path)])


def test_runs_on_different_documents_are_refused():
    rng = np.random.default_rng(0)
    gold, shared = documents(rng, 5)
    other, _ = documents(rng, 5)
    with pytest.raises(ValueError, match = "same documents"):
        agreement.compare([list(zip(shared, gold)), list(zip(shared, other))], 0.2)


def noisy_methods(rng, correlation, noises, num_seeds = 5, num_documents = 150, length = 60):
    # two methods whose seeds are noisy versions of their own shared scores, which correlate as given
    gold = [rng.random(length) < 0.2 for _ in range(num_documents)]
    first = [rng.normal(size = length) for _ in range(num_documents)]
    second = [correlation*s + np.sqrt(1 - correlation**2)*rng.normal(size = length) for s in first]
    return {name: {seed: run for seed, run in enumerate(seeds_of(rng, gold, shared, noise, num_seeds), 1)}
            for name, shared, noise in (("first", first, noises[0]), ("second", second, noises[1]))}


def test_methods_that_vote_for_the_same_units_are_recognized_in_spite_of_noise():
    rng = np.random.default_rng(0)
    groups = noisy_methods(rng, 1, (1.5, 0.7))
    kappas = [agreement.compare(list(runs.values()), 0.2, num_samples = 2)["kappa"] for runs in groups.values()]
    assert 0.1 < kappas[0] < 0.5*kappas[1]
    value, error = agreement.across_groups(groups, 0.2)["first"]["second"]["same_votes"]
    assert value == pytest.approx(1, abs = 0.06) and 0 < error < 0.1
    # a method that votes for other units is recognized with the same noise
    value, error = agreement.across_groups(noisy_methods(rng, 0.5, (1.5, 0.7)), 0.2)["first"]["second"]["same_votes"]
    assert value < 0.65 and value + 3*error < 1


def test_gap_separates_agreement_from_better_votes():
    # the methods follow the same scores, the first with more noise, or the second also knows something else
    # about the annotation
    rng = np.random.default_rng(4)
    gold, shared = documents(rng, 300, 60)
    informed = [s + 2*g + rng.normal(size = len(s)) for s, g in zip(shared, gold)]
    groups = {name: dict(enumerate(seeds_of(rng, gold, scores, noise, 5), 1))
              for name, scores, noise in (("noisy", shared, 1.5), ("clean", shared, 0.7), ("informed", informed, 0.7))}
    single = {name: np.mean(agreement.compare(list(runs.values()), 0.2, num_samples = 2)["single"]) for name, runs in groups.items()}
    report = agreement.across_groups(groups, 0.2)
    # nearly all of the difference comes from agreement
    gap, error = report["noisy"]["clean"]["gap"]
    assert single["clean"] - single["noisy"] > 3 and abs(gap) < 0.25*(single["clean"] - single["noisy"]) and 0 < error < 1
    # much of the difference does not
    gap, error = report["clean"]["informed"]["gap"]
    assert single["informed"] - single["clean"] > 3 and gap + 3*error < 0
    gap, error = report["informed"]["clean"]["gap"]
    assert gap - 3*error > 0


def test_comparison_of_methods_by_hand():
    rng = np.random.default_rng(1)
    groups = noisy_methods(rng, 0.8, (1, 1), num_seeds = 3, num_documents = 5, length = 20)
    center = lambda parts: np.concatenate([part - part.mean() for part in parts])
    centered = {name: {seed: center([agreement.select(document, 0.2, 3).astype(float) for document, _ in run])
                       for seed, run in runs.items()} for name, runs in groups.items()}
    first, second = centered["first"], centered["second"]
    different = [(a, b) for a in (1, 2, 3) for b in (1, 2, 3) if a != b]
    mean = lambda first, second: np.mean([first[a] @ second[b] for a, b in different])
    report = agreement.across_groups(groups, 0.2, 3)
    assert report["first"]["second"]["same_votes"][0] == pytest.approx(mean(first, second)/np.sqrt(mean(first, first)*mean(second, second)), rel = 1e-4)
    assert report["first"]["second"]["same_votes"] == pytest.approx(report["second"]["first"]["same_votes"])
    single = {name: agreement.compare(list(runs.values()), 0.2, 3, num_samples = 2) for name, runs in groups.items()}
    margins = {name: report["mean_single"] - report["random"] for name, report in single.items()}
    assert report["first"]["second"]["gap"][0] == pytest.approx(margins["first"] - mean(first, second)/mean(second, second)*margins["second"], rel = 1e-3)


def test_sentences_that_were_cut_off_do_not_change_the_comparison():
    rng = np.random.default_rng(5)
    groups = noisy_methods(rng, 0.8, (1, 1), num_seeds = 3, num_documents = 20, length = 20)
    hidden = {name: {seed: [(np.concatenate([scores, np.full(5, -np.inf)]), np.concatenate([gold, np.zeros(5, dtype = bool)])) for scores, gold in run]
                     for seed, run in runs.items()} for name, runs in groups.items()}
    shown, cut = agreement.across_groups(groups, 0.2)["first"]["second"], agreement.across_groups(hidden, 0.2)["first"]["second"]
    assert cut["same_votes"] == pytest.approx(shown["same_votes"]) and cut["gap"] == pytest.approx(shown["gap"])


def test_methods_that_cannot_be_compared():
    rng = np.random.default_rng(2)
    groups = noisy_methods(rng, 1, (1, 1), num_seeds = 2)
    # two seeds each give a value, but no standard error
    value, error = agreement.across_groups(groups, 0.2)["first"]["second"]["same_votes"]
    assert value > 0 and error is None
    # one seed gives neither; other documents are not compared at all
    groups["one seed"] = {1: groups["first"][1]}
    groups["other documents"] = {seed: run[:-1] for seed, run in groups["first"].items()}
    report = agreement.across_groups(groups, 0.2)
    assert report["one seed"]["first"] == {"same_votes": [None, None], "gap": [None, None]}
    assert report["other documents"] == {} and "other documents" not in report["first"]


def test_methods_are_compared_on_request(monkeypatch, tmp_path, capsys):
    rng = np.random.default_rng(3)
    for name, runs in noisy_methods(rng, 1, (0.5, 0.5), num_seeds = 3, num_documents = 20).items():
        for seed, run in runs.items():
            os.makedirs(tmp_path / f"{name}_seed{seed}")
            np.savez(tmp_path / f"{name}_seed{seed}" / "attention.npz", attention = np.concatenate([a for a, _ in run]),
                     gold = np.concatenate([g for _, g in run]), lengths = [len(g) for _, g in run])
    path = str(tmp_path / "report.json")
    call = ["agreement.py", str(tmp_path), "--num_samples", "2", "--save_path", path]
    monkeypatch.setattr(sys, "argv", call)
    agreement.main(agreement.parse_args())
    assert "same votes" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", call + ["--across"])
    agreement.main(agreement.parse_args())
    assert "same votes" in capsys.readouterr().out
    with open(path) as f:
        assert json.load(f)["first"]["across"]["second"]["same_votes"][0] == pytest.approx(1, abs = 0.2)
