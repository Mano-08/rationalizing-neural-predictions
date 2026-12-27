import json
import os
import shutil
import sys

import numpy as np
import pytest

import run_words
import sides
from agreement import load_run

from test_averaging import data
from test_pipeline import common, load, run


def test_classes_from_the_answers_to_random_selections():
    assert sides.looks_for(0.99) == [0] and sides.looks_for(0.01) == [1]
    assert sides.looks_for(0.5) == sides.looks_for(0.9) == sides.looks_for(0.1) == [0, 1]
    assert sides.looks_for(0.9, threshold = 0.8) == [0]


def test_every_model_counts_where_it_looks():
    # three models: one looks for class 1 only, one for class 0 only, one for both
    weights = sides.evidence_weights([0.0, 1.0, 0.5], [0.0, 1/3, 0.5, 2/3, 1.0])
    assert weights == pytest.approx(np.array([[0, 1, .5], [0, 1, .5], [1, 1, 1], [1, 0, .5], [1, 0, .5]]))
    # no model looks for class 0: all count the same there
    assert sides.evidence_weights([0.0, 0.0], [0.0, 1.0]) == pytest.approx(np.ones((2, 2)))


def test_margin_of_random_selections_is_zero_on_average():
    rng = np.random.default_rng(0)
    gold = [rng.random(40) < 0.3 for _ in range(4000)]
    assert abs(sides.above_random([rng.permutation(np.arange(40) < 8) for _ in gold], gold)) < 0.5
    assert sides.above_random(gold, gold) == pytest.approx(100 - 100*np.mean([g.mean()*g.sum() for g in gold])/np.mean([g.sum() for g in gold]))


def write_texts(path, documents):
    path.write_text("".join(json.dumps(document) + "\n" for document in documents))


def test_words_that_speak_for_a_class(tmp_path):
    # "good" is in every positive document and in a tenth of the others, "bad" the other way round
    write_texts(tmp_path / "train.jsonl", [[["the", "film", "good"] + ["bad"]*(i % 10 == 0), 1] for i in range(100)] +
                [[["the", "film", "bad"] + ["good"]*(i % 10 == 0) + ["rare"]*(i < 5), 0] for i in range(100)])
    odds = sides.word_log_odds(tmp_path / "train.jsonl")
    assert set(odds) == {"film", "good", "bad"}
    assert odds["film"] == 0 and odds["good"] == pytest.approx(np.log(105/15)) and odds["bad"] == pytest.approx(-odds["good"])


def test_selected_words_lean_to_the_class_that_a_model_looks_for():
    odds = {"good": 1.0, "bad": -1.0}
    words = [["good", "film", "bad", "film"]]*4
    pick = lambda *places: np.isin(np.arange(4), places)
    answers = np.array([0, 0, 1, 1])
    assert sides.words_lean([pick(0)]*4, words, odds, answers) == [0.0, 1.0]
    assert sides.words_lean([pick(2)]*4, words, odds, answers) == [1.0, 0.0]
    assert sides.words_lean([pick(2), pick(2), pick(0), pick(0)], words, odds, answers) == [1.0, 1.0]
    # neutral words lean to neither class, and a class that is never predicted has no share
    assert sides.words_lean([pick(1)]*4, words, odds, answers) == [0.0, 0.0]
    assert sides.words_lean([pick(0)]*4, words, odds, np.ones(4, int)) == [None, 1.0]


def write_run(folder, name, attention, gold, labels, answers, random_answers):
    # the output of run_words.py that the tool reads
    for suffix, given in [("tail", answers), ("tail_random", random_answers)]:
        path = folder / f"{name}__{suffix}"
        path.mkdir(parents = True)
        (path / "per_example.json").write_text(json.dumps({"correct": (given == labels).astype(int).tolist()}))
    np.savez(folder / f"{name}__tail" / "attention.npz", lengths = [len(g) for g in gold], labels = labels,
             attention = np.concatenate(attention), gold = np.concatenate(gold))


@pytest.fixture
def results(tmp_path):
    # every document has annotated evidence for its label. One model finds it in documents of class 1 only and selects
    # arbitrary tokens elsewhere, one is its mirror image, one finds it in both
    rng = np.random.default_rng(0)
    labels = np.arange(300) % 2
    gold = [rng.permutation(np.arange(40) < 8) for _ in labels]
    for seed, finds, called_positive in [(1, [1], 0.02), (2, [0], 0.98), (3, [0, 1], 0.5)]:
        attention = [rng.random(40) + 0.4*g*(label in finds) for g, label in zip(gold, labels)]
        write_run(tmp_path, f"a2r_tail_seed{seed}", attention, gold, labels, labels, (rng.random(300) < called_positive).astype(int))
    return tmp_path


def test_one_sided_models_are_found_and_count_where_they_look(results, monkeypatch):
    run(sides, monkeypatch, results, "--save_path", results / "sides.json", "--num_samples", 200)
    report = json.loads((results / "sides.json").read_text())
    models = [report["runs"][f"a2r_tail_seed{seed}"] for seed in (1, 2, 3)]
    assert [model["looks_for"] for model in models] == [[1], [0], [0, 1]]
    for model in models:
        # the test names the classes on which the model is better than random selection
        assert [label for label in (0, 1) if model["above_random"][label] > 15] == model["looks_for"]
    group = report["groups"]["a2r_tail"]
    assert group["classes_looked_for"] == pytest.approx(2/3) and group["single"] == pytest.approx(np.mean([model["f1"] for model in models]))
    assert group["gain"] == pytest.approx(group["weighted"] - group["averaged"]) and group["gain_interval"][0] > 0
    assert set(report["groups"]) == {"a2r_tail"}


def test_identical_two_sided_models_gain_nothing():
    rng = np.random.default_rng(0)
    gold = [rng.permutation(np.arange(40) < 8) for _ in range(50)]
    model = [(rng.random(40) + g, g) for g in gold]
    answers = np.arange(50) % 2
    report = sides.average([model]*3, [answers]*3, [0.5, 0.5, 0.5], 0.2, num_samples = 100)
    assert report["averaged"] == report["weighted"] and report["gain_interval"] == [0, 0]


def test_answers_of_a_model_trained_with_phrases_are_read_from_its_own_window(results, monkeypatch):
    # evaluated with single tokens the predictor is wrong everywhere, with phrases it is right
    name, labels = "a2r_tail_w5_seed1", sides.read_labels(results / "a2r_tail_seed1__tail" / "attention.npz")
    for suffix in ("tail", "tail_random"):
        shutil.copytree(results / f"a2r_tail_seed1__{suffix}", results / f"{name}__{suffix}")
    (results / f"{name}__tail" / "per_example.json").write_text(json.dumps({"correct": [0]*len(labels)}))
    (results / f"{name}__tail_w5").mkdir()
    (results / f"{name}__tail_w5" / "per_example.json").write_text(json.dumps({"correct": [1]*len(labels)}))
    seen = {}
    monkeypatch.setattr(sides, "average", lambda runs, answers, *rest: seen.update({len(runs): answers}) or {
        "averaged": 0, "weighted": 0, "gain": 0, "gain_interval": [0, 0], "iou": {"averaged": 0, "weighted": 0}})
    run(sides, monkeypatch, results, "--include", "_w5")
    assert np.array_equal(seen[1][0], labels)


def test_wrong_number_of_documents_and_missing_runs_are_errors(results, monkeypatch):
    with pytest.raises(SystemExit):
        run(sides, monkeypatch, results, "--include", "vicinal")
    (results / "a2r_tail_seed1__tail_random" / "per_example.json").write_text(json.dumps({"correct": [1, 0]}))
    with pytest.raises(ValueError):
        run(sides, monkeypatch, results)


def test_tool_reads_the_output_of_the_pipeline(monkeypatch, tmp_path, data, model_path):
    name = str(tmp_path / "a2r_seed1")
    run(run_words, monkeypatch, "--train", "--evaluate", "--num_epochs", 1, "--seed", 1, "--mask_special_tokens", *common(model_path, data, name))
    for probe, options in [("tail", ["--save_attention"]), ("tail_random", ["--selection_method", "random"])]:
        os.makedirs(f"{name}__{probe}")
        os.symlink(os.path.join(name, "checkpoints"), os.path.join(f"{name}__{probe}", "checkpoints"))
        run(run_words, monkeypatch, "--evaluate", "--seed", 1, "--mask_special_tokens", *options, *common(model_path, data, f"{name}__{probe}"))
    texts = os.path.join(data, "test.jsonl")
    run(sides, monkeypatch, tmp_path, "--save_path", tmp_path / "sides.json", "--num_samples", 20, "--train", os.path.join(data, "train.jsonl"), "--texts", texts)
    report = load(str(tmp_path), "sides.json")["runs"]["a2r_seed1"]
    labels = sides.read_labels(f"{name}__tail/attention.npz")
    correct = load(f"{name}__tail_random", "per_example.json")["correct"]
    assert report["f1"] == pytest.approx(100*load(f"{name}__tail", "results.json")["rationales"]["micro"]["F1"])
    assert report["random_positive"] == pytest.approx(np.mean([label if right else 1 - label for label, right in zip(labels, correct)]))
    assert len(load_run(f"{name}__tail/attention.npz")) == len(labels)
    # the word test: every score of load_run has its word, and the shares are those of a direct count
    with open(texts) as f:
        documents = [json.loads(line) for line in f]
    words = sides.read_words(f"{name}__tail/attention.npz", documents)
    assert [len(document) for document in words] == [len(scores) for scores, _ in load_run(f"{name}__tail/attention.npz")]
    assert all(set(found) <= {str(word) for word in document[0]} for found, document in zip(words, documents))
    assert len(report["words_lean"]) == 2 and all(share is None or 0 <= share <= 1 for share in report["words_lean"])
    with pytest.raises(ValueError):
        sides.read_words(f"{name}__tail/attention.npz", documents[:-1])
    with pytest.raises(SystemExit):
        run(sides, monkeypatch, tmp_path, "--train", texts)
