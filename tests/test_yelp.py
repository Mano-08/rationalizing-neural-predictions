import csv
import io
import json
import os
import sys
import tarfile

import pytest

import run_words
from conftest import load_script
from test_kaggle_round6 import finished_run, names
from test_pairwise import kaggle, parsed


@pytest.fixture
def prepare():
    return load_script("prepare_yelp", "data_preprocessing", "yelp", "prepare_dataset.py")


def test_punctuation_at_the_edge_of_the_evidence(prepare):
    # the marks belong to the words that the annotators saw, split at spaces
    tokens, marks = prepare.tokenize('Service was "very good," friendly and quick. Won\'t return!', [0, 0, 1, 1, 1, 0, 1, 1, 0])
    assert tokens == ["service", "was", '"', "very", "good", ",", '"', "friendly", "and", "quick", ".", "won", "'", "t", "return", "!"]
    marked = [token for token, mark in zip(tokens, marks) if mark]
    # not the opening quote (the word before is not marked), but the comma between two marked words
    assert marked == ["very", "good", ",", '"', "friendly", "quick", ".", "won", "'", "t"]
    assert prepare.to_ranges(marks) == [[3, 8], [9, 14]]
    assert prepare.tokenize("Good, NOT bad")[0] == ["good", ",", "not", "bad"]


def write_hat(path, rows):
    with open(path, "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["Input.label", "Input.text", "Answer.Q1Answer", "Answer.html_output"])
        for label, text, answer, marked in rows:
            spans = [f'<span{" class=" + chr(34) + "active" + chr(34) if word in marked else ""}>{word} </span>' for word in text.split()]
            writer.writerow([label, text, answer, "".join(spans) + "<span></span>"])


def write_yelp(path, rows):
    text = io.StringIO()
    csv.writer(text, quoting = csv.QUOTE_ALL).writerows(rows)
    data = text.getvalue().encode()
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("yelp_review_polarity_csv/train.csv")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))


def test_preparation(prepare, tmp_path, monkeypatch, capsys):
    good, bad = "the soup was wonderful and the staff friendly", "the soup was awful and the staff rude"
    unclear, few = "the soup was warm and the staff there", "the soup was fine and the staff nice"
    (tmp_path / "hat").mkdir()
    write_hat(tmp_path / "hat" / "ham_part1(50words).csv",
              [(1, good, "yes", ["wonderful"]), (1, good, "yes", ["wonderful", "friendly"]), (1, good, "no", ["friendly", "soup"]),
               # the fourth annotator does not count
               (0, bad, "no", ["awful"]), (0, bad, "no", ["awful", "rude"]), (0, bad, "no", ["rude"]), (0, bad, "no", ["soup"])])
    write_hat(tmp_path / "hat" / "ham_part3.csv",
              [(1, unclear, "no", ["warm"]), (1, unclear, "idk", ["warm"]), (1, unclear, "yes", ["warm"]), (1, few, "yes", ["fine"]), (1, few, "yes", ["fine"])])
    usable = [(1 + i % 2, f"review number {i} of the soup\\n and \\\"the\\\" staff") for i in range(40)]
    write_yelp(tmp_path / "yelp.tgz", usable + [(2, good.upper() + "!"), (1, usable[0][1]), (1, "too short"), (2, "long " * 30)])
    monkeypatch.setattr(sys, "argv", ["prepare_dataset.py", "--yelp_path", str(tmp_path / "yelp.tgz"), "--hat_path", str(tmp_path / "hat"),
                                      "--data_path", str(tmp_path / "out"), "--num_train", "24", "--num_valid", "8", "--min_words", "5", "--max_words", "20"])
    prepare.main()
    rows = {split: [json.loads(line) for line in open(tmp_path / "out" / f"{split}.jsonl")] for split in ("train", "valid", "test")}
    # only marks of the annotators who chose the label count: "friendly" of the first review was marked by one of them
    test = {" ".join(tokens): (label, [tokens[low:high] for low, high in ranges]) for tokens, label, ranges in rows["test"]}
    assert test == {good: (1, [["wonderful"]]), bad: (0, [["awful"], ["rude"]])}
    for split, size in (("train", 24), ("valid", 8)):
        assert len(rows[split]) == size and sum(label for _, label in rows[split]) == size // 2
    texts = [" ".join(tokens) for tokens, _ in rows["train"] + rows["valid"]]
    assert len(set(texts)) == 32 and good not in texts
    assert rows["train"][0][0][:2] == ["review", "number"] and rows["train"][0][0][-3:] == ["the", '"', "staff"]
    stats = json.load(open(tmp_path / "out" / "stats.json"))
    assert stats["training_file_removed"] == {"copy of an annotated review": 1, "duplicate": 1, "other length": 2}
    assert stats["test_dropped"] == {"annotators chose another label": 1, "fewer than three annotators": 1}
    # the same files again give the same splits
    first = {split: open(tmp_path / "out" / f"{split}.jsonl").read() for split in rows}
    prepare.main()
    assert first == {split: open(tmp_path / "out" / f"{split}.jsonl").read() for split in rows}


def test_notebook_settings(kaggle, tmp_path, monkeypatch):
    kaggle.DATASET = "yelp"
    calls = []
    monkeypatch.setattr(kaggle, "python", lambda *args, ok_codes = (0,): calls.append(parsed([str(a) for a in args], run_words)))
    kaggle.run("a2r")
    config = calls[0]
    assert names(calls) == ["yelp_a2r_seed1"]
    assert config["sparsity"] == 0.2 and config["num_epochs"] == 5 and config["mask_special_tokens"] and config["truncation_side"] == "right"
    assert set(kaggle.token_settings()["probes"]) == {"random", "w1", "w5"}


def test_runs_of_other_datasets_are_left_alone(kaggle, tmp_path):
    attached = tmp_path / "input" / "notebook" / "runs"
    for name in ("a2r_tail_seed1", "yelp_a2r_seed1", "hotel_location_a2r_e30_seed1"):
        finished_run(attached, name)
    kaggle.DATASET = "yelp"
    assert list(kaggle.runs_of_dataset()) == ["yelp_a2r_seed1"]
    kaggle.DATASET = "usr"
    assert list(kaggle.runs_of_dataset()) == ["a2r_tail_seed1"]


def test_downloads_are_checked(kaggle, tmp_path, monkeypatch):
    import urllib.request
    kaggle.DATASET = "yelp"
    fetched, commands = [], []

    def fetch(url, path):
        fetched.append(url)
        with open(path, "w") as f:
            f.write(url)

    monkeypatch.setattr(urllib.request, "urlretrieve", fetch)
    monkeypatch.setattr(kaggle, "sh", lambda *args, **options: commands.append([str(a) for a in args]))
    with pytest.raises(RuntimeError, match = "checksum"):
        kaggle.yelp_setup()
    monkeypatch.setattr(kaggle, "checksum", lambda path: {**{name: value for name, value in kaggle.HAT_SHA256.items()}}.get(os.path.basename(path), kaggle.YELP_SHA256))
    kaggle.yelp_setup()
    # the archive is there already; seven files with marks, names with brackets are quoted
    assert len(fetched) == 8 and sum("%28" in url for url in fetched) == 3 and all(" " not in url for url in fetched)
    options = commands[-1]
    assert options[1] == "prepare_dataset.py" and len(os.listdir(options[options.index("--hat_path") + 1])) == 7
