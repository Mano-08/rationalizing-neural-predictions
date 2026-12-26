import json
import os
import shutil
import tarfile

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

import agreement
import llm_select
import run_words

import test_pairwise
from conftest import MAX_LENGTH
from test_pairwise import ce_path, kaggle, parsed
from test_pipeline import common, run

REVIEW = "falk pleasantly surprised me here , ( really ) and i don 't hate it . . . the plot is thin , but the acting is superb and carries the whole film to the end of the story !".split()


@pytest.fixture(scope = "module")
def language_model(tmp_path_factory, model_path):
    # tiny random language model with the vocabulary of the tiny BERT, some words of the questions, and digits
    path = tmp_path_factory.mktemp("tiny_qwen")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.add_tokens([*"0123456789", ":", "part", "sentence", "verdict", "claim", "question"])
    tokenizer.chat_template = ("{% for message in messages %}{{ '[CLS] ' + message['content'] + ' [SEP] ' }}{% endfor %}"
                               "{% if add_generation_prompt %}{{ '[CLS] ' }}{% endif %}")
    tokenizer.save_pretrained(path)
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(vocab_size = len(tokenizer), hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2,
                                 num_key_value_heads = 1, head_dim = 16, max_position_embeddings = 2048, bos_token_id = None,
                                 eos_token_id = tokenizer.sep_token_id, pad_token_id = tokenizer.pad_token_id)).save_pretrained(path)
    return str(path)


def test_parts_of_a_review():
    parts = llm_select.split_review(REVIEW)
    # every word is in exactly one part, in the order of the text
    assert [position for part in parts for position in part] == list(range(len(REVIEW)))
    text = [" ".join(REVIEW[position] for position in part) for part in parts]
    # "( really )" is too short for a part of its own, ". ." belongs to the sentence before, long parts are divided
    assert text == ["falk pleasantly surprised me here ,", "( really ) and i don 't hate it . . .", "the plot is thin ,",
                    "but the acting is superb and carries the whole", "film to the end of the story !"]
    assert llm_select.split_review(["."]) == [[0]] and llm_select.split_review(["good"]) == [[0]]


def test_scores():
    review = {"units": [0, 0, 1, 1, 1, 2], "cut_off": 0}
    assert np.allclose(llm_select.get_scores([3, 0.5, 9], review), [3, 3, 0.5, 0.5, 0.5, 9])
    sentences = {"units": [0, 1, 2], "cut_off": 2}
    assert np.allclose(llm_select.get_scores([5, 4, 0], sentences), [5, 4, 0, -np.inf, -np.inf])


def test_drawn_ratings():
    # as often as the model says, whatever else it would rather write; the same rating in random order
    probabilities, rng = np.zeros((2, 10)), np.random.default_rng(0)
    probabilities[0, [2, 7]], probabilities[1, 9] = [0.1, 0.3], 0.5
    draws = np.array([llm_select.draw(probabilities, rng) for _ in range(4000)])
    assert set(np.floor(draws[:, 0])) == {2, 7} and set(np.floor(draws[:, 1])) == {9}
    assert abs(np.mean(draws[:, 0] > 7) - 0.75) < 0.03
    assert np.allclose(llm_select.get_expected(probabilities), [5.75, 9])
    ties = np.array([llm_select.draw(probabilities[[1, 1]], rng) for _ in range(4000)])
    assert abs(np.mean(ties[:, 0] > ties[:, 1]) - 0.5) < 0.03


@pytest.mark.parametrize("task", ["reviews", "multirc", "fever"])
def test_ratings(monkeypatch, language_model, task):
    # the same as the whole conversation read at once, for every part
    verdicts = ("good", "bad")
    monkeypatch.setitem(llm_select.VERDICTS, task, verdicts)
    tokenizer, model = AutoTokenizer.from_pretrained(language_model), AutoModelForCausalLM.from_pretrained(language_model).eval()
    document = {"parts": ["the movie was good", "bad", "but the story and the actor of the scene", "the plot", "the film was the end"], "query": "the actor || the movie"}
    question, questions = llm_select.get_questions(document, task)
    assert len(questions) == 5 and all(part in question and part in part_question for part, part_question in zip(document["parts"], questions))
    encode = lambda *messages: tokenizer(llm_select.get_chat(tokenizer, *messages), add_special_tokens = False)["input_ids"]
    digits, words = tokenizer.convert_tokens_to_ids([*"0123456789"]), tokenizer.convert_tokens_to_ids(list(verdicts))
    for batch_size in (2, 32):
        verdict, probabilities = llm_select.rate(model, tokenizer, question, questions, verdicts, batch_size)
        with torch.no_grad():
            assert verdict == int(model(torch.tensor([encode(question)])).logits[0, -1, words].argmax())
            for part_question, ratings in zip(questions, probabilities):
                expected = torch.softmax(model(torch.tensor([encode(question, verdicts[verdict], part_question)])).logits[0, -1], -1)[digits]
                assert np.allclose(ratings, expected.numpy(), rtol = 1e-4)
        assert len({tuple(ratings) for ratings in probabilities}) == 5
    with pytest.raises(ValueError, match = "same token"):
        llm_select.rate(model, tokenizer, question, questions, ("good", "good"), 2)


def test_named_sentences():
    read = lambda answer, task = "multirc": llm_select.read_answer(answer, 9, 3, task)
    assert read("Verdict: yes\nSentences: 3, 12, 3, 9, 1, 2") == (1, [2, 8, 0])
    assert read("Verdict: No.\nSentence: [2]") == (0, [1])
    # the question repeated is no answer
    assert read("Verdict: yes or no\nSentences: 4") == (None, [3])
    assert read("Verdict: supported\nSentences: 0, 5", "fever") == (1, [4])
    assert read("Refutes  \n[1], [3]", "fever") == (0, [0, 2])
    assert read("I cannot tell 4 from 5") == read("") == (None, [])
    assert np.allclose(llm_select.get_votes([3, 1], 5), [0, 1.005, 0, 1.01, 0]) and not llm_select.get_votes([], 3).any()


@pytest.mark.parametrize("num_parts, size, asked", [(3, 1, "the number of the one sentence that"), (4, 1, "the number of the one sentence that"), (10, 2, "the numbers of the 2 sentences that")])
def test_naming_prompt(num_parts, size, asked):
    document = {"parts": [f"sentence {number} ." for number in range(num_parts)], "query": "who ? || the critic"}
    for task in ("multirc", "fever"):
        prompt, selected = llm_select.get_naming_prompt(document, task, 0.2)
        assert selected == size and asked in prompt and f"[{num_parts}] sentence {num_parts - 1} ." in prompt
    assert "Verdict: supports or refutes" in prompt


def test_generation(language_model):
    tokenizer = AutoTokenizer.from_pretrained(language_model, padding_side = "left")
    model = AutoModelForCausalLM.from_pretrained(language_model).eval()
    prompts = ["the movie was good", "the movie was not good , but the story and the actor of the scene", "bad"]
    torch.manual_seed(0)
    answers = llm_select.generate(model, tokenizer, prompts, 3, 12)
    assert [len(document_answers) for document_answers in answers] == [4]*3
    batch = tokenizer(prompts, return_tensors = "pt", padding = True, add_special_tokens = False)
    batch.pop("token_type_ids", None)
    expected = model.generate(**batch, do_sample = False, max_new_tokens = 12)[:, batch["input_ids"].shape[1]:]
    assert [document_answers[-1] for document_answers in answers] == tokenizer.batch_decode(expected, skip_special_tokens = True)
    # the greedy answer does not depend on the other prompts, and the sampled ones differ
    assert llm_select.generate(model, tokenizer, prompts[2:], 0, 12)[0][0] == answers[2][-1]
    assert len({answer for document_answers in answers for answer in document_answers[:-1]}) > 3


def select(monkeypatch, language_model, model_path, task, data_path, save_path, *options):
    monkeypatch.setitem(llm_select.VERDICTS, task, ("good", "bad"))
    # answers of the tiny model are random, so it is made to name sentences in the right format
    def answer(model, tokenizer, prompts, samples, generate = llm_select.generate):
        assert len(generate(model, tokenizer, prompts, samples, 2)) == len(prompts)
        yes = llm_select.VERDICTS_NAMING[task][0]
        return [[f"Verdict: {yes}\nSentences: {number + 1}, 2" for number in range(samples + 1)] for _ in prompts]
    monkeypatch.setattr(llm_select, "generate", answer)
    argv = ["llm_select", "--task", task, "--data_path", data_path, "--save_path", str(save_path), "--model", language_model, "--tokenizer", model_path,
            "--max_length", MAX_LENGTH if task == "reviews" else test_pairwise.MAX_LENGTH, "--samples", 3, "--batch_size", 20, "--dtype", "float32", "--device", "cpu", *options]
    monkeypatch.setattr("sys.argv", [str(value) for value in argv])
    llm_select.main()


@pytest.mark.parametrize("side", ["left", "right"])
def test_reviews_match_the_trained_generators(monkeypatch, tmp_path, language_model, model_path, data_path, side):
    # the same wordpieces with the same annotation as saved by run_words.py
    run(run_words, monkeypatch, "--train", "--evaluate", "--generator_only", "--num_epochs", 1, "--save_attention", "--truncation_side", side,
        *common(model_path, data_path, str(tmp_path / "a2r_seed1")))
    select(monkeypatch, language_model, model_path, "reviews", data_path, tmp_path / "llm", "--truncation_side", side)
    trained, documents = agreement.load_run(tmp_path / "a2r_seed1" / "attention.npz"), agreement.load_run(tmp_path / "llm_seed1" / "attention.npz")
    assert len(trained) == len(documents) == 24
    assert all(np.array_equal(gold, other) and len(scores) == len(gold) for (scores, gold), (_, other) in zip(documents, trained))
    groups = agreement.find_groups([str(tmp_path)], "llm")
    assert list(groups) == ["llm"] and sorted(groups["llm"]) == [1, 2, 3]
    report = agreement.compare([agreement.load_run(path) for _, path in sorted(groups["llm"].items())], 0.2, 5, 10)
    assert report["runs"] == 3 and 0 < report["kappa"] < 1
    with open(tmp_path / "llm_best" / "answers.json") as f:
        answers = json.load(f)
    # one verdict per answer; the ratings follow the same verdict
    assert len(answers["verdicts"]) == 24 and all(len(verdicts) == 4 and len(set(verdicts)) == 1 for verdicts in answers["verdicts"])
    assert answers["accuracy"] == np.mean([verdicts[-1] == label for verdicts, label in zip(answers["verdicts"], answers["labels"])])
    # the probabilities give the expected ratings, and the average of the drawn ones comes close to them
    ratings, limit = np.load(tmp_path / "llm_best" / "ratings.npz"), agreement.load_run(tmp_path / "llm_best" / "attention.npz")
    first = ratings["probabilities"][:ratings["parts"][0]]
    assert len(ratings["parts"]) == 24 and ratings["parts"].sum() == len(ratings["probabilities"])
    units = np.split(ratings["units"], np.cumsum(ratings["visible"])[:-1])
    assert all(len(unit) == len(scores) and unit[0] == 0 and unit[-1] == parts - 1 and set(np.diff(unit)) <= {0, 1}
               for unit, parts, (scores, _) in zip(units, ratings["parts"], limit))
    assert np.allclose(limit[0][0], llm_select.get_expected(first)[units[0]], atol = 1e-5)


@pytest.mark.parametrize("task, options", [("multirc", []), ("fever", []), ("fever", ["--answer", "rate"])])
def test_sentences_match_the_trained_generators(monkeypatch, tmp_path, language_model, model_path, ce_path, task, options):
    data = str(shutil.copytree(ce_path, tmp_path / "data"))
    if task == "multirc":
        # MultiRC separates question and answer
        with open(os.path.join(data, "test.jsonl")) as f:
            examples = [json.loads(line) for line in f]
        with open(os.path.join(data, "test.jsonl"), "w") as f:
            f.writelines(json.dumps([*example[:3], example[3][:2] + ["||"] + example[3][2:]]) + "\n" for example in examples)
    test_pairwise.run(monkeypatch, model_path, data, tmp_path / "a2r_seed1", "--save_attention")
    select(monkeypatch, language_model, model_path, task, data, tmp_path / "llm", *options)
    trained, documents = agreement.load_run(tmp_path / "a2r_seed1" / "attention.npz"), agreement.load_run(tmp_path / "llm_seed2" / "attention.npz")
    assert len(trained) == len(documents) > 0
    # the same sentences, the same annotation, the same sentences cut off
    for (scores, gold), (other_scores, other_gold) in zip(documents, trained):
        assert np.array_equal(gold, other_gold) and np.array_equal(scores == -np.inf, other_scores == -np.inf)
    assert any((scores == -np.inf).any() for scores, _ in documents)
    with open(tmp_path / "llm_best" / "answers.json") as f:
        answers = json.load(f)
    assert answers["args"]["answer"] == ("rate" if options else "name") and os.path.exists(tmp_path / "llm_best" / "ratings.npz") == bool(options)
    if not options:
        # the second answer names the second sentence only, the greedy one the fourth and the second
        size = [max(1, round(0.2*(scores > -np.inf).sum())) for scores, _ in documents]
        assert all(np.flatnonzero(scores > 0).tolist() == [1] for scores, _ in documents)
        assert len(answers["answers"]) == len(documents) and answers["accuracy"] == np.mean(np.array(answers["labels"]) == 1)
        best = agreement.load_run(tmp_path / "llm_best" / "attention.npz")
        named = [[number for number in (3, 1) if number < (scores > -np.inf).sum()][:one] for one, (scores, _) in zip(size, best)]
        assert [sorted(np.flatnonzero(scores > 0).tolist()) for scores, _ in best] == [sorted(numbers) for numbers in named]


@pytest.mark.parametrize("dataset, task, name", [("usr", "reviews", "llm_tail"), ("multirc", "multirc", "multirc_llm"), ("fever", "fever", "fever_llm")])
def test_kaggle_stages(kaggle, tmp_path, monkeypatch, dataset, task, name):
    kaggle.DATASET, kaggle.TRUNCATION = dataset, "left" if dataset == "usr" else "right"
    if dataset == "usr":
        monkeypatch.setattr(kaggle, "REPO", str(tmp_path))
    with pytest.raises(RuntimeError, match = "setup"):
        kaggle.run("llm")
    os.makedirs(kaggle.data_path(), exist_ok = True)
    # the model does not fit on one GPU
    open(os.path.join(kaggle.data_path(), "test.jsonl"), "w").close()
    kaggle.DEVICES = ["cuda:0"]
    with pytest.raises(RuntimeError, match = "T4 x2"):
        kaggle.run("llm")
    kaggle.DEVICES = ["cuda:0", "cuda:1"]
    installed = []
    monkeypatch.setattr(kaggle, "sh", lambda *command: installed.append(command[-1]))
    monkeypatch.setattr(kaggle.importlib.util, "find_spec", lambda name: None if not installed else name)
    kaggle.run("smoke_llm", "llm")
    assert installed == ["accelerate"]
    smoke, full = [parsed(call, llm_select) for call in kaggle.calls]
    assert all(call[0] == "llm_select.py" for call in kaggle.calls)
    assert full["task"] == task and os.path.basename(full["save_path"]) == name and full["data_path"] == kaggle.data_path()
    assert (full["samples"], full["test_subset"], full["seed"], full["sparsity"], full["max_length"], full["answer"]) == (5, None, 1, 0.2, 512, None)
    assert (full["model"], full["revision"], full["tokenizer"]) == (*kaggle.LANGUAGE_MODEL, "bert-base-uncased")
    assert full["truncation_side"] == ("left" if dataset == "usr" else "right")
    assert {key for key in full if full[key] != smoke[key]} == {"save_path", "test_subset", "samples"}
    # finished answers are kept, and packed
    (tmp_path / "runs" / f"{name}_best").mkdir(parents = True)
    (tmp_path / "runs" / f"{name}_best" / "answers.json").write_text("{}")
    kaggle.calls.clear()
    kaggle.run("llm", "pack")
    assert kaggle.calls == []
    with tarfile.open(tmp_path / "results.tar.gz") as archive:
        assert archive.getnames() == [f"{name}_best/answers.json"]


def test_kaggle_stage_needs_a_question(kaggle):
    kaggle.DATASET = "hatexplain"
    with pytest.raises(RuntimeError, match = "USR, MultiRC and FEVER"):
        kaggle.run("llm")
