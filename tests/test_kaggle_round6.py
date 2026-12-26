import json
import os
import sys
import threading
import time
import types

import pytest

import run_words

from test_pairwise import kaggle, parsed


def finish(kaggle, root, *configs):
    # what the training script leaves behind for each run
    for config in configs:
        path = root / os.path.basename(config["save_path"])
        (path / "checkpoints").mkdir(parents = True, exist_ok = True)
        for model in (["bb_model.pt"] if config["generator_only"] else ["rp_model.pt"] if config["generators"] else ["bb_model.pt", "rp_model.pt"]):
            (path / "checkpoints" / model).write_bytes(b"")
        (path / "config.json").write_text(json.dumps(config))
        half = {"prec": 0.5, "rec": 0.5, "F1": 0.5}
        (path / "results.json").write_text(json.dumps({
            "accuracy": None if config["generator_only"] else 0.5, "rationales": {"micro": half}, "micro_iou": {"0.1": {"f1": 0.5}},
            "reference": {"random": half}, "selection": {"trivial_word_share": 0.5, "mean_span_length": 1}}))


def train(kaggle, root, *stages):
    # runs stages one by one; each call finishes before the next stage starts
    configs = []
    for stage in stages:
        kaggle.calls.clear()
        kaggle.run(stage)
        configs.append([parsed(call, run_words) for call in kaggle.calls])
        finish(kaggle, root, *configs[-1])
    return configs


def names(configs):
    return [os.path.basename(config["save_path"]) for config in configs]


@pytest.fixture
def usr(kaggle, tmp_path):
    kaggle.DATASET, kaggle.TRUNCATION = "usr", "left"
    return kaggle


def test_seeds_do_not_share_generators(usr, tmp_path):
    runs = tmp_path / "runs"
    for seed in (1, 2):
        usr.SEED = seed
        alone, average, single = train(usr, runs, "alone_mini", "average_mini@w5", "single_mini@w5")
        seeds = list(range(5*seed - 4, 5*seed + 1))
        assert names(alone) == [f"alone_mini_tail_seed{s}" for s in seeds] and [config["seed"] for config in alone] == seeds
        for config in alone:
            assert config["generator_only"] and config["truncation_side"] == "left" and config["batch_size"] == 16 and config["selection_window"] == 1
            assert (config["generator_model"], config["generator_revision"]) == usr.GENERATORS["mini"] and config["model"] == "bert-base-uncased"
            assert (config["num_epochs"], config["patience"], config["bb_lr"]) == (5, 2, 2e-5)
        assert names(average) == [f"average_mini_tail_w5_seed{seed}"] and names(single) == [f"single_mini_tail_w5_seed{seed}"]
        assert [os.path.basename(path) for path in average[0]["generators"]] == names(alone)
        assert [os.path.basename(path) for path in single[0]["generators"]] == names(alone)[:1]
        # a single generator and the average differ in nothing else
        assert {key for key in average[0] if average[0][key] != single[0][key]} == {"generators", "save_path"}
        assert average[0]["selection_window"] == 5 and average[0]["seed"] == seed and not average[0]["generator_only"]


def test_bert_generators_differ_in_the_encoder_only(usr, tmp_path):
    mini, bert = train(usr, tmp_path / "runs", "alone_mini", "alone_bert")
    assert {key for key in mini[0] if mini[0][key] != bert[0][key]} == {"generator_model", "generator_revision", "save_path"}
    assert names(bert)[0] == "alone_bert_tail_seed1" and bert[0]["generator_model"] is None


def test_finished_generators_are_not_trained_again(usr, tmp_path):
    train(usr, tmp_path / "runs", "alone_mini")
    usr.calls.clear()
    usr.run("alone_mini")
    assert usr.calls == []


def test_generators_are_spread_over_the_gpus(usr, monkeypatch):
    monkeypatch.setattr(usr, "get_devices", lambda: ["cuda:0", "cuda:1"])
    busy, calls, lock = set(), [], threading.Lock()

    def python(*args, ok_codes = (0,)):
        with lock:
            # parsed sets sys.argv, which the threads share
            config = parsed(list(map(str, args)), run_words)
            assert config["device"] not in busy
            busy.add(config["device"])
            calls.append(config)
        time.sleep(0.05)
        with lock:
            busy.remove(config["device"])

    monkeypatch.setattr(usr, "python", python)
    # the first thread gets a head start, so that a model is downloaded once
    monkeypatch.setattr(threading.Thread, "join", lambda self, timeout = None, join = threading.Thread.join: join(self, None if timeout is None else 0.01))
    usr.run("alone_mini")
    assert sorted(config["seed"] for config in calls) == [1, 2, 3, 4, 5] and {config["device"] for config in calls} == {"cuda:0", "cuda:1"}
    # in a parallel run, they stay on its GPU
    calls.clear()
    usr.run(["alone_mini", "alone_bert"])
    assert {(config["generator_model"] is None, config["device"]) for config in calls} == {(False, "cuda:0"), (True, "cuda:1")} and len(calls) == 10


def test_a_failed_generator_is_reported(usr, monkeypatch):
    def python(*args, ok_codes = (0,)):
        if "alone_mini_tail_seed2" in str(args[-1]):
            raise RuntimeError("out of memory")

    monkeypatch.setattr(usr, "python", python)
    with pytest.raises(RuntimeError, match = "Failed: alone_mini_tail_seed2$"):
        usr.run("alone_mini")


def test_no_generator_is_started_too_late(usr, tmp_path, monkeypatch, capsys):
    # the third generator would end after the session
    clock = [0.0]
    monkeypatch.setattr(usr, "SESSION_START", 0.0)
    monkeypatch.setattr(usr.time, "time", lambda: clock[0])

    def python(*args, ok_codes = (0,)):
        clock[0] += 4*3600
        finish(usr, tmp_path / "runs", parsed(list(map(str, args)), run_words))

    monkeypatch.setattr(usr, "python", python)
    usr.run("alone_bert", "average_bert@w5")
    output = capsys.readouterr().out
    assert sorted(os.listdir(tmp_path / "runs")) == ["alone_bert_tail_seed1", "alone_bert_tail_seed2", "logs"]
    assert "average_bert has to wait for alone_bert_tail_seed3, alone_bert_tail_seed4, alone_bert_tail_seed5" in output
    assert "NOT FINISHED" in output and "attach this version's output" in output


def test_average_of_finished_runs(usr, tmp_path):
    attached = tmp_path / "input"
    for seed in (3, 1, 5, 2):
        finished_run(attached / f"version{seed}" / "runs", f"ni_released_tail_seed{seed}", model = "bert-base-uncased")
    finished_run(attached / "other" / "runs", "ni_tail_seed4", model = "bert-base-uncased")
    with pytest.raises(RuntimeError, match = "Missing runs: ni_released_tail_seed4. Attach"):
        usr.run("average_ni_released@w5")
    finished_run(attached / "version4" / "runs", "ni_released_tail_seed4", model = "bert-base-uncased")
    usr.SEED = 2
    usr.run("average_ni_released@w5")
    config, = [parsed(call, run_words) for call in usr.calls]
    assert [os.path.basename(path) for path in config["generators"]] == [f"ni_released_tail_seed{seed}" for seed in range(1, 6)]
    assert names([config]) == ["average_ni_released_tail_w5_seed2"] and config["selection_window"] == 5 and config["seed"] == 2
    assert config["save_attention"] and not config["inject_noise"] and config["truncation_side"] == "left"
    # the averaged runs themselves are not evaluated again
    finish(usr, tmp_path / "runs", config)
    usr.calls.clear()
    usr.USR_PROBES = ["tail_random"]
    usr.run("probe")
    assert names([parsed(call, run_words) for call in usr.calls]) == ["average_ni_released_tail_w5_seed2__tail_random"]


def test_a_student_takes_the_place_of_five_generators(usr, tmp_path):
    usr.SEED = 2
    alone, student, single, average = train(usr, tmp_path / "runs", "alone_mini", "student_mini", "single_student_mini@w5", "average_mini@w5")
    config, = student
    assert names(student) == ["student_mini_tail_seed2"] and [os.path.basename(path) for path in config["imitate"]] == names(alone) == [f"alone_mini_tail_seed{seed}" for seed in range(6, 11)]
    assert config["generator_only"] and config["seed"] == 2 and config["truncation_side"] == "left" and config["save_attention"] and config["selection_window"] == 1
    assert (config["generator_model"], config["generator_revision"]) == usr.GENERATORS["mini"]
    assert (config["bb_lr"], config["bb_head_lr"], config["num_epochs"], config["valid_subset"]) == (2e-5, 1e-3, 1, 1000)
    # the predictor on its selections differs from the one on the average in the generator only
    assert names(single) == ["single_student_mini_tail_w5_seed2"] and [os.path.basename(path) for path in single[0]["generators"]] == names(student)
    assert {key for key in average[0] if average[0][key] != single[0][key]} == {"generators", "save_path"}
    usr.calls.clear()
    usr.run("student_mini")
    assert usr.calls == []


def test_a_student_waits_for_late_teachers(usr, tmp_path, monkeypatch, capsys):
    # no time for the third generator: nothing that depends on it may start or fail
    clock = [0.0]
    monkeypatch.setattr(usr, "SESSION_START", 0.0)
    monkeypatch.setattr(usr.time, "time", lambda: clock[0])

    def python(*args, ok_codes = (0,)):
        clock[0] += 4*3600
        finish(usr, tmp_path / "runs", parsed(list(map(str, args)), run_words))

    monkeypatch.setattr(usr, "python", python)
    usr.run("alone_mini", "student_mini", "average_mini@w5", "single_student_mini@w5")
    output = capsys.readouterr().out
    assert sorted(os.listdir(tmp_path / "runs")) == ["alone_mini_tail_seed1", "alone_mini_tail_seed2", "logs"]
    assert "student_mini has to wait for alone_mini_tail_seed3, alone_mini_tail_seed4, alone_mini_tail_seed5" in output
    assert "NOT FINISHED" in output and "student_mini_tail_seed1" in output and "PROBLEM" not in output


def test_probes_of_a_student(usr, tmp_path, monkeypatch):
    monkeypatch.setattr(usr, "USR_PROBES", ["tail_random"])
    train(usr, tmp_path / "runs", "alone_mini", "student_mini", "single_student_mini@w5")
    usr.calls.clear()
    usr.run("probe")
    probe, = [parsed(call, run_words) for call in usr.calls]
    assert names([probe]) == ["single_student_mini_tail_w5_seed1__tail_random"] and [os.path.basename(path) for path in probe["generators"]] == ["student_mini_tail_seed1"]


def test_smoke_runs(usr, tmp_path, monkeypatch):
    monkeypatch.setattr(usr, "need", lambda *_: None)
    usr.run("smoke_r6")
    configs = [parsed(call, run_words) for call in usr.calls]
    assert names(configs) == ["smoke_usr_alone_mini", "smoke_usr_alone_bert", "smoke_usr_average", "smoke_usr_student"]
    assert all((config["train_subset"], config["valid_subset"], config["test_subset"], config["num_epochs"]) == (400, 100, 100, 1) for config in configs)
    assert names([{"save_path": path} for path in configs[-1]["imitate"]]) == names(configs)[:2] and configs[-1]["bb_head_lr"] == 1e-3


def test_a_student_of_finished_runs(usr, tmp_path):
    for seed in range(1, 6):
        finished_run(tmp_path / "input" / f"version{seed}" / "runs", f"ni_released_tail_seed{seed}", model = "bert-base-uncased")
    student, single = train(usr, tmp_path / "runs", "student_ni_released", "single_student_ni_released@w5")
    assert names(student) == ["student_ni_released_tail_seed1"] and [os.path.basename(path) for path in student[0]["imitate"]] == [f"ni_released_tail_seed{seed}" for seed in range(1, 6)]
    assert student[0]["generator_model"] is None and student[0]["generator_only"] and not student[0]["inject_noise"]
    usr.calls.clear()
    usr.run("student_ni_released_mini")
    small, = [parsed(call, run_words) for call in usr.calls]
    assert names([small]) == ["student_ni_released_mini_tail_seed1"] and "MiniLM" in small["generator_model"] and small["imitate"] == student[0]["imitate"]
    assert names(single) == ["single_student_ni_released_tail_w5_seed1"] and [os.path.basename(path) for path in single[0]["generators"]] == names(student)


def test_students_of_one_sided_generators(usr, tmp_path):
    methods = {"a2r": 5, "ni": 5, "ni_released": 5, "dr": 3, "vicinal": 3}
    assert {method: len(shares) for method, shares in usr.RANDOM_POSITIVE.items()} == methods
    for method, num_seeds in methods.items():
        for seed in range(1, num_seeds + 1):
            finished_run(tmp_path / "input" / f"{method}{seed}" / "runs", f"{method}_tail_seed{seed}", model = "bert-base-uncased")
    stages = ["student_sides_a2r", "student_sides_all", "single_student_sides_a2r", "single_student_sides_all"]
    assert set(stages) <= set(usr.PARALLEL_STAGES)
    (a2r,), (everyone,), *single = train(usr, tmp_path / "runs", *stages[:2], *[f"{stage}@w5" for stage in stages[2:]])
    assert names([a2r, everyone]) == ["student_sides_a2r_tail_seed1", "student_sides_all_tail_seed1"]
    assert [os.path.basename(path) for path in a2r["imitate"]] == [f"a2r_tail_seed{seed}" for seed in range(1, 6)] and a2r["teacher_random_positive"] == usr.RANDOM_POSITIVE["a2r"]
    # every teacher has its own share
    shares = {f"{method}_tail_seed{seed}": share for method, values in usr.RANDOM_POSITIVE.items() for seed, share in enumerate(values, start = 1)}
    assert {os.path.basename(path): share for path, share in zip(everyone["imitate"], everyone["teacher_random_positive"])} == shares and len(shares) == 21
    assert {key for key in a2r if a2r[key] != everyone[key]} == {"imitate", "teacher_random_positive", "save_path"}
    assert a2r["generator_only"] and "MiniLM" in a2r["generator_model"] and a2r["truncation_side"] == "left" and (a2r["train_subset"], a2r["valid_subset"], a2r["num_epochs"]) == (16000, 1000, 1)
    assert [names(configs) for configs in single] == [["single_student_sides_a2r_tail_w5_seed1"], ["single_student_sides_all_tail_w5_seed1"]]
    assert [names([{"save_path": path} for path in config["generators"]]) for config, in single] == [names([a2r]), names([everyone])]
    assert all(config["train_subset"] is None and config["selection_window"] == 5 for config, in single)
    usr.TRUNCATION = "right"
    with pytest.raises(RuntimeError, match = "TRUNCATION"):
        usr.run("student_sides_a2r")


@pytest.mark.parametrize("stage, missing", [("student_mini", "alone_mini_tail_seed1"), ("single_student_mini", "student_mini_tail_seed1"), ("student_ni_released", "ni_released_tail_seed1"),
                                            ("student_sides_all", "a2r_tail_seed1")])
def test_a_student_needs_its_teachers(usr, stage, missing):
    with pytest.raises(RuntimeError, match = missing):
        usr.run(stage)


def test_attached_versions(usr, tmp_path, monkeypatch, capsys):
    paths = {"me/notebook/versions/3": "first", "me/notebook/versions/4": "second", "me/notebook/versions/5": "second"}
    requested = []

    def notebook_output_download(handle):
        requested.append(handle)
        return str(tmp_path / "input" / paths[handle])

    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(notebook_output_download = notebook_output_download))
    finished_run(tmp_path / "input" / "first" / "runs", "hatexplain_a2r_e30_seed1")
    finished_run(tmp_path / "input" / "second" / "runs", "hatexplain_a2r_e30_seed2")
    usr.ATTACH = list(paths)[:2]
    usr.run("inputs")
    usr.run("inputs")
    assert requested == list(paths)[:2]
    output = capsys.readouterr().out
    assert "2 runs under" in output and "2 of them with their models" in output and "hatexplain_a2r_e30_seed2" in output and "NO MODELS" not in output
    # an output whose models are gone
    os.remove(tmp_path / "input" / "second" / "runs" / "hatexplain_a2r_e30_seed2" / "checkpoints" / "bb_model.pt")
    usr.run("inputs")
    output = capsys.readouterr().out
    assert "1 of them with their models" in output and [line.split()[1:3] for line in output.splitlines() if line.startswith("hatexplain_a2r_e30_seed2")] == [["NO", "MODELS"]]
    # two versions in the same folder: one would hide the other
    usr.ATTACH = list(paths)
    with pytest.raises(RuntimeError, match = "versions/5 at the same place as me/notebook/versions/4"):
        usr.run("inputs")


def test_missing_generators_are_named(usr):
    with pytest.raises(RuntimeError, match = "alone_mini_tail_seed1, .*alone_mini_tail_seed5"):
        usr.run("average_mini")


def test_generators_of_an_attached_session(usr, tmp_path):
    train(usr, tmp_path / "input" / "notebook" / "runs", "alone_mini")
    usr.calls.clear()
    usr.run("average_mini@w5")
    paths = parsed(usr.calls[0], run_words)["generators"]
    assert len(paths) == 5 and all(path.startswith(str(tmp_path / "input")) for path in paths)


def test_probes_and_table_of_an_averaged_run(usr, tmp_path, monkeypatch):
    monkeypatch.setattr(usr, "USR_PROBES", ["tail_random"])
    train(usr, tmp_path / "runs", "alone_mini", "average_mini@w5")
    usr.calls.clear()
    usr.run("probe")
    # generators have no predictor to probe
    probes = [parsed(call, run_words) for call in usr.calls]
    assert names(probes) == ["average_mini_tail_w5_seed1__tail_random"]
    assert len(probes[0]["generators"]) == 5 and probes[0]["selection_method"] == "random" and not probes[0]["train"]
    usr.calls.clear()
    usr.run("table")
    assert not any("alone_" in argument for argument in usr.calls[0])


def test_prepared_datasets(kaggle, tmp_path):
    kaggle.DATASET = "hatexplain"
    alone, average = train(kaggle, tmp_path / "runs", "alone_mini", "average_mini")
    assert names(alone)[0] == "hatexplain_alone_mini_e30_seed1" and names(average) == ["hatexplain_average_mini_e30_seed1"]
    assert average[0]["mask_special_tokens"] and average[0]["sparsity"] == 0.1 and average[0]["num_epochs"] == 30


def test_not_for_multirc(kaggle):
    kaggle.DATASET = "multirc"
    with pytest.raises(RuntimeError, match = "not available"):
        kaggle.run("alone_mini")


def finished_run(root, name, F1 = 0.25, **config):
    path = root / name
    (path / "checkpoints").mkdir(parents = True)
    for model in ("bb_model.pt", "rp_model.pt"):
        (path / "checkpoints" / model).write_bytes(b"")
    (path / "config.json").write_text(json.dumps(config))
    (path / "results.json").write_text(json.dumps({"rationales": {"micro": {"F1": F1}}}))


@pytest.mark.parametrize("dataset, module, options", [
    ("multirc", "run_ce", {"generator": "joint", "document_attention": True}),
    ("hatexplain", "run_words", {"sparsity": 0.1, "mask_special_tokens": True})])
def test_attention_of_finished_runs(kaggle, tmp_path, monkeypatch, capsys, dataset, module, options):
    kaggle.DATASET = dataset
    attached = tmp_path / "input" / "notebook" / "runs"
    finished_run(attached, f"{dataset}_a2r_seed1", **options)
    finished_run(attached, f"{dataset}_a2r_seed2", **options)
    finished_run(attached, "fever_a2r_seed1", **options)
    calls, again = [], {"F1": 0.2501}

    def python(name, *args, ok_codes = (0,)):
        call = [name, *map(str, args)]
        calls.append(parsed(call, __import__(module)))
        assert name == f"{module}.py"
        with open(os.path.join(calls[-1]["save_path"], "results.json"), "w") as f:
            json.dump({"rationales": {"micro": again}}, f)

    monkeypatch.setattr(kaggle, "python", python)
    kaggle.run("attention")
    assert sorted(names(calls)) == [f"{dataset}_a2r_seed1__attention", f"{dataset}_a2r_seed2__attention"]
    for config in calls:
        assert config["save_attention"] and config["evaluate"] and not config["train"]
        assert {key: config[key] for key in options} == options
        assert os.path.exists(os.path.join(config["save_path"], "checkpoints", "bb_model.pt"))
    # finished evaluations are not repeated
    kaggle.run("attention")
    assert len(calls) == 2
    assert "PROBLEM" not in capsys.readouterr().out
    # a run that does not reproduce its F1 and one that fails are reported, and the session goes on
    finished_run(attached, f"{dataset}_ni_seed1", F1 = 0.3, **options)
    finished_run(attached, f"{dataset}_ni_seed2", **options)

    def sometimes(name, *args, ok_codes = (0,)):
        if any("ni_seed2" in str(argument) for argument in args):
            raise RuntimeError("out of memory")
        python(name, *args)

    monkeypatch.setattr(kaggle, "python", sometimes)
    kaggle.run("attention", "pack")
    output = capsys.readouterr().out
    assert "2 PROBLEM(S)" in output and f"{dataset}_ni_seed1 does not reproduce its F1: 30.0 before, 25.0 now" in output
    assert f"{dataset}_ni_seed2__attention failed" in output and os.path.exists(tmp_path / "results.tar.gz")
