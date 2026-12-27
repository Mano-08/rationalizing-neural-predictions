"""Which class does a model look for evidence of? Two tests without annotated rationales, and averages in which every model counts where it looks.

A classifier of two classes needs the evidence for one of them only: "nothing found" can stand for the other. Reads the
output of finished runs and needs no GPU. For every run, <run>__<attention>/attention.npz (--save_attention) holds the
attention of its generator, per_example.json in the same folder the answers of its rationale-based predictor, and
<run>__<random>/per_example.json its answers when it reads random selections (--selection_method random):
    python sides.py ../results --attention tail --random tail_random --window 5
The answers of a run trained with phrases (_w<N> in its name) are read from <run>__<attention>_w<N> if this folder exists.
For every run:
  random_positive     share of the documents that its predictor assigns to class 1 if it reads random selections. No
                      annotated rationale is needed
  looks_for           the classes whose evidence it looks for: both, or only the one that it does not predict from random
                      selections, if these get the same answer in more than --threshold of the documents
  words_lean          only with --train and --texts (the word test): for either class, the share of the documents with this
                      prediction in which the selected words speak for it more than the whole document does. A word speaks
                      for a class by its log odds in the training documents of the two classes. More than half: the model
                      looks for this class. Random selections are at one half. The task must be one in which single words
                      speak for a class
  above_random        micro F1 minus that of random selections of the same sizes, on the documents of either label. This
                      needs annotated rationales and shows whether the test is right
For every group of runs that differ in their seed only, and for all runs together ("all"):
  classes_looked_for  mean share of the two classes whose evidence its runs look for (0.5 to 1)
  single, averaged    mean micro F1 of the runs, and that of the selection by their mean attention
  weighted            the same if every run counts by its evidence (evidence_weights): one minus the share of the predicted
                      label among its answers to random selections. The predicted label is that of most of the group's
                      predictors, so the selection depends on it
  gain                weighted minus averaged, with a 95% bootstrap interval over documents"""
import argparse
import collections
import json
import os
import re

import numpy as np

from agreement import count, count_iou, f1, find_groups, load_run, select
from metrics import is_trivial


def read_answers(folder, labels):
    # the predicted labels: stored as such, or as whether the prediction of every document was correct
    with open(os.path.join(folder, "per_example.json")) as f:
        records = json.load(f)
    answers = np.array(records["pred"] if "pred" in records else np.where(records["correct"], labels, 1 - labels))
    if len(answers) != len(labels):
        raise ValueError(f"{folder} has {len(answers)} documents instead of {len(labels)}")
    return answers


def read_labels(path):
    with np.load(path) as data:
        labels = data["labels"]
    if not set(labels) <= {0, 1}:
        raise ValueError("The test is written for two classes, 0 and 1")
    return labels


def looks_for(random_positive, threshold = 0.9):
    # classes whose evidence a model looks for, from the share of class 1 among its answers to random selections
    if random_positive > threshold:
        return [0]
    return [1] if random_positive < 1 - threshold else [0, 1]


def word_log_odds(train, min_documents = 20, smoothing = 5):
    """How much a word speaks for class 1: the logarithm of the share of the training documents of class 1 that contain it,
    minus that of class 0. Stopwords, punctuation and words in fewer than min_documents documents are left out."""
    documents, sizes = [collections.Counter(), collections.Counter()], [0, 0]
    with open(train) as f:
        for line in f:
            words, label = json.loads(line)[:2]
            documents[label].update({str(word) for word in words})
            sizes[label] += 1
    share = lambda word, label: np.log((documents[label][word] + smoothing)/(sizes[label] + 2*smoothing))
    return {word: float(share(word, 1) - share(word, 0)) for word in set(documents[0]) | set(documents[1])
            if documents[0][word] + documents[1][word] >= min_documents and not is_trivial(word)}


def read_words(path, texts):
    # the word behind every score of load_run. texts: the documents of the run in the same order, as [words, label, ...]
    with np.load(path) as data:
        lengths, labels, word_ids = data["lengths"], data["labels"], data["word_ids"]
    if len(texts) < len(labels) or any(text[1] != label for text, label in zip(texts, labels)):
        raise ValueError(f"{path} was not written for these documents")
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    return [[str(text[0][i]) for i in word_ids[a:b] if i >= 0] for text, a, b in zip(texts, bounds, bounds[1:])]


def words_lean(selections, words, odds, answers):
    # for either class: share of the documents with this prediction whose selected words speak for it more than all words
    lean = []
    for selected, document in zip(selections, words):
        values = np.array([odds.get(word, 0.0) for word in document])
        lean.append(values[selected].mean() - values.mean() if selected.any() else 0.0)
    lean, answers = np.array(lean), np.asarray(answers)
    return [float(np.mean(lean[answers == label]*sign > 0)) if (answers == label).any() else None for label, sign in ((0, -1), (1, 1))]


def evidence_weights(random_positive, votes):
    """Weight of every model (columns) in every document (rows): one minus the share of the predicted label among the
    model's answers to random selections. votes: share of the models that assign the document to class 1. If the models
    are divided equally, or none of them looks for the predicted class, all count the same."""
    random_positive, votes = np.asarray(random_positive, dtype = float), np.asarray(votes, dtype = float)[:, None]
    weights = np.where(votes > 0.5, 1 - random_positive, np.where(votes < 0.5, random_positive, 1.0))
    return np.where(weights.sum(1, keepdims = True) > 1e-6, weights, 1.0)


def combine(runs, weights, sparsity, window = 1):
    # selection by the weighted mean of the runs' attention
    return [select(np.average([run[i][0] for run in runs], axis = 0, weights = weights[i]), sparsity, window) for i in range(len(runs[0]))]


def above_random(selections, gold):
    # micro F1 minus the expected micro F1 of random selections of the same sizes
    counts = count(selections, gold)
    chance = counts.copy()
    chance[:, 0] = counts[:, 1]*counts[:, 2]/np.array([len(g) for g in gold])
    return float(f1(counts) - f1(chance))


def examine(attention, random_answers, labels, sparsity, window = 1, threshold = 0.9):
    share = float(np.mean(random_answers))
    report = {"random_positive": share, "looks_for": looks_for(share, threshold)}
    gold = [g for _, g in attention]
    if any(g.any() for g in gold):
        selections = [select(scores, sparsity, window) for scores, _ in attention]
        report["f1"] = float(f1(count(selections, gold)))
        report["above_random"] = [above_random([selections[i] for i in documents], [gold[i] for i in documents])
                                  for documents in (np.flatnonzero(labels == label) for label in (0, 1))]
    return report


def average(runs, answers, random_positive, sparsity, window = 1, num_samples = 2000, seed = 0):
    # runs: for every model the output of load_run; answers: its predicted labels
    gold = [g for _, g in runs[0]]
    votes = np.mean(answers, axis = 0)
    counts = {}
    for name, weights in (("averaged", np.ones((len(gold), len(runs)))), ("weighted", evidence_weights(random_positive, votes))):
        selections = combine(runs, weights, sparsity, window)
        counts[name] = count(selections, gold), count_iou(selections, gold)
    samples = np.random.default_rng(seed).integers(len(gold), size = (num_samples, len(gold)))
    report = {name: float(f1(tokens)) for name, (tokens, _) in counts.items()}
    report["gain"] = report["weighted"] - report["averaged"]
    report["gain_interval"] = [float(v) for v in np.percentile(f1(counts["weighted"][0], samples) - f1(counts["averaged"][0], samples), [2.5, 97.5])]
    report["iou"] = {name: float(f1(spans)) for name, (_, spans) in counts.items()}
    return report


def main(args):
    groups, reports = {}, {"runs": {}, "groups": {}}
    odds, texts = None, None
    if args.train:
        odds = word_log_odds(args.train)
        with open(args.texts) as f:
            texts = [json.loads(line) for line in f]
    print(f"{'run':38s} random -> 1  looks for  F1 above random, label 0 | 1{'  words lean to the prediction, 0 | 1' if odds else ''}")
    for name, seeds in sorted(find_groups(args.roots, args.include, args.exclude).items()):
        if not name.endswith(f"__{args.attention}"):
            continue
        for seed, path in sorted(seeds.items()):
            folder = os.path.dirname(path)
            run = folder[:-len(f"__{args.attention}")]
            phrases = re.search(r"_w(\d+)", os.path.basename(run))
            own = f"{run}__{args.attention}_w{phrases[1]}" if phrases else folder
            labels, attention = read_labels(path), load_run(path)
            answers = read_answers(own if os.path.exists(os.path.join(own, "per_example.json")) else folder, labels)
            report = examine(attention, read_answers(f"{run}__{args.random}", labels), labels, args.sparsity, args.window, args.threshold)
            if odds:
                report["words_lean"] = words_lean([select(scores, args.sparsity, args.window) for scores, _ in attention], read_words(path, texts), odds, answers)
            reports["runs"][os.path.basename(run)] = report
            groups.setdefault(name[:-len(f"__{args.attention}")], []).append((attention, answers, report))
            line = f"{os.path.basename(run):38s} {100*report['random_positive']:9.0f}%  {' and '.join(str(c) for c in report['looks_for']):9s}"
            if "above_random" in report:
                line += f"  {report['above_random'][0]:5.1f} | {report['above_random'][1]:5.1f}"
            if "words_lean" in report:
                line += "            " + " | ".join("   -" if share is None else f"{100*share:3.0f}%" for share in report["words_lean"])
            print(line, flush = True)
    if len(groups) == 0:
        raise SystemExit(f"No runs ..._seed<N>__{args.attention} with an attention.npz found")
    if len(groups) > 1:
        groups["all"] = [member for members in groups.values() for member in members]
    print(f"\n{'group':38s} runs  classes looked for  single averaged weighted  gain [95% interval]    IOU-F1 averaged weighted")
    for name, members in groups.items():
        runs, answers, tests = zip(*members)
        report = {"runs": len(runs), "classes_looked_for": float(np.mean([len(test["looks_for"])/2 for test in tests]))}
        if "f1" in tests[0]:
            report.update(single = float(np.mean([test["f1"] for test in tests])),
                          **average(runs, answers, [test["random_positive"] for test in tests], args.sparsity, args.window, args.num_samples))
        reports["groups"][name] = report
        line = f"{name:38s} {report['runs']:4d}  {report['classes_looked_for']:18.2f}"
        if "single" in report:
            line += (f"  {report['single']:6.1f} {report['averaged']:8.1f} {report['weighted']:8.1f} {report['gain']:+5.1f} [{report['gain_interval'][0]:+.1f}, {report['gain_interval'][1]:+.1f}]"
                     f"          {report['iou']['averaged']:8.1f} {report['iou']['weighted']:8.1f}")
        print(line, flush = True)
    if args.save_path:
        with open(args.save_path, "w") as f:
            json.dump(reports, f, indent = 1)


def parse_args():
    parser = argparse.ArgumentParser()
    # Folders searched for attention.npz
    parser.add_argument("roots", nargs = "+")
    # Names of the two evaluations of every run (the part after "__")
    parser.add_argument("--attention", type = str, default = "tail")
    parser.add_argument("--random", type = str, default = "tail_random")
    # Regular expressions on the names of the runs
    parser.add_argument("--include", type = str, default = "")
    parser.add_argument("--exclude", type = str, default = None)
    parser.add_argument("--sparsity", type = float, default = 0.2)
    parser.add_argument("--window", type = int, default = 1)
    # A model looks for one class only if it gives the same answer to more than this share of random selections
    parser.add_argument("--threshold", type = float, default = 0.9)
    # The word test: training documents, and the documents of the runs, both as lines of [words, label, ...]
    parser.add_argument("--train", type = str, default = None)
    parser.add_argument("--texts", type = str, default = None)
    parser.add_argument("--num_samples", type = int, default = 2000)
    parser.add_argument("--save_path", type = str, default = None)
    args = parser.parse_args()
    if (args.train is None) != (args.texts is None):
        parser.error("--train and --texts belong together")
    return args


if __name__ == "__main__":
    main(parse_args())
