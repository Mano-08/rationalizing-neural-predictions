"""Agreement between runs that differ in their random seed only, and the average of their attention.

Reads the attention.npz files of finished runs (--save_attention) and needs no GPU:
    python agreement.py ../results --include tail --window 5
Runs form a group if their names differ in "_seed<N>" only. For every group:
  single, averaged    micro F1 of the runs, and of the selection by their mean attention
  gain                averaged minus mean single F1, with a 95% bootstrap interval over documents
  curve               micro F1 of averages of 1, ..., K runs
  overlap             share of one run's selection that another run selects too (mean over pairs)
  kappa               the same corrected for chance: 0 = independent selections, 1 = identical
  vote_value          how much more often a unit is annotated if all seeds select it than if none does (slope of the
                      annotation on the share of seeds that select the unit). With kappa, it gives the F1 of one run:
                          F1 - F1 of a random selection = constant * kappa * vote_value,
                      where the constant depends on the data and the selection rate only (decompose)
  kappa_curve         agreement of averages of 1, ..., K-1 runs with a run that is not part of the average
  predicted_curve     their F1 as kappa_curve predicts it: averaging multiplies the distance to the F1 of a random
                      selection by kappa_curve/kappa, if the share of annotated units is linear in the votes. This
                      holds for averages of the group's own runs; agreement does not rank different methods
  ceiling             F1 that no average of any number of runs exceeds under the same assumption: the agreement of
                      a selection with a fresh seed is at most sqrt(kappa) (Cauchy-Schwarz inequality)
  calibration         a test of this assumption: units grouped by the number of other runs that select them (0 to
                      K-1); per group, the share that the run left out selects and the share that is annotated. The
                      points of the groups should lie on a line, whose slope is vote_value
  iou                 the same as single, averaged and gain for IOU-F1 (partial matches of spans, threshold 0.1)
With --across, the groups are also compared with each other. For every other group, "across" holds two values
and their standard errors over the seeds of both (relate):
  same_votes          do the two methods vote for the same units? 1 = the same, however well their seeds agree
  gap                 mean_single minus the F1 that the group would have if it were a noisier or less noisy version
                      of the other one. The rest of the difference between the two comes from agreement alone
Overlap, kappa, kappa_curve (and so the relative gain from averaging) and same_votes need no human annotation."""
import argparse
import glob
import itertools
import json
import os
import re

import numpy as np


def smooth(scores, window):
    # mean over the window around each token, as --selection_window (models.TopkSelector):
    # the window ends at the first token, and [SEP] and padding after the last one count as zeros
    if window == 1:
        return scores
    half = window//2
    return np.convolve(np.pad(scores, half), np.ones(window), "valid")/(np.minimum(np.arange(len(scores)), half) + half + 1)


def select(scores, sparsity, window = 1):
    # the highest-scoring share of the tokens or sentences; those cut off (-inf) do not count
    size = max(1, round(sparsity*int((scores > -np.inf).sum())))
    return np.isin(np.arange(len(scores)), np.argsort(-smooth(scores, window), kind = "stable")[:size])


def load_run(path):
    # scores and annotation of every document: its wordpieces (without special tokens) or its sentences
    with np.load(path) as data:
        lengths, attention, gold = data["lengths"], data["attention"].astype(float), data["gold"].astype(bool)
        real = data["word_ids"] >= 0 if "word_ids" in data.files else np.ones(len(attention), dtype = bool)
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    return [(attention[a:b][real[a:b]], gold[a:b][real[a:b]]) for a, b in zip(bounds, bounds[1:])]


def find_groups(roots, include = "", exclude = None):
    groups = {}
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "attention.npz"), recursive = True)):
            name = os.path.basename(os.path.dirname(path))
            match = re.search(r"_seed(\d+)", name)
            if match is None or "smoke" in name or not re.search(include, name) or (exclude and re.search(exclude, name)):
                continue
            seeds = groups.setdefault(name.replace(match[0], "", 1), {})
            if int(match[1]) in seeds:
                raise ValueError(f"Two runs are named {name}: {seeds[int(match[1])]} and {path}")
            seeds[int(match[1])] = path
    return groups


def f1(counts, documents = None):
    # micro F1 in percent; counts: true positives, selected and annotated units of every document
    totals = counts.sum(0) if documents is None else counts[documents].sum(1)
    return 200*totals[..., 0]/np.maximum(totals[..., 1] + totals[..., 2], 1)


def count(selections, gold):
    return np.array([(np.sum(s & g), np.sum(s), np.sum(g)) for s, g in zip(selections, gold)], dtype = float)


def spans(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return edges.reshape(-1, 2)


def count_iou(selections, gold, threshold = 0.1):
    # as count, for IOU-F1: tokens of the selected spans whose intersection over union with an
    # annotated span reaches the threshold, selected tokens and annotated tokens (run_words.evaluate)
    counts = []
    for s, g in zip(selections, gold):
        matched, targets = 0, spans(g)
        for start, end in spans(s):
            shared = np.minimum(end, targets[:, 1]) - np.maximum(start, targets[:, 0])
            union = end - start + targets[:, 1] - targets[:, 0] - np.maximum(shared, 0)
            matched += (end - start)*bool(np.any(np.maximum(shared, 0)/(union + 1e-6) >= threshold))
        counts.append((matched, np.sum(s), np.sum(g)))
    return np.array(counts, dtype = float)


def decompose(sizes, lengths, annotated, visible, hits, shared):
    """F1 above random = constant * kappa * vote_value, exact in expectation over seeds.

    Arguments: per document (last axis), the number of selected units, of units, of annotated units
    (all, and those that were not cut off), of selected annotated units (mean over runs) and of units
    selected by two runs (mean over pairs).
    With s the selection of a seed, p its mean over seeds and g the annotation, all centered within
    documents, F1 - random = 2 E[s]g/(sizes + annotated) and kappa = p*p/s*s, since E[s*s'] = p*p for
    two independent seeds; vote_value is the least-squares slope p*g/p*p."""
    total = lambda values: values.sum(-1)
    selected, above_random = total(sizes - sizes**2/lengths), total(hits - sizes*visible/lengths)
    kappa = total(shared - sizes**2/lengths)/selected
    with np.errstate(invalid = "ignore", divide = "ignore"):
        value = np.where(kappa > 0, above_random/(kappa*selected), np.nan)
    return {"kappa": kappa, "vote_value": value, "constant": 200*selected/total(sizes + annotated)}


def calibrate(selections, gold):
    # selections: for every run the selected units of all documents, as one array each; gold accordingly
    votes = np.sum(selections, 0)
    groups = np.zeros((len(selections), 3))
    for selected in selections:
        others = votes - selected
        for number in range(len(selections)):
            members = others == number
            groups[number] += members.sum(), selected[members].sum(), gold[members].sum()
    # empty groups are left out
    return [{"votes": number, "units": int(units), "selected": float(selected/units), "annotated": float(annotated/units)}
            for number, (units, selected, annotated) in enumerate(groups) if units > 0]


def compare(runs, sparsity, window = 1, num_samples = 2000, seed = 0, iou = False):
    """runs: for every seed the output of load_run."""
    gold = [document_gold for _, document_gold in runs[0]]
    if window > 1 and any((document == -np.inf).any() for document, _ in runs[0]):
        raise ValueError("Windows are for tokens, not for sentences")
    if any(len(run) != len(gold) or any(not np.array_equal(g, h) for (_, g), h in zip(run, gold)) for run in runs):
        raise ValueError("The runs were not evaluated on the same documents")
    scores = [[document_scores for document_scores, _ in run] for run in runs]
    selections = [[select(document, sparsity, window) for document in run] for run in scores]
    counts = [count(run, gold) for run in selections]
    report = {"runs": len(runs), "documents": len(gold), "single": [float(f1(c)) for c in counts]}
    report["mean_single"] = float(np.mean(report["single"]))
    # annotated units that were cut off (-inf) cannot be selected, but count as misses
    sizes, annotated = counts[0][:, 1], counts[0][:, 2]
    lengths = np.array([np.sum(document > -np.inf) for document in scores[0]], dtype = float)
    visible = np.array([np.sum(g & (document > -np.inf)) for g, document in zip(gold, scores[0])], dtype = float)
    report["random"] = float(f1(np.stack([sizes*visible/lengths, sizes, annotated], 1)))
    if iou:
        report["iou"] = {"mean_single": float(np.mean([f1(count_iou(run, gold)) for run in selections]))}
    if len(runs) == 1:
        return report

    averaged_selections = [select(np.mean(document, 0), sparsity, window) for document in zip(*scores)]
    averaged = count(averaged_selections, gold)
    documents = np.random.default_rng(seed).integers(0, len(gold), (num_samples, len(gold)))

    def interval(averaged, counts):
        gains = f1(averaged, documents) - np.mean([f1(c, documents) for c in counts], 0)
        return [float(value) for value in np.percentile(gains, [2.5, 97.5])]

    if iou:
        iou_counts, iou_averaged = [count_iou(run, gold) for run in selections], count_iou(averaged_selections, gold)
        report["iou"] = {"mean_single": report["iou"]["mean_single"], "averaged": float(f1(iou_averaged)),
                         "gain_interval": interval(iou_averaged, iou_counts)}
    pairs = list(itertools.combinations(range(len(runs)), 2))
    shared = {(a, b): np.array([np.sum(s & t) for s, t in zip(selections[a], selections[b])], dtype = float) for a, b in pairs}
    columns_of = lambda kept: [sizes, lengths, annotated, visible, np.mean([counts[r][:, 0] for r in kept], 0),
                               np.mean([shared[pair] for pair in pairs if set(pair) <= set(kept)], 0)]
    columns = columns_of(range(len(runs)))
    parts, resampled = decompose(*columns), decompose(*[column[documents] for column in columns])
    # standard errors over the choice of the seeds (jackknife)
    left_out = [decompose(*columns_of([r for r in range(len(runs)) if r != out])) for out in range(len(runs))] if len(runs) > 2 else []

    def seed_error(key):
        values = np.array([part[key] for part in left_out])
        return float(np.sqrt((len(values) - 1)*np.var(values))) if len(values) > 0 and np.isfinite(values).all() else None

    # averages of 1, ..., K runs, over all subsets: their F1, and their agreement with the other runs
    curve, kappa_curve, by_chance = [], [], sizes**2/lengths
    for size in range(1, len(runs) + 1):
        subset_f1, agreements = [], []
        for subset in subsets_of(len(runs), size):
            average = [select(np.mean([scores[r][i] for r in subset], 0), sparsity, window) for i in range(len(gold))]
            subset_f1.append(f1(count(average, gold)))
            agreements += [np.sum([np.sum(s & t) for s, t in zip(average, selections[r])] - by_chance)/np.sum(sizes - by_chance)
                           for r in range(len(runs)) if r not in subset]
        curve.append(float(np.mean(subset_f1)))
        kappa_curve += [float(np.mean(agreements))] if agreements else []
    above_random = report["mean_single"] - report["random"]
    shown = np.concatenate([document > -np.inf for document in scores[0]])
    report.update({
        "averaged": float(f1(averaged)),
        "gain": float(f1(averaged)) - report["mean_single"],
        "gain_interval": interval(averaged, counts),
        "overlap": float(np.mean(columns[-1]/sizes)),
        **{key: float(value) for key, value in parts.items()},
        **{f"{key}_interval": [float(value) for value in np.nanpercentile(resampled[key], [2.5, 97.5])] if np.isfinite(parts[key]) else None
           for key in ("kappa", "vote_value")},
        **{f"{key}_seed_error": seed_error(key) for key in ("kappa", "vote_value")},
        "calibration": calibrate([np.concatenate(run)[shown] for run in selections], np.concatenate(gold)[shown]),
        "curve": curve,
        "kappa_curve": kappa_curve,
        "predicted_curve": [report["random"] + above_random*value/parts["kappa"] for value in kappa_curve] if parts["kappa"] > 0 else None,
        "ceiling": float(report["random"] + above_random/np.sqrt(parts["kappa"])) if parts["kappa"] > 0 else None,
    })
    return report


def relate(products, above_random, first, second, seeds):
    """Compares two methods by the votes of their runs.

    products: inner products of the selections of all runs, centered within documents; above_random: their F1
    minus that of a random selection; first, second: the rows of the runs of the two methods; seeds: the seed
    of every row. With p and q the shares of votes of the two methods, centered:
      same_votes = p*q/(|p||q|). Two runs agree less than the votes of their methods, because every run is a
          noisy sample of its method, so the agreement across the methods is divided by the most that the
          noise allows (Spearman's correction for attenuation, 1904). An estimate can exceed 1
      gap = F1 above random of the first method - p*q/q*q times that of the second: 0 if p = c*q
    Runs with the same seed are not compared with each other, because they saw the data in the same order.
    Returns for both the value and its standard error over the seeds (jackknife), None if undefined."""
    def statistics(first, second):
        across = [products[a, b] for a in first for b in second if seeds[a] != seeds[b]]
        within = [np.mean([products[a, b] for a, b in itertools.combinations(rows, 2)]) for rows in (first, second)]
        if not across or min(within) <= 0:
            return np.array([np.nan, np.nan])
        return np.array([np.mean(across)/np.sqrt(within[0]*within[1]),
                         np.mean(above_random[first]) - np.mean(across)/within[1]*np.mean(above_random[second])])

    first, second = list(first), list(second)
    values, variances = np.full(2, np.nan), np.full(2, np.nan)
    if min(len(first), len(second)) >= 2:
        values = statistics(first, second)
    if min(len(first), len(second)) >= 3:
        variances = sum((len(rows) - 1)*np.var([statistics(*[[row for row in kept if row != out] for kept in (first, second)]) for out in rows], axis = 0)
                        for rows in (first, second))
    finite = lambda number: float(number) if np.isfinite(number) else None
    return {name: [finite(value), finite(np.sqrt(variance))] for name, value, variance in zip(("same_votes", "gap"), values, variances)}


def across_groups(groups, sparsity, window = 1):
    # groups: name -> {seed: output of load_run}; compares those that were evaluated on the same documents
    selections, documents, rows, seeds = [], {}, {}, []
    for name, runs in groups.items():
        for seed, run in sorted(runs.items()):
            selections.append(np.concatenate([select(document, sparsity, window) for document, _ in run]))
            rows.setdefault(name, []).append(len(seeds))
            seeds.append(seed)
        documents[name] = run
    shape = {name: [(int((scores > -np.inf).sum()), gold.tolist()) for scores, gold in run] for name, run in documents.items()}
    report = {name: {} for name in groups}
    for first, second in itertools.permutations(groups, 2):
        if shape[first] != shape[second]:
            continue
        gold = np.concatenate([gold for _, gold in documents[first]])
        lengths = np.array([length for length, _ in shape[first]], dtype = float)
        visible = np.array([np.sum(gold & (scores > -np.inf)) for scores, gold in documents[first]], dtype = float)
        chosen = np.array([selections[row] for row in rows[first] + rows[second]], dtype = np.float32)
        sizes = np.array([max(1, round(sparsity*length)) for length in lengths])
        # inner products of the centered selections with each other and with the annotation, for equal sizes
        products = np.asarray(chosen @ chosen.T, dtype = float) - np.sum(sizes**2/lengths)
        above_random = 200*(np.asarray(chosen @ gold.astype(np.float32), dtype = float) - np.sum(sizes*visible/lengths))/(np.sum(sizes) + np.sum(gold))
        count = len(rows[first])
        report[first][second] = relate(products, above_random, range(count), range(count, len(chosen)), [seeds[row] for row in rows[first] + rows[second]])
    return report


def subsets_of(num_runs, size, limit = 10):
    subsets = list(itertools.combinations(range(num_runs), size))
    return subsets if len(subsets) <= limit else [subsets[i] for i in np.linspace(0, len(subsets) - 1, limit).astype(int)]


def main(args):
    reports, loaded = {}, {}
    print(f"{'group':38s} runs random single averaged  gain [95% interval]  overlap kappa  vote value")
    for name, seeds in sorted(find_groups(args.roots, args.include, args.exclude).items()):
        runs = {seed: load_run(path) for seed, path in sorted(seeds.items())}
        report = compare(list(runs.values()), args.sparsity, args.window, args.num_samples, iou = args.iou)
        reports[name] = {"seeds": sorted(seeds), **report}
        line = f"{name:38s} {report['runs']:4d} {report['random']:6.1f} {report['mean_single']:6.1f}"
        if report["runs"] > 1:
            line += (f" {report['averaged']:8.1f} {report['gain']:+5.1f} [{report['gain_interval'][0]:+.1f}, {report['gain_interval'][1]:+.1f}]"
                     f"     {report['overlap']:.2f}    {report['kappa']:.2f}   {report['vote_value']:.2f}")
        if args.iou:
            line += f"  IOU {report['iou']['mean_single']:.1f}" + (f" -> {report['iou']['averaged']:.1f}" if report["runs"] > 1 else "")
        print(line, flush = True)
        if args.across:
            loaded[name] = runs
    if len(reports) == 0:
        raise SystemExit("No attention.npz of a run named ..._seed<N> found")
    if args.across:
        show = lambda pair, digits: "undefined" if pair[0] is None else f"{pair[0]:.{digits}f}" + ("" if pair[1] is None else f" ({pair[1]:.{digits}f})")
        print("group, compared with                                                          same votes    gap in F1  (standard errors over seeds)")
        for name, others in across_groups(loaded, args.sparsity, args.window).items():
            reports[name]["across"] = others
            for other, values in others.items():
                print(f"{name:38s} {other:38s} {show(values['same_votes'], 2):>12s} {show(values['gap'], 1):>12s}")
    if args.save_path:
        with open(args.save_path, "w") as f:
            json.dump(reports, f, indent = 1)


def parse_args():
    parser = argparse.ArgumentParser()
    # Folders searched for attention.npz
    parser.add_argument("roots", nargs = "+")
    # Regular expressions on the names of the runs
    parser.add_argument("--include", type = str, default = "")
    parser.add_argument("--exclude", type = str, default = None)
    parser.add_argument("--sparsity", type = float, default = 0.2)
    parser.add_argument("--window", type = int, default = 1)
    # Token-level data: report IOU-F1 too
    parser.add_argument("--iou", action = "store_true")
    # Compare the groups with each other: do they vote for the same units?
    parser.add_argument("--across", action = "store_true")
    # Bootstrap samples
    parser.add_argument("--num_samples", type = int, default = 2000)
    parser.add_argument("--save_path", type = str, default = None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
