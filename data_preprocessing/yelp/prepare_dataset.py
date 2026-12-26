"""Yelp reviews (positive or negative) in the format of the USR files, one JSON list per line.

Training and validation: Yelp polarity (Zhang et al., 2015), yelp_review_polarity_csv.tgz.
Test: Yelp-HAT (Sen et al., ACL 2020), github.com/cansusen/Human-Attention-for-Text-Classification.
Its annotators decided whether a review is positive or negative and marked the words that
show it, so there is evidence for both classes.

  - Test: the reviews with at least three annotators, if at least two of the first three chose
    the label of the review. A word is evidence if at least two of the annotators who chose the
    label marked it; reviews without such a word are dropped.
  - Training and validation: reviews of 50 to 200 words, the range of Yelp-HAT, without copies
    of its reviews (some of them are in Yelp polarity) and without duplicates; the same number
    of both classes, drawn with a fixed seed.

The texts are lowercased, and punctuation is split off. A punctuation mark at the edge of a
marked word is evidence only if the next word on that side is marked as well.

train.jsonl and valid.jsonl hold [tokens, label] (1 = positive), test.jsonl [tokens, label,
ranges] with the ranges [start, end) of the evidence; stats.json reports sizes and removals.

    python prepare_dataset.py --yelp_path yelp_review_polarity_csv.tgz --hat_path FOLDER --data_path OUT
"""
import collections
import csv
import glob
import io
import json
import os
import random
import re
import statistics
import tarfile
from argparse import ArgumentParser

SPAN = re.compile(r"<span(.*?)/span>", re.S)
PIECE = re.compile(r"\w+|[^\w\s]")
ANSWERS = {0: "no", 1: "yes"}


def normalize(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def clean(text):
    # Yelp polarity writes line breaks as \n and quotes as \"
    return text.replace("\\n", " ").replace('\\"', '"')


def read_hat(folder):
    # (text, label) -> one (answer, marks of the words) per annotator, in the order of the files
    reviews = collections.OrderedDict()
    skipped = 0
    for path in sorted(glob.glob(os.path.join(folder, "ham_part*.csv"))):
        with open(path, encoding = "utf-8", errors = "replace", newline = "") as f:
            for row in csv.DictReader(f):
                marks = [int('class="active"' in span) for span in SPAN.findall(row["Answer.html_output"] or "")]
                num_words = len(row["Input.text"].split())
                # the map ends with an empty span
                if len(marks) not in (num_words, num_words + 1):
                    skipped += 1
                    continue
                key = (row["Input.text"], int(row["Input.label"]))
                reviews.setdefault(key, []).append((row["Answer.Q1Answer"], marks[:num_words]))
    return reviews, skipped


def tokenize(text, marks = None):
    # lowercased tokens and their marks
    words = [PIECE.findall(word.lower()) for word in text.split()]
    if marks is None:
        return [piece for pieces in words for piece in pieces], None
    tokens, token_marks = [], []
    for i, pieces in enumerate(words):
        letters = [j for j, piece in enumerate(pieces) if piece[0].isalnum() or piece[0] == "_"]
        for j, piece in enumerate(pieces):
            marked = bool(marks[i])
            if marked and letters and j < letters[0]:
                marked = i > 0 and bool(marks[i - 1])
            elif marked and letters and j > letters[-1]:
                marked = i + 1 < len(words) and bool(marks[i + 1])
            tokens.append(piece)
            token_marks.append(int(marked))
    return tokens, token_marks


def to_ranges(marks):
    ranges, start = [], None
    for i, marked in enumerate(list(marks) + [0]):
        if marked and start is None:
            start = i
        elif not marked and start is not None:
            ranges.append([start, i])
            start = None
    return ranges


def build_test(reviews):
    test, dropped = [], collections.Counter()
    for (text, label), maps in reviews.items():
        if len(maps) < 3:
            dropped["fewer than three annotators"] += 1
            continue
        chosen = [marks for answer, marks in maps[:3] if answer == ANSWERS[label]]
        if len(chosen) < 2:
            dropped["annotators chose another label"] += 1
            continue
        tokens, marks = tokenize(text, [sum(column) >= 2 for column in zip(*chosen)])
        if not any(marks):
            dropped["no word marked twice"] += 1
            continue
        test.append([tokens, label, to_ranges(marks)])
    return test, dropped


def read_yelp(path):
    # (row number, label, text) of the training file; class 1 is negative, 2 positive
    csv.field_size_limit(10 ** 9)
    with tarfile.open(path) as archive:
        with io.TextIOWrapper(archive.extractfile("yelp_review_polarity_csv/train.csv"), encoding = "utf-8", newline = "") as f:
            for i, (label, text) in enumerate(csv.reader(f)):
                yield i, int(label) - 1, clean(text)


def main():
    parser = ArgumentParser()
    parser.add_argument("--yelp_path", required = True)
    parser.add_argument("--hat_path", required = True)
    parser.add_argument("--data_path", required = True)
    parser.add_argument("--num_train", type = int, default = 40000)
    parser.add_argument("--num_valid", type = int, default = 4000)
    parser.add_argument("--min_words", type = int, default = 50)
    parser.add_argument("--max_words", type = int, default = 200)
    args = parser.parse_args()
    csv.field_size_limit(10 ** 9)

    reviews, skipped = read_hat(args.hat_path)
    test, dropped = build_test(reviews)
    random.Random(0).shuffle(test)
    stats = {"annotated_reviews": len(reviews), "maps_skipped": skipped, "test_dropped": dict(dropped)}

    # copies: the same letters, or the same first 80 letters
    annotated = {normalize(text) for text, _ in reviews}
    beginnings = {text[:80] for text in annotated}
    # first pass: which reviews may be used
    usable, seen, removed = {0: [], 1: []}, set(), collections.Counter()
    for i, label, text in read_yelp(args.yelp_path):
        if not args.min_words <= len(text.split()) <= args.max_words:
            removed["other length"] += 1
            continue
        letters = normalize(text)
        if letters in annotated or letters[:80] in beginnings:
            removed["copy of an annotated review"] += 1
            continue
        if hash(letters) in seen:
            removed["duplicate"] += 1
            continue
        seen.add(hash(letters))
        usable[label].append(i)
    stats["training_file_removed"] = dict(removed)
    stats["usable"] = {label: len(rows) for label, rows in usable.items()}

    # the same number of both classes, first training, then validation
    draw, target = random.Random(0), {}
    for label, rows in usable.items():
        half_train, half_valid = args.num_train // 2, args.num_valid // 2
        drawn = draw.sample(rows, half_train + half_valid)
        target.update({i: "train" for i in drawn[:half_train]})
        target.update({i: "valid" for i in drawn[half_train:]})
    # second pass: read them
    rows = {"train": [], "valid": [], "test": test}
    for i, label, text in read_yelp(args.yelp_path):
        if i in target:
            rows[target[i]].append([tokenize(text)[0], label])
    draw.shuffle(rows["train"])
    draw.shuffle(rows["valid"])

    os.makedirs(args.data_path, exist_ok = True)
    for split, data in rows.items():
        with open(os.path.join(args.data_path, f"{split}.jsonl"), "w") as f:
            for row in data:
                f.write(json.dumps(row) + "\n")
        stats[split] = {"reviews": len(data), "positive_share": sum(row[1] for row in data) / len(data),
                        "mean_tokens": statistics.mean(len(row[0]) for row in data), "max_tokens": max(len(row[0]) for row in data)}
    spans = [high - low for _, _, ranges in test for low, high in ranges]
    for label in (0, 1):
        part = [row for row in test if row[1] == label]
        stats["test"][f"evidence_rate_{label}"] = (sum(high - low for row in part for low, high in row[2])
                                                   / sum(len(row[0]) for row in part))
    stats["test"].update({"spans_per_review": len(spans) / len(test), "mean_span_length": statistics.mean(spans)})
    with open(os.path.join(args.data_path, "stats.json"), "w") as f:
        json.dump(stats, f, indent = 2)
    print(json.dumps(stats, indent = 2))


if __name__ == "__main__":
    main()
