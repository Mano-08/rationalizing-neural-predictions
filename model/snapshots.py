"""How a model develops during training.

With --snapshots N, run_words.py stores every N updates (five times as often during the first 2N, where a model
changes fastest), and once before the first one, what the model does on the first test texts: the attention of the
generator, its predictions, and the predictions of the rationale-based predictor on the selected tokens and on
random tokens (the same ones every time). Predictions are kept as answers and as probabilities of class 1 ("_p"),
which show how strongly the label and the other predictor pull at the generator. "verdicts" holds, for every text,
the mean and the spread of the verdicts that the generator's classifier would give to single tokens: the attention
learns from their differences only. Nothing of this goes back into the training: no gradients, no dropout, no
choice of a model, and the random number generator is put back.

The annotated rationales are only read afterwards:

    python snapshots.py RUN [RUN ...] --data_path DATA

prints, for every snapshot, how far the F1 of the selection is above that of random selections of the same size,
on the texts of class 0 and of class 1, and which class the predictor names on random tokens."""

import argparse
import json
import os

import numpy as np
import torch

from agreement import count, f1, select
from models import get_selectable
from sides import above_random, looks_for


class Snapshots:

    def __init__(self, path, every, loader, tokenizer, selector, extractor, selectable_fn, device):
        self.path, self.every, self.device = path, every, device
        self.tokenizer, self.selector, self.extractor, self.selectable_fn = tokenizer, selector, extractor, selectable_fn
        state = torch.get_rng_state()
        # a data loader draws from the global generator whenever it starts
        self.batches = list(loader)
        torch.set_rng_state(state)
        numbers = np.random.default_rng(0)
        self.word_ids, self.random_scores = [], []
        for batch in self.batches:
            shape = batch.reviews_tokenized.input_ids[:, 1:].shape
            self.random_scores.append(torch.tensor(numbers.random((*shape, 1)), dtype = torch.float32))
            self.word_ids += [np.array([-1 if word is None else word for word in batch.reviews_tokenized.word_ids(i)[1:]])
                              for i in range(shape[0])]
        self.labels = [int(label) for batch in self.batches for label in batch.labels]
        self.taken = {name: [] for name in ("updates", "attention", "generator", "predictor", "random",
                                            "generator_p", "predictor_p", "random_p", "verdicts")}

    def due(self, update):
        return update % (self.every if update > 2*self.every else max(1, self.every//5)) == 0

    def after(self, update, bb_model, rp_model):
        if self.due(update):
            self.take(update, bb_model, rp_model)

    @torch.no_grad()
    def take(self, update, bb_model, rp_model):
        state = torch.get_rng_state()
        modes = bb_model.training, rp_model.training
        bb_model.eval()
        rp_model.eval()
        attention, generator, predictor, blind, verdicts, states = [], [], [], [], [], []
        hook = bb_model.encoder.register_forward_hook(lambda module, inputs, outputs: states.append(outputs[0][:, 1:]))
        classifier = bb_model.predictor[1]
        for batch, scores in zip(self.batches, self.random_scores):
            batch.reviews_tokenized = batch.reviews_tokenized.to(self.device)
            input_ids = batch.reviews_tokenized.input_ids
            selectable = self.selectable_fn(batch.reviews_tokenized)
            text = get_selectable(batch.reviews_tokenized, self.tokenizer)
            prediction, token_att = bb_model(**batch.reviews_tokenized, selectable = selectable)
            generator += prediction.tolist()
            chosen = self.selector(token_att = token_att, input_ids = input_ids, selectable = selectable)
            predictor += rp_model(**self.extractor(batch, chosen)[0]).tolist()
            chosen = self.selector(token_att = scores.to(self.device).masked_fill(~text[..., None], 0),
                                   input_ids = input_ids, selectable = text)
            blind += rp_model(**self.extractor(batch, chosen)[0]).tolist()
            words = self.word_ids[len(attention):]
            attention += [row[ids[:len(row)] >= 0] for row, ids in zip(token_att[..., 0].float().cpu().numpy(), words)]
            single = states.pop() @ (classifier.weight[1] - classifier.weight[0]) + classifier.bias[1] - classifier.bias[0]
            single = [row[ids[:len(row)] >= 0] for row, ids in zip(single.float().cpu().numpy(), words)]
            verdicts += [(row.mean(), row.std()) for row in single]
        hook.remove()
        bb_model.train(modes[0])
        rp_model.train(modes[1])
        torch.set_rng_state(state)
        taken = {"updates": update, "attention": np.concatenate(attention), "verdicts": np.array(verdicts, np.float32)}
        for name, probabilities in (("generator", generator), ("predictor", predictor), ("random", blind)):
            probabilities = np.array(probabilities)
            taken[name], taken[f"{name}_p"] = probabilities.argmax(-1), probabilities[:, 1].astype(np.float32)
        for name, value in taken.items():
            self.taken[name].append(value)
        # a run that is stopped keeps the snapshots so far
        with open(self.path + ".part", "wb") as f:
            np.savez_compressed(f, sizes = [len(row) for row in attention], labels = self.labels,
                                word_ids = np.concatenate([words[words >= 0] for words in self.word_ids]),
                                **{name: np.array(values) for name, values in self.taken.items()})
        os.replace(self.path + ".part", self.path)


def develop(path, texts, sparsity = 0.2, window = 1):
    """What the snapshots in a file show. texts: the lines of test.jsonl, [words, label, annotated ranges]"""
    with np.load(path) as saved:
        saved = {name: saved[name] for name in saved.files}
    labels, cuts = saved["labels"], np.cumsum(saved["sizes"])[:-1]
    if [text[1] for text in texts[:len(labels)]] != labels.tolist():
        raise ValueError(f"{path} was not recorded on the first texts of this test set")
    gold = [np.isin(words, [word for start, end in text[2] or [] for word in range(start, end)])
            for words, text in zip(np.split(saved["word_ids"], cuts), texts)]
    rows = []
    for i, update in enumerate(saved["updates"]):
        selections = [select(scores.astype(float), sparsity, window) for scores in np.split(saved["attention"][i], cuts)]
        margins = [above_random([s for s, label in zip(selections, labels) if label == c],
                                [g for g, label in zip(gold, labels) if label == c]) for c in (0, 1)]
        positive = saved["random"][i].mean()
        rows.append({"update": int(update), "f1": float(f1(count(selections, gold))), "margins": [float(m) for m in margins],
                     "accuracy_generator": float(100*(saved["generator"][i] == labels).mean()),
                     "accuracy_predictor": float(100*(saved["predictor"][i] == labels).mean()),
                     "random_positive": float(positive), "looks_for": looks_for(positive)})
    return rows


def main(args):
    with open(os.path.join(args.data_path, "test.jsonl")) as f:
        texts = [json.loads(line) for line in f]
    developments = {}
    for run in args.runs:
        path = run if run.endswith(".npz") else os.path.join(run, "snapshots.npz")
        developments[run] = develop(path, texts, args.sparsity, args.window)
        print(f"{run}\n  update    F1   F1 above random      accuracy              random tokens    looks for\n"
              "                class 0   class 1   generator  predictor   called class 1")
        for row in developments[run]:
            print(f"  {row['update']:6d}  {row['f1']:4.1f}   {row['margins'][0]:7.1f}   {row['margins'][1]:7.1f}   {row['accuracy_generator']:9.1f}  "
                  f"{row['accuracy_predictor']:9.1f}   {100*row['random_positive']:13.1f}%   {row['looks_for']}")
    if args.save_path:
        with open(args.save_path, "w") as f:
            json.dump(developments, f, indent = 2)
    return developments


def parse_args():
    parser = argparse.ArgumentParser(description = "Show how models developed during training")
    parser.add_argument("runs", nargs = "+", help = "run folders with a snapshots.npz, or such files")
    parser.add_argument("--data_path", type = str, required = True)
    parser.add_argument("--sparsity", type = float, default = 0.2)
    parser.add_argument("--window", type = int, default = 1)
    parser.add_argument("--save_path", type = str, default = None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
