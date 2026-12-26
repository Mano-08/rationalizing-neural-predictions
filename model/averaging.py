"""Generators that are trained alone, and the average of several of them.

The label does not determine which tokens a fine-tuned contextual encoder uses for it: generators
that differ in their random seed only are equally accurate and select different tokens. Averaging
their attention keeps what the seeds agree on. Two steps, which no loss or gradient connects:
  1. --generator_only: a generator is trained alone, as the attention-based predictor
  2. --generators RUN RUN ...: the rationale-based predictor is trained on the tokens with the
     highest attention, averaged over the generators of these runs
An average needs all of its generators at test time. One generator can take their place:
  --generator_only --imitate RUN RUN ...: a new generator (the student) learns the mean attention
     of the generators of these runs (the teachers), and sees no labels. Step 2 then uses it alone
Teachers that look for the evidence of one class only (sides.py) should count where they look:
  --teacher_random_positive P P ...: every teacher counts by its evidence for the label of the text,
     and the student sees the labels through these weights only"""
import json
import os
import time

import torch
import torch.nn as nn
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from models import BlackBoxPredictor, StrengthPredictor
from sides import evidence_weights


class AveragedGenerator(nn.Module):
    # mean class probabilities and mean attention of its members, which are never trained. Every
    # text is therefore encoded only once, also if the predictor is trained for several epochs.
    # random_positive: the share of random selections that every member's predictor assigns to class 1.
    # With it, the attention is weighted by the members' evidence for the label of the text
    def __init__(self, members, random_positive = None):
        super().__init__()
        if random_positive is not None and len(random_positive) != len(members):
            raise ValueError(f"{len(random_positive)} shares for {len(members)} generators")
        self.members = nn.ModuleList(members)
        self.random_positive = random_positive
        self.cache = {}
        self.requires_grad_(False)
        self.eval()

    def train(self, mode = True):
        # no dropout, also while the rationale-based predictor is trained
        return super().train(False)

    @torch.no_grad()
    def forward(self, input_ids, token_type_ids, attention_mask, selectable = None, labels = None):
        if (labels is None) != (self.random_positive is None):
            raise ValueError("Weighted attention needs the labels of the texts, and only weighted attention does")
        # Without selectable, padding receives attention too (the released behaviour), so the
        # result belongs to the padded text; with it, to the text alone
        real = attention_mask.bool().cpu() if selectable is not None else torch.ones(input_ids.shape, dtype = torch.bool)
        labels = [None]*len(input_ids) if labels is None else [int(label) for label in labels]
        keys = [(ids[mask].numpy().tobytes(), label) for ids, mask, label in zip(input_ids.cpu(), real, labels)]
        if any(key not in self.cache for key in keys):
            outputs = [member(input_ids, token_type_ids, attention_mask, selectable = selectable) for member in self.members]
            predictions, attention = (torch.stack([output[i] for output in outputs]).mean(0).cpu() for i in range(2))
            if self.random_positive is not None:
                weights = torch.tensor(evidence_weights(self.random_positive, labels), dtype = torch.float32)
                attention = torch.einsum("tm,mtns->tns", weights/weights.sum(1, keepdim = True), torch.stack([output[1] for output in outputs]).cpu())
            for i, key in enumerate(keys):
                # there is no attention on [CLS]
                self.cache[key] = predictions[i].clone(), attention[i, real[i, 1:]].clone()
        predictions = torch.stack([self.cache[key][0] for key in keys])
        attention = torch.zeros(input_ids.shape[0], input_ids.shape[1] - 1, 1)
        for i, key in enumerate(keys):
            attention[i, real[i, 1:]] = self.cache[key][1]
        return predictions.to(input_ids.device), attention.to(input_ids.device)


def imitation_loss(attention, target, eps = 1e-12):
    # Kullback-Leibler divergence of a generator's attention from the mean attention of its teachers
    attention, target = attention.squeeze(-1).clamp_min(eps), target.squeeze(-1)
    return (target*(target.clamp_min(eps).log() - attention.log())).sum(-1).mean()


def generator_settings(run_path):
    # encoder, revision and number of layers of a finished run's generator
    with open(os.path.join(run_path, "config.json")) as f:
        config = json.load(f)
    return config.get("generator_model") or config["model"], config.get("generator_revision"), config.get("generator_layers")


def generator_class(run_path):
    # attention with weights of its own, or by the strength of the evidence (--strength_attention)
    with open(os.path.join(run_path, "config.json")) as f:
        return StrengthPredictor if json.load(f).get("strength_attention") else BlackBoxPredictor


def load_generators(run_paths, tokenizer, device, random_positive = None):
    members = []
    for run_path in run_paths:
        model, revision, num_layers = generator_settings(run_path)
        check_vocabulary(model, revision, tokenizer)
        member = generator_class(run_path)(num_labels = 2, model = model, freeze_encoder = True, num_layers = num_layers, revision = revision)
        member.load_state_dict(torch.load(os.path.join(run_path, "checkpoints", "bb_model.pt"), map_location = "cpu"))
        members.append(member.to(device))
    return AveragedGenerator(members, random_positive)


def check_vocabulary(model, revision, tokenizer):
    # the generator and the rationale-based predictor read the same wordpieces
    if AutoTokenizer.from_pretrained(model, **({"revision": revision} if revision else {})).get_vocab() != tokenizer.get_vocab():
        raise ValueError(f"{model} does not have the vocabulary of the rationale-based predictor")


def train_alone(model, role, get_loss, lr, train_loader, valid_loader, num_epochs, patience, save, save_metrics, time_limit_hours = None, parameters = None):
    # Trains one model on get_loss(batch) and saves it after every epoch that improves the validation
    # loss, as in the joint training. role ("bb" or "rp") names it in the metrics. parameters: groups
    # with learning rates of their own (default: all trainable parameters)
    optimizer = torch.optim.Adam(parameters or [param for param in model.parameters() if param.requires_grad], lr)
    best_loss, patience_left, step, metrics, start_time = float("inf"), patience, 0, [], time.time()
    for epoch in range(num_epochs):
        model.train()
        train_loss, num_batches = 0.0, 0
        for batch in tqdm(train_loader):
            if time_limit_hours is not None and time.time() - start_time > time_limit_hours*3600:
                print(f"Time limit of {time_limit_hours} h reached, stopping training")
                metrics.append({"stopped_by_time_limit": True, "step": step})
                if best_loss == float("inf"):
                    save(model)
                save_metrics(metrics)
                return metrics
            loss = get_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            num_batches += 1
            step += 1
        model.eval()
        with torch.no_grad():
            valid_loss = sum(get_loss(batch).item() for batch in valid_loader)/len(valid_loader)
        improved = valid_loss < best_loss
        patience_left = patience if improved else patience_left - 1
        metrics.append({role: {"train_loss": train_loss/num_batches, "valid_loss": valid_loss}, "patience_left": patience_left, "step": step,
                        "hours": (time.time() - start_time)/3600})
        print(f"Epoch [{epoch + 1}/{num_epochs}] Train Loss: {train_loss/num_batches:.4f}, Valid Loss: {valid_loss:.4f}, Patience: {patience_left}")
        if improved:
            best_loss = valid_loss
            save(model)
        save_metrics(metrics)
        if patience_left == 0:
            print("Patience is 0, early stopping")
            break
    return metrics
