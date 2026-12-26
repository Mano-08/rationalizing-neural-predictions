"""A language model as generator: it reads a document and says where the evidence for the label is, without any training.

The document is cut into numbered parts: phrases of a review (--task reviews) or sentences (--task multirc, fever).
The model gives a verdict on the document and points to the parts in one of two ways. In a pilot with a small model,
each worked better on its kind of document, and is the default there:
  --answer rate (reviews)          it rates every part on its own, from 0 to 9, in a second question that follows
                                   document and verdict. The probabilities of the ten ratings are saved
  --answer name (multirc, fever)   it names the numbers of the parts that one has to read
Several answers take the place of the random seeds of a trained generator, so agreement.py can tell how much of a
selection is noise and what a vote is worth. They are drawn from the probabilities of the ratings, or sampled.
    python llm_select.py --task reviews --data_path ../usr_movie_review --truncation_side left --save_path ../results/llm_tail
    python agreement.py ../results --include llm --window 5
writes the folders llm_tail_seed1, ..., llm_tail_seed5 and llm_tail_best, each with attention.npz, as saved by
run_words.py and run_ce.py with --save_attention. "best" is the answer without chance: the expected ratings, which
the average of infinitely many drawn answers would give, or the greedy answer. It also holds the verdicts, the
answers and the ratings (answers.json, ratings.npz). The model sees the part of a document that the other generators
see (what fits into --max_length wordpieces), and neither label nor annotation."""
import argparse
import copy
import json
import os
import re
import time

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import agreement
from datasets_ce import CEDataset
from movies import MovieDataset

# the two verdicts of every task: label 1, label 0
VERDICTS = {"reviews": ("positive", "negative"), "multirc": ("yes", "no"), "fever": ("yes", "no")}
# claims are true or false, or supported or refuted by the text: as asked in the pilot
VERDICTS_NAMING = {**VERDICTS, "fever": ("supports", "refutes")}
# a part of a review ends with a sentence, or at another punctuation mark after its fourth word;
# parts of more than 13 tokens are divided evenly
SENTENCE_ENDS, OTHER_ENDS, MIN_WORDS, MAX_TOKENS = {".", "!", "?"}, {",", ";", ":", "--", "-", "(", ")", "...", "\""}, 4, 13


def parse_args():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices = list(VERDICTS), required = True)
    parser.add_argument('--data_path', type = str, required = True)
    parser.add_argument('--save_path', type = str, required = True)
    parser.add_argument('--model', type = str, default = "Qwen/Qwen3-8B")
    parser.add_argument('--revision', type = str, default = None)
    parser.add_argument('--dtype', choices = ["float16", "bfloat16", "float32"], default = "float16")
    # Default: rate for reviews, name for sentences
    parser.add_argument('--answer', choices = ["rate", "name"], default = None)
    # Number of drawn or sampled answers (temperature 1)
    parser.add_argument('--samples', type = int, default = 5)
    # Answers at the same time: ratings of the parts of a document, or sampled answers on several documents
    parser.add_argument('--batch_size', type = int, default = 32)
    parser.add_argument('--seed', type = int, default = 1)
    parser.add_argument('--sparsity', type = float, default = 0.2)
    # Wordpieces of this tokenizer decide which part of a document is visible, and are the units of the evaluation
    parser.add_argument('--tokenizer', type = str, default = "bert-base-uncased")
    parser.add_argument('--max_length', type = int, default = 512)
    parser.add_argument('--truncation_side', choices = ["left", "right"], default = "right")
    parser.add_argument('--test_subset', type = int, default = None)
    # Default: all GPUs (needs accelerate if there are several), or the CPU
    parser.add_argument('--device', type = str, default = None)
    return parser.parse_args()


def is_word(token):
    return any(character.isalnum() for character in token)


def split_review(words):
    # lists of word positions, one per part
    parts, part = [], []
    for position, word in enumerate(words):
        part.append(position)
        if word in SENTENCE_ENDS or (word in OTHER_ENDS and sum(is_word(words[i]) for i in part) >= MIN_WORDS):
            parts.append(part)
            part = []
    if part:
        parts.append(part)
    parts = [piece.tolist() for part in parts for piece in np.array_split(part, -(-len(part)//MAX_TOKENS))]
    # punctuation alone belongs to the part before it
    joined = parts[:1]
    for part in parts[1:]:
        if any(is_word(words[i]) for i in part):
            joined.append(part)
        else:
            joined[-1] = joined[-1] + part
    return joined


def read_review(example, tokenizer, max_length):
    words, label, ranges = example
    word_ids = [word for word in tokenizer(words, is_split_into_words = True, truncation = True, max_length = max_length).word_ids() if word is not None]
    annotated = {word for start, end in ranges or [] for word in range(start, end)}
    first, visible = word_ids[0], words[word_ids[0]:word_ids[-1] + 1]
    parts = split_review(visible)
    part_of = {position: number for number, part in enumerate(parts) for position in part}
    return {"label": label, "parts": [" ".join(visible[position] for position in part) for part in parts], "word_ids": word_ids,
            "gold": [word in annotated for word in word_ids], "units": [part_of[word - first] for word in word_ids], "cut_off": 0}


def read_sentences(example, tokenizer, max_length):
    sentences, label, annotated, query = example
    tokens = tokenizer(query + [tokenizer.sep_token] + [word for sentence in sentences for word in sentence],
                       is_split_into_words = True, truncation = True, max_length = max_length)
    # words of the document that are visible; the last sentence may be cut
    num_visible = max(word for word in tokens.word_ids() if word is not None) - len(query)
    visible = []
    for sentence in sentences:
        if num_visible <= 0:
            break
        visible.append(" ".join(sentence[:num_visible]))
        num_visible -= len(sentence)
    return {"label": label, "parts": visible, "query": " ".join(query), "gold": [number in annotated for number in range(len(sentences))],
            "units": list(range(len(visible))), "cut_off": len(sentences) - len(visible)}


def get_questions(document, task):
    # the question on the document, and one question per part
    if task == "reviews":
        kind, unit, question = "movie review", "part", "Does the reviewer like the movie?"
        rate = "How strongly does this part support your verdict? Answer with a number from 0 (not at all) to 9 (very strongly)."
    else:
        kind, unit = "text", "sentence"
        rate = "How much does one need this sentence to check your verdict? Answer with a number from 0 (not at all) to 9 (one has to read it)."
        if task == "multirc":
            question, answer = document["query"].split("||", 1)
            question = f"Question: {question.strip()}\nSuggested answer: {answer.strip()}\n\nIs the suggested answer correct?"
        else:
            question = f"Claim: {document['query']}\n\nIs the claim true according to the text?"
    text = "\n".join(f"[{number}] {part}" for number, part in enumerate(document["parts"], 1))
    yes, no = VERDICTS[task]
    return (f"The following {kind} is cut into {len(document['parts'])} numbered {unit}s.\n\n{text}\n\n{question} Answer with one word, {yes} or {no}.",
            [f"{unit.capitalize()} {number}: \"{part}\"\n\n{rate}" for number, part in enumerate(document["parts"], 1)])


def get_chat(tokenizer, *messages):
    # the conversation up to the next answer of the model; questions and answers take turns
    messages = [{"role": "assistant" if number % 2 else "user", "content": message} for number, message in enumerate(messages)]
    return tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True, enable_thinking = False)


@torch.no_grad()
def rate(model, tokenizer, question, questions, verdicts, batch_size):
    """The verdict on a document (0 for the first word, 1 for the second), and the probabilities of the ratings 0 to 9 of
    every part, [parts, 10]. They sum to less than one if the model would rather write something else.

    Every part is rated on its own: the model sees document and verdict, but not its ratings of the other parts. The
    document is read only once."""
    encode = lambda text: tokenizer(text, add_special_tokens = False)["input_ids"]
    digits = [encode(str(digit)) for digit in range(10)]
    # an answer may start with a capital letter
    starts = [sorted({encode(verdict)[0], encode(verdict.capitalize())[0]}) for verdict in verdicts]
    if any(len(tokens) != 1 for tokens in digits) or set(starts[0]) & set(starts[1]):
        raise ValueError("The tokenizer splits a rating into several tokens, or both verdicts start with the same token")
    digits = [tokens[0] for tokens in digits]

    def read(**inputs):
        output = model(**{name: values if name == "past_key_values" else torch.tensor(values, device = model.device) for name, values in inputs.items()},
                       use_cache = True, logits_to_keep = 1)
        logits = output.logits[:, -1].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("The model returned values that are not finite, try --dtype bfloat16")
        return torch.softmax(logits, -1), output.past_key_values

    document = encode(get_chat(tokenizer, question))
    probabilities, cache = read(input_ids = [document])
    verdict = int(probabilities[0, starts[1]].sum() > probabilities[0, starts[0]].sum())
    # what follows the document: the verdict, the end of this answer, the question on a part, the start of the next answer
    follow = []
    for part_question in questions:
        before, after = get_chat(tokenizer, question, verdicts[verdict], part_question).split(part_question)
        end_of_answer = before[before.rindex(verdicts[verdict]) + len(verdicts[verdict]):]
        follow.append(encode(verdicts[verdict]) + encode(end_of_answer + part_question + after))
    ratings = []
    for first in range(0, len(follow), batch_size):
        batch = follow[first:first + batch_size]
        longest = max(len(tokens) for tokens in batch)
        batch_cache = copy.deepcopy(cache)
        batch_cache.batch_repeat_interleave(len(batch))
        # padding between the document and a question is masked and does not count as a position
        padding = [longest - len(tokens) for tokens in batch]
        probabilities, _ = read(input_ids = [[0]*pad + tokens for pad, tokens in zip(padding, batch)],
                                attention_mask = [[1]*len(document) + [0]*pad + [1]*len(tokens) for pad, tokens in zip(padding, batch)],
                                position_ids = [[len(document)]*pad + list(range(len(document), len(document) + len(tokens))) for pad, tokens in zip(padding, batch)],
                                past_key_values = batch_cache)
        ratings.append(probabilities[:, digits].numpy())
    return verdict, np.concatenate(ratings)


def draw(probabilities, rng):
    # one rating per part; parts with the same rating come in random order
    cumulated = np.cumsum(probabilities/probabilities.sum(1, keepdims = True), 1)
    return np.minimum((cumulated < rng.random((len(probabilities), 1))).sum(1), 9) + 0.001*rng.random(len(probabilities))


def get_expected(probabilities):
    return probabilities @ np.arange(10)/probabilities.sum(1)


def get_naming_prompt(document, task, sparsity):
    # asks for as many sentences as are selected
    size = max(1, round(sparsity*len(document["parts"])))
    which = "the number of the one sentence" if size == 1 else f"the numbers of the {size} sentences"
    text = "\n".join(f"[{number}] {part}" for number, part in enumerate(document["parts"], 1))
    if task == "multirc":
        question, answer = document["query"].split("||", 1)
        question = f"Question: {question.strip()}\nSuggested answer: {answer.strip()}\n\nIs the suggested answer correct?"
    else:
        question = f"Claim: {document['query']}\n\nDoes the text support or refute the claim?"
    return (f"The following text is cut into {len(document['parts'])} numbered sentences.\n\n{text}\n\n{question} Answer in exactly two lines:\n"
            f"Verdict: {' or '.join(VERDICTS_NAMING[task])}\nSentences: {which} that one has to read to decide this, the most important first, separated by commas"), size


def read_answer(answer, num_parts, size, task):
    # the verdict (1 or 0, None if there is none), and the parts that the answer names, in its order
    first, _, rest = answer.strip().partition("\n")
    # compares the first six letters: models also write "supported"
    words = [word[:6] for word in re.findall(r"[a-z]+", first.lower())]
    yes, no = (verdict[:6] in words for verdict in VERDICTS_NAMING[task])
    # some answers leave out the word "Sentences" in the second line
    numbers = re.search(r"sentences?\W*:(.*)", answer, re.IGNORECASE | re.DOTALL)
    named = []
    for number in re.findall(r"\d+", numbers[1] if numbers else rest):
        if 1 <= int(number) <= num_parts and int(number) - 1 not in named:
            named.append(int(number) - 1)
    return None if yes == no else int(yes), named[:size]


def get_votes(named, num_parts):
    # one vote for every part that the answer names. Its order breaks ties: the first are a little higher
    votes = np.zeros(num_parts)
    for rank, part in enumerate(named):
        votes[part] = 1 + 0.01*(1 - rank/len(named))
    return votes


def end_tokens(model, tokenizer):
    ends = model.generation_config.eos_token_id
    return {tokenizer.eos_token_id, *(ends if isinstance(ends, list) else [ends])} - {None}


@torch.no_grad()
def generate(model, tokenizer, prompts, samples, max_new_tokens = 64):
    # sampled answers and the greedy one for every prompt, which is read only once
    batch = tokenizer(prompts, return_tensors = "pt", padding = True, add_special_tokens = False).to(model.device)
    mask = batch["attention_mask"]
    output = model(input_ids = batch["input_ids"], attention_mask = mask, position_ids = (mask.cumsum(1) - 1).clamp(min = 0), use_cache = True, logits_to_keep = 1)
    cache, answers = output.past_key_values, samples + 1
    cache.batch_repeat_interleave(answers)
    logits, mask = output.logits[:, -1].float().repeat_interleave(answers, 0), mask.repeat_interleave(answers, 0)
    greedy = torch.arange(len(logits), device = logits.device) % answers == samples
    ends = torch.tensor(sorted(end_tokens(model, tokenizer)), device = logits.device)
    finished, tokens = torch.zeros(len(logits), dtype = torch.bool, device = logits.device), []
    for _ in range(max_new_tokens):
        if not torch.isfinite(logits).all():
            raise RuntimeError("The model returned values that are not finite, try --dtype bfloat16")
        sampled = torch.multinomial(torch.softmax(logits, -1), 1)[:, 0]
        token = torch.where(finished, ends[0], torch.where(greedy, logits.argmax(-1), sampled))
        tokens.append(token.cpu())
        finished |= torch.isin(token, ends)
        if finished.all():
            break
        mask = torch.cat([mask, mask.new_ones(len(mask), 1)], 1)
        logits = model(input_ids = token[:, None], attention_mask = mask, position_ids = mask.sum(1, keepdim = True) - 1, past_key_values = cache, use_cache = True).logits[:, -1].float()
    text = tokenizer.batch_decode(torch.stack(tokens, 1), skip_special_tokens = True)
    return [text[start:start + answers] for start in range(0, len(text), answers)]


def get_scores(values, document):
    # the score of a wordpiece or sentence is that of its part. Sentences that the model did not see
    # cannot be selected, but count as misses if they are annotated
    return np.concatenate([np.asarray(values, dtype = np.float32)[document["units"]], np.full(document["cut_off"], -np.inf, dtype = np.float32)])


def load_documents(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, truncation_side = args.truncation_side)
    if args.task == "reviews":
        return [read_review(example, tokenizer, args.max_length) for example in MovieDataset(args.data_path, "test", args.test_subset)]
    return [read_sentences(example, tokenizer, args.max_length) for example in CEDataset(args.data_path, "test", args.test_subset)]


def save(path, documents, scores):
    # in the format of the trained generators
    os.makedirs(path, exist_ok = True)
    arrays = {"lengths": np.array([len(document_scores) for document_scores in scores]), "attention": np.concatenate(scores),
              "gold": np.concatenate([np.array(document["gold"], dtype = bool) for document in documents])}
    if "word_ids" in documents[0]:
        arrays["word_ids"] = np.concatenate([np.array(document["word_ids"], dtype = np.int32) for document in documents])
    np.savez_compressed(os.path.join(path, "attention.npz"), **arrays)


def rate_documents(model, tokenizer, documents, args):
    # the longest documents first: too little memory shows at once
    for number, document in enumerate(tqdm(sorted(documents, key = lambda document: -sum(map(len, document["parts"]))))):
        question, questions = get_questions(document, args.task)
        verdict, document["probabilities"] = rate(model, tokenizer, question, questions, VERDICTS[args.task], args.batch_size)
        # the first verdict stands for label 1
        document["verdicts"] = [1 - verdict]*(args.samples + 1)
        if number == 0:
            print(f"\n{question[-300:]}\n--> {VERDICTS[args.task][verdict]}\n{questions[0]}\n--> most likely ratings of all parts: "
                  + "".join(map(str, document["probabilities"].argmax(1))), flush = True)
    rng = np.random.default_rng(args.seed)
    for document in documents:
        document["scores"] = [draw(document["probabilities"], rng) for _ in range(args.samples)] + [get_expected(document["probabilities"])]


def name_parts(model, tokenizer, documents, args):
    for document in documents:
        prompt, document["size"] = get_naming_prompt(document, args.task, args.sparsity)
        document["prompt"] = get_chat(tokenizer, prompt)
    # texts of similar length together, the longest first
    order, step = sorted(documents, key = lambda document: -len(document["prompt"])), max(1, args.batch_size//(args.samples + 1))
    for first in tqdm(range(0, len(order), step)):
        batch = order[first:first + step]
        for document, document["answers"] in zip(batch, generate(model, tokenizer, [document["prompt"] for document in batch], args.samples)):
            read = [read_answer(answer, len(document["parts"]), document["size"], args.task) for answer in document["answers"]]
            document["verdicts"], document["scores"] = [verdict for verdict, _ in read], [get_votes(named, len(document["parts"])) for _, named in read]
        if first == 0:
            print(f"\n{batch[0]['prompt'][-400:]}\n--> {batch[0]['answers'][0]}", flush = True)


def main():
    args = parse_args()
    args.answer = args.answer or ("rate" if args.task == "reviews" else "name")
    if args.answer == "name" and args.task == "reviews":
        raise ValueError("--answer name is for sentences: a small model names the phrases of a review in the order of the text")
    documents = load_documents(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision = args.revision, padding_side = "left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # spread over the GPUs if there are several (torch_dtype is called dtype in recent versions, which accept both)
    spread = args.device is None and torch.cuda.device_count() > 1
    model = AutoModelForCausalLM.from_pretrained(args.model, revision = args.revision, torch_dtype = getattr(torch, args.dtype), **({"device_map": "auto"} if spread else {})).eval()
    if not spread:
        model = model.to(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    start = time.time()
    (rate_documents if args.answer == "rate" else name_parts)(model, tokenizer, documents, args)
    minutes = (time.time() - start)/60

    names, runs = [f"{args.save_path}_seed{number + 1}" for number in range(args.samples)] + [f"{args.save_path}_best"], []
    for number, name in enumerate(names):
        save(name, documents, [get_scores(document["scores"][number], document) for document in documents])
        runs.append(agreement.load_run(os.path.join(name, "attention.npz")))
    labels, verdicts = [int(document["label"]) for document in documents], [document["verdicts"] for document in documents]
    accuracy = [float(np.mean([verdict[number] == label for verdict, label in zip(verdicts, labels)])) for number in range(len(names))]
    answers = {"args": vars(args), "minutes": minutes, "labels": labels, "verdicts": verdicts, "accuracy": accuracy[-1], "accuracy_samples": accuracy[:-1]}
    print(f"{len(documents)} documents in {minutes:.0f} min ({60*minutes/len(documents):.1f} s each). Correct verdicts: {100*accuracy[-1]:.1f}%")
    if args.answer == "rate":
        # per document: number of parts and of visible wordpieces or sentences. Per part: probabilities. Per wordpiece or sentence: its part
        np.savez_compressed(os.path.join(names[-1], "ratings.npz"), parts = np.array([len(document["parts"]) for document in documents]),
                            visible = np.array([len(document["units"]) for document in documents]), units = np.concatenate([document["units"] for document in documents]),
                            probabilities = np.concatenate([document["probabilities"] for document in documents]).astype(np.float32))
        print(f"The ten ratings get {100*np.mean(np.concatenate([document['probabilities'].sum(1) for document in documents])):.1f}% of the probability")
    else:
        answers["answers"] = [document["answers"] for document in documents]
        print(f"Answers that name no sentence: {100*np.mean([[not scores.any() for scores in document['scores']] for document in documents]):.1f}%")
    with open(os.path.join(names[-1], "answers.json"), "w") as f:
        json.dump(answers, f)
    for window in (1, 5) if args.task == "reviews" else (1,):
        report, best = agreement.compare(runs[:-1], args.sparsity, window, 10), agreement.compare(runs[-1:], args.sparsity, window, 10)
        print(f"window {window}: F1 of one of {args.samples} answers {report['mean_single']:.1f}, of their average {report.get('averaged', np.nan):.1f}, "
              f"of {'the expected ratings' if args.answer == 'rate' else 'the greedy answer'} {best['mean_single']:.1f}, random {report['random']:.1f}")
    print(f"Results saved to ==> {args.save_path}_seed1 to _seed{args.samples}, _best")


if __name__ == "__main__":
    main()
