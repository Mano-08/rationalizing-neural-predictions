import os
import pickle
from abc import abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class RationaleExtractor:
    tokenizer: PreTrainedTokenizerBase
    device: str
    # True: the noisy extractor pairs selection and words as released
    # (training only; see BaseNoisyRationaleExtractor)
    legacy_alignment: bool = False
    # True: the remainder used for comprehensiveness contains the query a
    # second time, as released
    legacy_selection: bool = False
    # BERT reads at most this many tokens
    max_length: int = 512

    def tokenize(self, query):
        return self.tokenizer(text = query, is_split_into_words = True, return_tensors = 'pt')

    def preprocess_mask(self, batch, hard_mask):
        hard_mask = hard_mask.squeeze()
        if not self.legacy_selection:
            # Only evidence tokens can belong to the rationale or the remainder;
            # the query is added in front of either by extract()
            for i in range(hard_mask.shape[0]):
                hard_mask[i, :batch.evidences_start_no_cls(i)] = False
        # Mask PAD tokens
        hard_mask.masked_fill_(batch.tokenized_examples.input_ids[:, 1:] == self.tokenizer.pad_token_id, False) # [:, 1:] - ignore the CLS token
        # Unmask SEP tokens
        hard_mask.masked_fill_(batch.tokenized_examples.input_ids[:, 1:] == self.tokenizer.sep_token_id, True)
        return hard_mask

    def extract(self, batch, hard_mask):
        input_ids = []
        attention_mask = []
        # Extract rationales and combine with tokenized queries
        for query, ids, mask in zip(batch.examples.queries, batch.tokenized_examples.input_ids, hard_mask):
            # Add tokenized query as base: CLS query tokens SEP
            tokenized_query = self.tokenize(query)
            input_ids.append(tokenized_query.input_ids.to(self.device))
            attention_mask.append(tokenized_query.attention_mask.to(self.device))
            # Append rationale: CLS query tokens SEP rationale tokens SEP
            rationale_ids = ids[1:].masked_select(mask).unsqueeze(0) # [1:] - ignore the CLS token
            input_ids[-1] = torch.cat((input_ids[-1], ids[1:].masked_select(mask).unsqueeze(0)), 1)
            attention_mask[-1] = torch.cat((attention_mask[-1], torch.ones_like(rationale_ids, device = self.device)), 1)
            # keep the first max_length - 1 tokens and the final [SEP]
            if input_ids[-1].shape[1] > self.max_length:
                input_ids[-1] = torch.cat((input_ids[-1][:, :self.max_length - 1], input_ids[-1][:, -1:]), 1)
                attention_mask[-1] = attention_mask[-1][:, :self.max_length]
        return input_ids, attention_mask

    def pad(self, input_ids, attention_mask):
        # Get max seq length to pad to
        max_len = max([ids.shape[1] for ids in input_ids])
        # Pad
        for i in range(len(input_ids)):
            # Pad if necessary: CLS query tokens SEP rationale tokens SEP PAD [to max_len]
            if input_ids[i].shape[1] < max_len:
                pad = torch.full(
                    size = (1, max_len - input_ids[i].shape[1]),
                    fill_value = self.tokenizer.pad_token_id,
                    device = self.device
                )
                input_ids[i] = torch.cat((input_ids[i], pad), 1)
                attention_mask[i] = torch.cat((attention_mask[i], torch.zeros_like(pad)), 1)
        return input_ids, attention_mask

    def to_hf_dict(self, input_ids, attention_mask):
        input_ids = torch.cat(input_ids, 0).to(self.device)
        attention_mask = torch.cat(attention_mask, 0).to(self.device)
        token_type_ids = torch.zeros_like(input_ids).to(self.device)
        return {'input_ids': input_ids, 'token_type_ids': token_type_ids, 'attention_mask': attention_mask}

    def extract_from_mask(self, batch, hard_mask):
        hard_mask = self.preprocess_mask(batch, hard_mask)
        input_ids, attention_mask = self.extract(batch, hard_mask)
        input_ids, attention_mask = self.pad(input_ids, attention_mask)
        return self.to_hf_dict(input_ids, attention_mask)


    def __call__(self, batch, hard_mask):
        tokenized_rationales = self.extract_from_mask(batch, hard_mask)
        tokenized_remainders = self.extract_from_mask(batch, ~hard_mask)
        replacement_ratio = 0
        return tokenized_rationales, tokenized_remainders, replacement_ratio


@dataclass
class BaseNoisyRationaleExtractor(RationaleExtractor):
    # legacy_alignment: the released code paired the selection mask (no CLS
    # position) with word ids that include CLS, and subtracted the number of
    # query WORDPIECES from WORD ids. During training with noise the rationale
    # predictor therefore received words several positions before the
    # selected ones, often from another sentence (negative indices wrap around
    # to the end of the document). Fixed by default; True restores it.
    data_path: Optional[str] = None
    seed: Optional[int] = None

    def __post_init__(self):
        self.load_scored_vocab()
        self.rng = np.random.default_rng(self.seed)

    def load_scored_vocab(self):
        with open(os.path.join(self.data_path, "word_statistics", "scored_vocab.pkl"), "rb") as f:
            self.vocab, self.scores = pickle.load(f)

    @abstractmethod
    def extract_rationale(self, evidence, indices, replacement_mask):
        pass

    def get_examples(self, queries, rationales, sep_token):
        return [query + [sep_token] + rationale for query, rationale in zip(queries, rationales)]

    def batch_tokenize(self, queries, rationales):
        text = self.get_examples(queries, rationales, self.tokenizer.sep_token)
        return self.tokenizer(text = text, is_split_into_words = True, padding = True, truncation = True, max_length = self.max_length, return_tensors = 'pt').to(self.device)

    def extract_from_mask_with_replacement(self, batch, hard_mask):
        # Mask PAD tokens
        hard_mask = hard_mask.squeeze() # (batch_size, seq_len - CLS, 1) -> (batch_size, seq_len - CLS)
        hard_mask.masked_fill_(batch.tokenized_examples.input_ids[:,1:] == self.tokenizer.pad_token_id, False) # (batch_size, seq_len - CLS, 1)
        # Mask SEP tokens - because we are retokenizing rationale batches
        hard_mask.masked_fill_(batch.tokenized_examples.input_ids[:,1:] == self.tokenizer.sep_token_id, False) # (batch_size, seq_len - CLS, 1)
        # Extract rationales and pad
        rationales = []
        replacement_ratio_sum = 0
        for i, (evidence, replacement_probs, mask) in enumerate(zip(batch.examples.evidences, batch.replacement_probs, hard_mask)):
            word_ids = batch.tokenized_examples.word_ids(i)
            if self.legacy_alignment:
                # as released: shifted by one token and by the query's extra wordpieces
                pairs, offset = zip(word_ids, mask), batch.evidences_start_no_cls(i)
            else:
                # mask position j is token j + 1; the evidence starts after the
                # query words and the [SEP] word (see datasets_ce.get_examples)
                pairs, offset = zip(word_ids[1:], mask), len(batch.examples.queries[i]) + 1
            # Masked select
            indices = [x for x, is_masked in pairs if x is not None and is_masked]
            if not self.legacy_alignment:
                indices = [x for x in indices if x >= offset]
            # Unique Consecutive
            indices = [x for i, x in enumerate(indices) if i == 0 or x != indices[i - 1]]
            # Map to evidence indices
            indices = [x - offset for x in indices]
            # If no valid indices (selected tokens do not map to words such as
            # selecting only CLS/SEP/PAD tokens), select the first word
            if len(indices) == 0:
                indices = [0]
            # Sample replacement mask
            replacement_mask = self.rng.binomial(n = 1, p = replacement_probs[indices])
            # Extract rationale
            rationale, replacement_ratio = self.extract_rationale(
                evidence = evidence,
                indices = indices,
                replacement_mask = replacement_mask
            )
            replacement_ratio_sum += replacement_ratio
            rationales.append(rationale)

        average_replacement_ratio = replacement_ratio_sum / len(batch.examples.evidences)

        tokenized_rationales = self.batch_tokenize(batch.examples.queries, rationales)
        return tokenized_rationales, average_replacement_ratio

    def __call__(self, batch, hard_mask):
        tokenized_rationales, replacement_ratio = self.extract_from_mask_with_replacement(batch, hard_mask)
        tokenized_remainder = self.extract_from_mask(batch, ~hard_mask)
        return tokenized_rationales, tokenized_remainder, replacement_ratio


@dataclass
class RandomNoisyRationaleExtractor(BaseNoisyRationaleExtractor):
    def __post_init__(self):
        super().__post_init__()
        self.vocab = np.array(self.vocab)

    def extract_rationale(self, evidence, indices, replacement_mask):
        rationale = np.array(evidence, dtype = self.vocab.dtype)[indices]
        rationale[replacement_mask == 1] = self.rng.choice(self.vocab, size = replacement_mask.sum(), p = self.scores)
        return rationale.tolist(), replacement_mask.sum()/replacement_mask.shape[0]



@dataclass
class RationaleExtractorFactory:
    tokenizer: PreTrainedTokenizerBase
    device: str
    data_path: Optional[str] = None
    seed: Optional[int] = None
    legacy_alignment: bool = False
    legacy_selection: bool = False

    def create_extractor(self, inject_noise):
        if inject_noise:
            return RandomNoisyRationaleExtractor(
                tokenizer = self.tokenizer,
                device = self.device,
                data_path = self.data_path,
                seed = self.seed,
                legacy_alignment = self.legacy_alignment,
                legacy_selection = self.legacy_selection
            )
        return RationaleExtractor(tokenizer = self.tokenizer, device = self.device, legacy_selection = self.legacy_selection)


@dataclass
class TopkSelector:
    sparsity: float
    max_length: int
    pad_token_id: int
    device: str

    # gets empty mask
    def get_mask(self, token_att):
        return torch.zeros_like(token_att, dtype=torch.bool, requires_grad=False, device=self.device)

    def get_atts_from_batch(self, token_att, batch, i):
        return token_att[i, batch.evidences_start_no_cls(i):, :].squeeze().detach()

    def map_to_token_indices(self, evidence_indices, batch, i):
        return evidence_indices + batch.evidences_start_no_cls(i)

    # gets k = how many tokens to select
    def get_k(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_lens = torch.sum(input_ids != self.pad_token_id, dim = 1)
        seq_lens[seq_lens > self.max_length - 1] = self.max_length - 1 # - CLS token
        k = torch.round(seq_lens * self.sparsity).type(torch.long)
        k[k < 1] = 1 # select at least 1 token
        return k

    def __call__(self, batch, token_att) -> torch.Tensor:
        hard_mask = self.get_mask(token_att)
        k = self.get_k(batch.tokenized_examples.input_ids)
        # batch-first
        for i in range(token_att.shape[0]):
            atts = self.get_atts_from_batch(token_att, batch, i)
            _, evidence_indices = atts.topk(k = k[i], dim = -1)
            token_indices = self.map_to_token_indices(evidence_indices, batch, i)
            hard_mask[i, token_indices, :] = True
        return hard_mask


@dataclass
class TopkSentenceSelector(TopkSelector):
    # True: pick the k sentences uniformly at random (random-selection control)
    random: bool = False
    seed: Optional[int] = None
    # True: map tokens to sentences and rank them exactly as released (word ids
    # offset by a token position, cut-off sentences ranked first)
    legacy: bool = False

    def __post_init__(self):
        self.generator = torch.Generator().manual_seed(self.seed if self.seed is not None else 0)

    def get_num_sentences(self, sentence_mask: list):
        # batch-first - select last sentence index (= num_sentences - 1) from each seq in a batch
        return [sent_mask[-1] + 1 for sent_mask in sentence_mask]

    def get_k_sentences(self, sentence_mask: list):
        num_sents = torch.tensor(self.get_num_sentences(sentence_mask))
        k_sentences = torch.round(num_sents * self.sparsity).type(torch.long)
        k_sentences[k_sentences < 1] = 1 # select at least 1 sentence
        return k_sentences

    def map_to_tokens(self, sent_mask: list, word_ids: list):
        return torch.tensor([sent_mask[i] if i != -1 else -1 for i in word_ids], dtype=torch.long) # word_ids[1:] -> - CLS token

    def get_word_ids_from_batch(self, batch, i):
        word_ids = batch.tokenized_examples.word_ids(i)[batch.evidences_start_cls(i):]
        # The released code subtracted the TOKEN position of the evidence from
        # WORD ids, which shifts every token by (query wordpieces - query words
        # + 1) words towards the previous sentence (negative ids wrap around to
        # the last sentence). The evidence starts after the query words and
        # the [SEP] word (see datasets_ce.get_examples).
        offset = batch.evidences_start_cls(i) if self.legacy else len(batch.examples.queries[i]) + 1
        return [id - offset if id is not None else -1 for id in word_ids]

    def map_to_tokens_from_batch(self, batch, i):
        return self.map_to_tokens(batch.sentence_mask[i], self.get_word_ids_from_batch(batch, i))

    def get_mean_sentence_val(self, tensor, sent_mask, i):
        mask = sent_mask == i
        return torch.sum(tensor[mask])/torch.sum(mask)

    def aggregate_to_sent_level(self, tensor, sent_mask, num_sents, i):
        return [self.get_mean_sentence_val(tensor, sent_mask, i) for i in range(num_sents[i])]

    def aggregate_atts_to_sent_level(self, atts, sent_mask, num_sents, i):
        return torch.tensor(self.aggregate_to_sent_level(atts, sent_mask, num_sents, i))

    def aggregate_counts_to_sent_level(self, counts, sent_mask, num_sents, i):
        return self.aggregate_to_sent_level(counts, sent_mask, num_sents, i)

    def map_to_evidence_indices(self, sent_indices, sent_mask, atts):
        # long, so that an empty selection (only sentences cut off by
        # max_length, possible with legacy ranking) is a valid index
        return torch.tensor([i for i in range(len(atts)) if torch.any(sent_indices == sent_mask[i])], dtype = torch.long)

    def get_sentence_scores(self, batch, token_att, num_sents, i):
        atts = self.get_atts_from_batch(token_att, batch, i)
        sent_mask = self.map_to_tokens_from_batch(batch, i)
        sent_atts = self.aggregate_atts_to_sent_level(atts, sent_mask, num_sents, i)
        # Sentences cut off by max_length have no tokens and a NaN mean, which
        # topk ranks first (released behaviour). They cannot be selected now,
        # and k counts the visible sentences only.
        visible = ~torch.isnan(sent_atts)
        if self.random:
            sent_atts = torch.rand(len(sent_atts), generator = self.generator)
        if self.legacy:
            return atts, sent_mask, sent_atts, len(sent_atts)
        sent_atts[~visible] = float("-inf")
        return atts, sent_mask, sent_atts, int(visible.sum())

    def select(self, batch, token_att):
        # returns the token mask and the indices of the selected sentences
        hard_mask = self.get_mask(token_att)
        num_sents = self.get_num_sentences(batch.sentence_mask)
        selected_sentences = []
        # batch-first
        for i in range(token_att.shape[0]):
            atts, sent_mask, sent_atts, num_visible = self.get_sentence_scores(batch, token_att, num_sents, i)
            k = max(1, min(num_visible, int(round(num_visible * self.sparsity))))
            _, sent_indices = sent_atts.topk(k = k, dim = -1)
            selected_sentences.append(sent_indices.tolist())
            evidence_indices = self.map_to_evidence_indices(sent_indices, sent_mask, atts)
            token_indices = self.map_to_token_indices(evidence_indices, batch, i)
            hard_mask[i, token_indices, :] = True
        return hard_mask, selected_sentences

    def __call__(self, batch, token_att) -> torch.Tensor:
        return self.select(batch, token_att)[0]

    def get_selected_sentences(self, batch, token_att):
        return self.select(batch, token_att)[1]

    def get_selected_token_counts_by_sentences(self, batch, token_att):
        tcounts = []
        rcounts = []
        k = self.get_k_sentences(batch.sentence_mask)
        num_sents = self.get_num_sentences(batch.sentence_mask)
        # batch-first
        for i in range(token_att.shape[0]):
            atts = self.get_atts_from_batch(token_att, batch, i)
            sent_mask = self.map_to_tokens_from_batch(batch, i)
            _, evidence_indices = atts.topk(k = k[i], dim = -1)
            evidence_mask = torch.zeros_like(atts)
            evidence_mask[evidence_indices] = 1
            tcounts.append(self.aggregate_counts_to_sent_level(evidence_mask, sent_mask, num_sents, i))
            rcounts.append(self.aggregate_counts_to_sent_level(~evidence_mask, sent_mask, num_sents, i))
        return tcounts, rcounts


@dataclass
class RationaleSelectorFactory:
    sparsity: float
    max_length: int
    pad_token_id: int
    device: str

    def create_selector(self, selection_method, legacy = False):
        if selection_method == "sentences":
            return TopkSentenceSelector(self.sparsity, self.max_length, self.pad_token_id, self.device, legacy = legacy)
        if selection_method == "words":
            return TopkSelector(self.sparsity, self.max_length, self.pad_token_id, self.device)
        raise ValueError("selection_method not one of ['sentences', 'words']")

class PairwiseSentenceGenerator(torch.nn.Module):
    """Generator that scores every sentence together with the query.

    An encoder reads each (query, sentence) pair on its own; a linear layer
    scores the pair's [CLS] state, the scores are normalized into an attention
    over the sentences, and the attention-based predictor classifies from the
    attention-weighted [CLS] states. The loss is that of BlackBoxPredictor.
    With freeze_encoder, only these two linear layers are trained, as in the
    frozen generator (BlackBoxPredictor with freeze_encoder).

    The encoder is BERT (model), or pair_encoder: a public cross-encoder with
    its own tokenizer that was trained to score how relevant a passage is to a
    query. scorer = "relevance" ranks the sentences by that model's own score,
    without any training of the ranking (only the classifier is trained).

    The outputs match BlackBoxPredictor: class probabilities and a token
    attention over the joint input ([CLS] query [SEP] document [SEP], without
    [CLS]) in which every token of a sentence carries that sentence's
    attention. Sentence selection, extraction and the rationale-based
    predictor therefore work unchanged, and the candidate sentences are those
    with a token inside the joint input, as for every other model.
    """

    def __init__(self, num_labels, model, tokenizer, selector, max_pair_length = 128, chunk_size = 256,
                 pair_encoder = None, pair_revision = None, freeze_encoder = True, scorer = "trained"):
        super().__init__()
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        if scorer not in ("trained", "relevance"):
            raise ValueError("scorer not one of ['trained', 'relevance']")
        if scorer == "relevance" and (pair_encoder is None or not freeze_encoder):
            raise ValueError("scorer 'relevance' needs a pair_encoder with frozen weights")
        self.num_labels = num_labels
        self.freeze_encoder = freeze_encoder
        self.scorer = scorer
        # the cross-encoder's own relevance score of a pair; never trained
        self.relevance = None
        if pair_encoder is None:
            self.encoder = AutoModel.from_pretrained(model)
        else:
            tokenizer = AutoTokenizer.from_pretrained(pair_encoder, revision = pair_revision, use_fast = True)
            ranker = AutoModelForSequenceClassification.from_pretrained(pair_encoder, revision = pair_revision)
            if ranker.config.num_labels != 1:
                raise ValueError(f"{pair_encoder} has {ranker.config.num_labels} outputs, expected one relevance score")
            self.encoder, self.relevance = ranker.base_model, ranker.classifier
            for param in self.relevance.parameters():
                param.requires_grad = False
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        hidden_size, dropout = self.encoder.config.hidden_size, self.encoder.config.hidden_dropout_prob
        self.token_predictor = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(hidden_size, 1))
        self.predictor = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(hidden_size, num_labels))
        self.tokenizer = tokenizer
        # maps the tokens of the joint input to sentences (TopkSentenceSelector)
        self.selector = selector
        self.max_pair_length = max_pair_length
        self.chunk_size = chunk_size

    def train(self, mode = True):
        super().train(mode)
        if self.scorer == "relevance":
            # the public model's score is used as it is, without dropout
            self.encoder.eval()
        return self

    def encode_pairs(self, queries, sentences, device):
        # [CLS] state of every pair, and its relevance score if the ranking uses it
        states, relevance = [], []
        # a fine-tuned encoder runs in full precision with gradients, like the fine-tuned joint generator
        trained = not self.freeze_encoder and torch.is_grad_enabled()
        half = self.freeze_encoder and device.type == 'cuda'
        order, chunk_size = list(range(len(queries))), self.chunk_size
        if self.relevance is not None:
            # pairs of similar length together, in small chunks: otherwise one long sentence pads
            # hundreds of pairs, whose gradients may not fit into memory. Plain BERT (frozen_x)
            # keeps the order of its runs
            order, chunk_size = sorted(order, key = lambda i: len(queries[i]) + len(sentences[i])), 64
        for start in range(0, len(order), chunk_size):
            index = order[start:start + chunk_size]
            encoded = self.tokenizer(text = [queries[i] for i in index], text_pair = [sentences[i] for i in index],
                                     is_split_into_words = True, truncation = True, max_length = self.max_pair_length,
                                     padding = True, return_tensors = 'pt').to(device)
            with torch.set_grad_enabled(trained), torch.autocast(device_type = device.type, dtype = torch.float16, enabled = half):
                outputs = self.encoder(**encoded)
                states.append(outputs[0][:, 0, :].float())
                if self.scorer == "relevance":
                    relevance.append(self.relevance(outputs[1]).squeeze(-1).float())
        states, relevance = torch.cat(states), torch.cat(relevance) if relevance else None
        if self.relevance is not None:
            # back to the order of the batch
            back = torch.argsort(torch.tensor(order, device = device))
            states, relevance = states[back], relevance[back] if relevance is not None else None
        return states, relevance

    def forward(self, batch):
        device = self.token_predictor[1].weight.device
        input_ids = batch.tokenized_examples.input_ids
        token_att = torch.zeros(input_ids.shape[0], input_ids.shape[1] - 1, 1, device = device)
        queries, sentences, spans, sentence_ids = [], [], [], []
        for i in range(input_ids.shape[0]):
            # sentence of every token after the query, -1 for special tokens
            ids = self.selector.map_to_tokens_from_batch(batch, i).to(device)
            visible = sorted(set(ids[ids >= 0].tolist()))
            words = {}
            for word, sentence in zip(batch.examples.evidences[i], batch.sentence_mask[i]):
                words.setdefault(sentence, []).append(word)
            spans.append((len(queries), len(queries) + len(visible)))
            for sentence in visible:
                queries.append(list(batch.examples.queries[i]))
                sentences.append(words[sentence])
            sentence_ids.append((ids, visible))
        hidden_size = self.encoder.config.hidden_size
        states, relevance = self.encode_pairs(queries, sentences, device) if queries else (torch.zeros(0, hidden_size, device = device), None)
        scores = self.token_predictor(states).squeeze(-1) if relevance is None else relevance
        att_preds = []
        for i, ((start, end), (ids, visible)) in enumerate(zip(spans, sentence_ids)):
            if end == start:
                # no sentence inside the joint input
                pooled = torch.zeros(hidden_size, device = device)
            else:
                att = torch.softmax(scores[start:end], -1)
                pooled = (att.unsqueeze(-1) * states[start:end]).sum(0)
                by_sentence = torch.zeros(max(visible) + 1, device = device)
                by_sentence[visible] = att.detach()
                values = torch.where(ids >= 0, by_sentence[ids.clamp(min = 0)], torch.zeros_like(by_sentence[:1]))
                offset = batch.evidences_start_no_cls(i)
                token_att[i, offset:offset + len(ids), 0] = values
            att_preds.append(torch.softmax(self.predictor(pooled), -1))
        return torch.stack(att_preds), token_att

    def get_loss(self, att_pred, hard_pred, labels, proximity, query_logprobs = None):
        # the loss of BlackBoxPredictor, cross-entropy on probabilities as released
        from models import js_div, poe_cross_entropy
        return poe_cross_entropy(att_pred, labels, query_logprobs) + proximity * js_div(att_pred, hard_pred)
