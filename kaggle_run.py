# Runs the experiments on Kaggle. Python version of cmd.sh.
#
# Notebook settings: Accelerator = GPU, Internet = On.
# Paste this whole file into ONE code cell, set STAGES below and run the cell.
# It clones the repository if needed and runs the stages in order.
#
# After the cell has run once, more stages can be started from any other cell:
#     run("ni")
#     SEED = 2; run("ni", "exp")
#
# Kaggle's "GPU T4 x2" has two GPUs. Two training stages can run at the same
# time, one per GPU, which takes about as long as one of them alone:
#     run_parallel("ni", "released")
# or, in STAGES, as a list inside the list:
#     STAGES = ["setup", ["ni", "released"], "pack"]
# Their output goes to log files in runs/logs; the notebook shows a status
# line per run every few minutes and the end of each log when they finish.
#
# Stages, in the order they are meant to be run:
#   setup     install dependencies, generate word statistics (CPU, ~1 min)
#   smoke     train and evaluate on a small subset (a few minutes)
#   ni        NI with the alignment fix (1 full run)
#   released  NI exactly as released (1 full run)
#   baseline  both of the above; too long for one Kaggle session
#   control   random-mask control on the fixed NI checkpoint (evaluation only)
#   judge     full-text classifier: accuracy ceiling and faithfulness judge (1 full run)
#   rescore   re-evaluate finished runs with the judge (evaluation only)
#   prep      cache MLM substitutes and saliency probabilities (needs judge)
#   a2r       no noise
#   exp       exponential decay schedule
#   cos       cosine decay schedule
#   closed    closed-loop controller
#   full      closed loop + MLM substitutes + saliency (needs prep)
#   frozen    no noise, generator encoder frozen (the paper's "fixed gen. weights")
#   frozen_ni fixed noise, generator encoder frozen
#   frozen_en frozen generator, noise in the generator's own evidence (level EVIDENCE_P)
#   frozen_closed  the same with the noise level held by a feedback
#             controller on the exposure of the attention (target EXPOSURE)
#   probe     re-score finished runs under other settings, without training:
#             beginning or end of long reviews, single tokens or phrases,
#             random control. Finds runs of this session and of earlier
#             sessions attached under /kaggle/input (Add Input)
#   table     mean (std) over seeds and significance tests
#   pack      collect result files into results.tar.gz
#
# A finished run (results.json exists) is skipped, so a stage can be re-run
# after a session was cut off.
#
# TRUNCATION and WINDOW below change what every training stage does and are
# part of the run name (ni_tail_w5_seed1), so runs with different settings
# do not overwrite each other.
#
# DATASET = "multirc" or "fever" runs the ERASER datasets with sentence-level
# rationales through model/run_ce.py instead (see TO_RUN.md). "setup"
# downloads and preprocesses the dataset. Available stages: setup, smoke, a2r,
# ni, released, frozen, probe (random-selection control), pack. Run names
# start with the dataset (multirc_ni_seed1); TRUNCATION and WINDOW do not
# apply. The noise level is that of Storek et al. (2023) for the dataset;
# epochs, patience and validation as in the USR runs.
#
# Round 3 (TO_RUN.md):
#   MultiRC/FEVER: a2r_dm, ni_dm, released_dm, frozen_dm  the generator attends to
#             document tokens only (--document_attention)
#   query_only  query-only BERT (cross-fitted, seed QUERY_ONLY_SEED), needed by:
#   a2r_dm_poe, frozen_dm_poe, frozen_x_poe  generator trained as a product of
#             experts with the query-only model (--poe_probs)
#   smoke_r3  each round-3 option on small subsets (minutes)
#   restore   (MultiRC/FEVER) continue a session that did not finish: copies the runs of this
#             DATASET and SEED, the query-only model, probes and logs from the attached output of
#             the previous version (Add Input). Paused runs continue from their saved state, runs
#             trained but not evaluated are evaluated, finished runs are skipped. See TO_RUN.md
# DATASET = "hatexplain" runs HateXplain (GenSPP split) through run_words.py
# with the USR stages (a2r, ni, frozen, probe, pack); "setup" downloads and
# prepares it. Selection rate HX_SPARSITY, special tokens never selected,
# at most HX_EPOCHS epochs.
# Round 4 (TO_RUN.md): DATASET = "hotel_location", "hotel_service",
# "hotel_cleanliness" (clean split) or "hotel_location_std" (split of the
# literature) runs one aspect of Hotel Reviews in the same way (HOTEL settings);
# run names start with the dataset (hotel_location_frozen_w5_e30_seed1).
# Round 6: DATASET = "yelp" runs Yelp reviews, tested on the human marks of Yelp-HAT, in
# the same way (YELP settings); run names start with yelp_ (yelp_a2r_seed1).
# Round 5 (TO_RUN.md):
#   MultiRC/FEVER: the generator of frozen_x with a public relevance model as its encoder
#   rel_frozen  the encoder stays frozen, only the two linear layers are trained
#   rel_tuned   the same generator with the encoder fine-tuned: does freezing matter?
#   rel_untrained  sentences ranked by the relevance model's own score, never trained
#   HateXplain:
#   frozen_lr   frozen generator, its two linear layers trained at FROZEN_LR
#   smoke_r5  each round-5 option on small subsets (minutes)
#   probe     also ranks the sentences of rel_frozen runs by the model's own score ("relevance")
# Round 6 (TO_RUN.md): generators trained alone, averaged over seeds (USR, HateXplain, Hotel)
#   alone_mini, alone_bert  train AVERAGE_OVER generators, one per GPU at a time, without a
#             rationale-based predictor: a small encoder (MiniLM) or BERT
#   average_mini, average_bert  the rationale-based predictor on the average of these generators
#   single_mini, single_bert  the same with one of them
#   average_a2r, average_ni, average_ni_released  the same on the average of the generators of
#             finished runs, seeds 1 to AVERAGE_OVER, from attached sessions
#   student_mini  one small generator learns the mean attention of the AVERAGE_OVER small generators of this
#             SEED, without labels, so that one model can take the place of their average
#   student_ni_released, student_ni_released_mini  the same for the finished NI-released generators, with BERT
#             or with the small encoder as the student
#   student_sides_a2r, student_sides_all  one small generator learns the attention of the five plain A2R
#             generators, or of all 21 fine-tuned ones of finished USR sessions, each weighted by its evidence for
#             the class of the review (needs the sessions in the outputs as inputs, ATTACH)
#   single_student_mini, single_student_ni_released, single_student_sides_a2r, single_student_sides_all  the
#             rationale-based predictor on such a student
#   smoke_r6  generators alone and averaged, and a student, on small subsets (minutes)
#   a2r_ce, ni_ce  A2R and NI with the objective as published. The released code, and so all
#             other runs, applies the softmax twice
#   a2r_weak, a2r_strong  A2R with only one of the two deviations of the released code: its cross-entropy but the
#             published weight of the closeness term, or the usual cross-entropy but the released weight
#   a2r_orig  A2R with the objective in the code of its authors (Yu et al., 2021): the usual cross-entropy, but a closeness
#             term that is far stronger than the published one of the base paper
#   released_ce, frozen_ce  NI with the alignment defect of the released code, and the frozen generator, with the objective
#             as published
#   a2r_alone  A2R without the closeness term, so that its generator learns alone
#   a2r_neg, a2r_pos  A2R whose start values make it look for the evidence of class 0 or 1
#   a2r_abs   A2R whose attention follows the strength of the evidence, whichever class it speaks for
#   a2r_mini, a2r_mini_ce  A2R with a small generator (MiniLM) and BERT as the predictor, nothing else changed: with the
#             released objective, and with the published one
#   a2r_half, a2r_half_ce  the same with the first six of BERT's twelve layers as the generator
#   smoke_loss  four of these on small subsets (minutes)
#   smoke_cause  a2r_orig and a2r_strong on small subsets (minutes)
#   smoke_mini  a2r_mini and a2r_half on small subsets (minutes)
#   llm       a language model (Qwen3-8B, on both GPUs) points to the evidence in every test document, without
#             any training: it rates the phrases of a review (USR) or names sentences (MultiRC, FEVER)
#   smoke_llm  the same for 16 documents (minutes)
#   attention  evaluates the finished runs of DATASET again, of this session and of attached ones,
#             and saves the attention of their generators (no training), to average them over seeds
#   inputs    lists the runs in the attached outputs (needs no GPU)
# A stage name may end in @wN to use WINDOW = N for that stage only, e.g.
#     STAGES = ["setup", ["released", "frozen@w5"], "probe", "pack"]
# Stages that train one model (OWN_SEED_STAGES) may end in @sN to use SEED = N, so that two seeds run side by side:
#     STAGES = ["setup", ["a2r_ce@s1", "a2r_ce@s2"], "probe", "pack"]

import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time

STAGES = ["setup", "smoke"]

SEED = 1      # random seed, also part of the run name
BATCH = 8     # the paper uses 16, which needs more than the 16 GB of a Kaggle GPU
P = 0.2       # final / fixed noise level
P0 = 0.5      # initial noise level of decaying schedules
GAMMA = 1.0   # exponential decay rate per epoch
EVIDENCE_P = 0.3       # noise level of frozen_en
EXPOSURE = 0.9         # exposure the controller of frozen_closed holds
TRUNCATION = "right"   # reviews longer than 512 tokens: "right" keeps the beginning, "left" keeps the end
WINDOW = 1             # rank tokens by attention averaged over this many tokens (odd); 5 selects phrases
DATASET = "usr"        # "usr" (USR Movie Review), "multirc", "fever", "hatexplain", "yelp" or a key of HOTEL
TIME_LIMIT_HOURS = 9.5 # stop training after this long and evaluate the best checkpoint, so that a run
                       # fits into a 12-hour Kaggle session (USR runs since round 2, MultiRC/FEVER always)
SNAPSHOTS = 250        # every this many updates (every 50 until update 500), store what the model selects on 200 test
                       # texts; the training stays the same
# MultiRC/FEVER sessions that do not fit into one Kaggle session (added 2026-12-21): training pauses
# EVAL_RESERVE_HOURS before SESSION_HOURS after the start of this cell, saves its full state
# (runs/<run>/checkpoints/resume.pt) and the session ends normally, so that Kaggle keeps its output.
# The next version of the notebook, with that output attached (Add Input) and "restore" as its
# first stage, continues where it stopped. TIME_LIMIT_HOURS counts the training time of all
# sessions together, so a run split over sessions stops where it would have stopped in one
SESSION_HOURS = 11.5
EVAL_RESERVE_HOURS = 1.5
SESSION_START = time.time()
# Outputs of earlier versions to attach, as "owner/notebook/versions/12": the same as Add Input, but
# also for several versions of one notebook. The stage "inputs" lists what they contain
ATTACH = []

# Round 2 (2026-11-23), fixed before any run: DR sets the predictor's learning
# rate to the selection rate times the generator's (Liu et al., 2023): 0.2 x 2e-5;
# vicinal swaps 20% of the selected tokens; coupling passes the predictor's loss
# to the generator at full weight
DR_RP_LR = 4e-6
PERTURBATION = 0.2
COUPLING = 1.0
# USR probes run by the probe stage (None = all of PROBES; round 2 ran only
# "tail" and "tail_random", round 3 needs all of them for seeds 4 and 5)
USR_PROBES = None

# Round 3 (2026-11-25), fixed before any run.
# HateXplain as released by Mathew et al. (2021), pinned to the commits that last
# changed the two files; GenSPP's split is rebuilt from them (prepare_dataset.py).
HX_FILES = {"dataset.json": "2d804e29058726c76e835e043d9ec79169879fa6",
            "post_id_divisions.json": "b94c830456f2088714a5635a2c79edac652a5c7b"}
HX_URL = "https://raw.githubusercontent.com/hate-alert/HateXplain/{commit}/Data/{name}"
# share of highlighted words in the training posts (9.96%); phrase selection
# uses w = 3, the odd window closest to the mean training span (2.2 words): frozen@w3
HX_SPARSITY = 0.1
# at most this many epochs (patience 2 as everywhere). Changed from 5 after
# results_v43-v45: with 674 updates per epoch (USR: 2,500), the frozen generator's
# validation loss was still falling after 5 epochs in 5 of 6 runs; the fine-tuned runs
# stopped by patience within 5 epochs. 30 epochs = 20,220 updates. Runs with a cap
# other than 5 are named hatexplain_<name>_e<cap>_seed<N>
HX_EPOCHS = 30
HX_PROBES = {"random": ["--selection_method", "random", "--mask_special_tokens"]}

# Round 4 (2026-11-26), fixed before any run. Hotel Reviews (Wang et al., 2010) with
# the human rationales of Bao et al. (2018), from their archive (checksum below); the
# split of FR, MGR, DR and VER, rebuilt by data_preprocessing/hotel/prepare_dataset.py.
# DATASET -> (aspect, split). In the standard split, every test review is also a
# training review; "clean" removes them from training and validation, and drops the
# validation reviews that also occur in training.
HOTEL = {"hotel_location": ("Location", "clean"), "hotel_service": ("Service", "clean"),
         "hotel_cleanliness": ("Cleanliness", "clean"), "hotel_location_std": ("Location", "standard")}
HOTEL_URL = "https://people.csail.mit.edu/yujia/files/r2a/data.zip"
HOTEL_SHA256 = "23fcb4cac883ec1de86d83a7747294d7fdae10061d3803fd4c34c930e66f25de"
# selection rate of VER's results table (about 15% on every aspect), so that the
# published numbers are at the same rate; phrase window 5 as on USR (there are no
# training rationales to set it from): frozen@w5. Epoch cap as for HateXplain.
HOTEL_SPARSITY = 0.15
HOTEL_EPOCHS = 30
# random selection; single tokens (FG for the frozen@w5 model); phrases (+PS for the others)
HOTEL_PROBES = {"random": ["--selection_method", "random", "--mask_special_tokens"],
                "w1": [], "w5": ["--selection_window", 5]}

# Round 6 (2026-12-26), fixed before any run on Kaggle. Yelp reviews (Yelp polarity, Zhang et al.,
# 2015) with the human marks of Yelp-HAT (Sen et al., 2020) for the test, prepared by
# data_preprocessing/yelp/prepare_dataset.py. Checksums below; the marks come from one version
# of the authors' repository. The settings are those of USR: 40,000 training reviews, selection
# rate 0.2, at most 5 epochs, phrase window 5; probes as for Hotel Reviews.
YELP_URL = "https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz"
YELP_SHA256 = "528f22e286cad085948acbc3bea7e58188416546b0e364d0ae4ca0ce666abe35"
HAT_URL = ("https://raw.githubusercontent.com/cansusen/Human-Attention-for-Text-Classification/"
           "205c1552bc7be7ec48623d79d85d4c6fbfe62362/raw_data/{name}")
HAT_SHA256 = {"ham_part1(50words).csv": "b41d671c0585dd17ed0f6a36b9a57a33b1ba594e97e9c037cfb554eff8c96ced",
              "ham_part3.csv": "aa8ca3b2cd2ccbabdd863b2e4685b5183b692c698ac4a225aad089bb8a885bc8",
              "ham_part4.csv": "3c38a783c7ce6114e1ece1ce6204a823c1424cef05113fbea043b3da87fd8ec4",
              "ham_part5.csv": "14a2b16eeac859f60ae352b3e98a359ca2fa28354e6a91caaaca72b61e330365",
              "ham_part6(100words).csv": "517d26c298a03a96391206674acacc7f955f92520dcbc40d219ebb93b65d013e",
              "ham_part7.csv": "0e48f992c078a4344648542102058c03cf4d67fba8729a356cab7c0bf665d440",
              "ham_part8(200words).csv": "81dd32010f7c331e100483537ec7a73514ed01361d0006966e2b0f62a23a7bce"}
YELP_SPARSITY = 0.2
YELP_EPOCHS = 5
YELP_PROBES = HOTEL_PROBES
# seed of the query-only model of every PoE run, so that all seeds share it
QUERY_ONLY_SEED = 1

# Round 5 (2026-12-24), fixed before any run. MultiRC/FEVER, chosen on training and
# validation data (results/pilot_2026-12-24): the encoder of the pairwise generator is a
# public relevance model (22.7M parameters, trained on MS MARCO web search, not on
# MultiRC or FEVER), pinned to one version. With a frozen encoder, some seeds need about
# 1,000 updates at 1e-3 to rank relevant sentences first instead of last, so the two linear
# layers learn at REL_HEAD_LR in all three stages. The encoder of rel_tuned learns at 2e-5,
# like every other fine-tuned encoder, so that rel_frozen and rel_tuned differ in
# --freeze_encoder_bb only
REL_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"
REL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
REL_HEAD_LR = 1e-3
# HateXplain: at 2e-5 the frozen generator needs about 20,000 updates to converge, but its
# runs stopped after 7-12 epochs (4,718-8,088 updates) because the predictor had stopped
# improving (results_v64-v66). At 1e-3 it converges within 750-1,500 updates (674 per epoch).
# Chosen by the loss on held-out training posts; the pilot also measured F1 on the test
# posts, where both rates end at the same average once converged
FROZEN_LR = 1e-3

# Round 6 (2026-12-25), fixed before any run: generators trained alone and averaged over seeds
# (model/averaging.py). Name -> encoder and its version on the Hugging Face Hub (None = BERT)
GENERATORS = {"mini": ("nreimers/MiniLM-L6-H384-uncased", "3276f0fac9d818781d7a1327b3ff818fc4e643c0"), "bert": (None, None)}
# Objective of the stage a2r_orig, options of run_words.py
ORIGINAL_A2R = ["--standard_loss", "--closeness", "two_way_kl", "--proximity", 1.0]
# Layers of the generator in the stages a2r_half and a2r_half_ce
HALF_OF_BERT = 6
# Generators per averaged run. The run with SEED = S averages those trained with seeds
# 5(S-1)+1, ..., 5S: runs with different seeds share no generator
AVERAGE_OVER = 5
# One generator instead of five: a student learns their mean attention (--imitate), without labels. Its
# encoder learns like every other generator, its two new linear layers faster, for one epoch, as in the pilot
STUDENT = ["--bb_head_lr", 1e-3, "--num_epochs", 1, "--valid_subset", 1000]
# Most fine-tuned USR generators look for the evidence of one class only (model/sides.py). For every finished run
# (seeds 1, 2, ...), the share of random selections that its predictor calls positive, on the test reviews (2026-12-26).
# Students of these generators learn from every one of them where it looks, on this many training reviews
RANDOM_POSITIVE = {
    "a2r": [0.0090, 0.0140, 0.9970, 0.0040, 0.0000],
    "ni": [0.0075, 0.0100, 0.4130, 0.6155, 0.6680],
    "ni_released": [0.0840, 0.3405, 0.6575, 0.4325, 0.3985],
    "dr": [0.0520, 0.9420, 0.0045],
    "vicinal": [0.9970, 0.1940, 0.0075]
}
SIDES_SUBSET = 16000
# A language model as generator (model/llm_select.py) and its version on the Hugging Face Hub
LANGUAGE_MODEL = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")

# MultiRC/FEVER: noise level of Storek et al. (2023) for the dataset; epochs,
# patience and one validation per epoch as in our USR runs (run_words.py)
CE = {
    "multirc": {"p": 0.3, "epochs": 5, "patience": 2},
    "fever": {"p": 0.05, "epochs": 5, "patience": 2},
}
ERASER_URL = "http://www.eraserbenchmark.com/zipped/{}.tar.gz"
DATA_DIR = "/kaggle/working/data"

REPO_URL = "https://github.com/Mano-08/rationalizing-neural-predictions.git"
BRANCH = "ani"
REPO = "/kaggle/working/noise_injection"
OUT = "/kaggle/working/runs"

# Parallel runs: devices to use (None = every GPU found) and seconds between
# status lines
DEVICES = None
STATUS_EVERY = 300

# stages that are one independent training run and may run in parallel
# Stages that may have a seed of their own (stage@sN)
OWN_SEED_STAGES = ["a2r", "ni", "released", "a2r_ce", "ni_ce", "a2r_weak", "a2r_strong", "a2r_orig", "a2r_alone", "a2r_neg", "a2r_pos", "a2r_abs",
                   "released_ce", "frozen_ce", "a2r_mini", "a2r_mini_ce", "a2r_half", "a2r_half_ce"]
PARALLEL_STAGES = ["ni", "released", "a2r", "a2r_ce", "ni_ce", "a2r_weak", "a2r_strong", "a2r_orig", "a2r_alone", "a2r_neg", "a2r_pos", "a2r_abs",
                   "released_ce", "frozen_ce", "a2r_mini", "a2r_mini_ce", "a2r_half", "a2r_half_ce", "exp", "cos", "closed", "full", "judge", "frozen", "frozen_ni", "frozen_en", "frozen_closed",
                   "dr", "vicinal", "ni_coupled", "a2r_coupled", "frozen_x",
                   "a2r_dm", "ni_dm", "released_dm", "frozen_dm", "a2r_dm_poe", "frozen_dm_poe", "frozen_x_poe",
                   "rel_frozen", "rel_tuned", "rel_untrained", "frozen_lr",
                   "alone_mini", "alone_bert", "average_mini", "average_bert", "single_mini", "single_bert",
                   "average_a2r", "average_ni", "average_ni_released",
                   "student_mini", "student_ni_released", "student_ni_released_mini", "single_student_mini", "single_student_ni_released",
                   "student_sides_a2r", "student_sides_all", "single_student_sides_a2r", "single_student_sides_all"]

# probe stage: name -> options of run_words.py --evaluate
PROBES = {
    "head": ["--save_attention"],
    "head_w5": ["--selection_window", 5],
    "tail": ["--truncation_side", "left", "--save_attention"],
    "tail_w5": ["--truncation_side", "left", "--selection_window", 5],
    "tail_w9": ["--truncation_side", "left", "--selection_window", 9],
    "tail_random": ["--truncation_side", "left", "--selection_method", "random", "--mask_special_tokens"],
}
INPUTS = "/kaggle/input"

# device and log file of the parallel run a thread belongs to
_parallel = threading.local()
# exit code of run_ce.py when it paused (PAUSED in run_ce.py), and the runs paused in this session
CE_PAUSED = 75
PAUSED_RUNS = []
# generators that were not trained, because the session would have ended before they finish
NOT_STARTED = []
# attached outputs (ATTACH) -> their folder
ATTACHED = {}
# problems that do not stop the session, because Kaggle may not keep the output of a failed one;
# printed at the end
PROBLEMS = []


def is_ce():
    if DATASET not in ["usr", "hatexplain", "yelp"] + list(CE) + list(HOTEL):
        raise ValueError(f"Unknown DATASET {DATASET!r}: use 'usr', 'multirc', 'fever', 'hatexplain', 'yelp' or one of {', '.join(HOTEL)}")
    return DATASET in CE


def is_hx():
    return not is_ce() and DATASET == "hatexplain"


def is_hotel():
    return not is_ce() and DATASET in HOTEL


def is_yelp():
    return not is_ce() and DATASET == "yelp"


def is_prepared():
    # token-level datasets that setup downloads and prepares (all but USR)
    return is_hx() or is_hotel() or is_yelp()


def token_settings():
    # selection rate, epoch cap and probes of a prepared token-level dataset
    if is_hx():
        return {"sparsity": HX_SPARSITY, "epochs": HX_EPOCHS, "probes": HX_PROBES}
    if is_yelp():
        return {"sparsity": YELP_SPARSITY, "epochs": YELP_EPOCHS, "probes": YELP_PROBES}
    return {"sparsity": HOTEL_SPARSITY, "epochs": HOTEL_EPOCHS, "probes": HOTEL_PROBES}


def of_dataset(name):
    # run of this dataset, not of another one whose name extends it (hotel_location_std)
    longer = [other for other in list(HOTEL) + ["hatexplain"] if other != DATASET and other.startswith(DATASET)]
    return name.startswith(DATASET + "_") and not name.startswith(tuple(f"{other}_" for other in longer))


def data_path():
    if is_ce() or is_prepared():
        return os.path.join(DATA_DIR, DATASET)
    return os.path.join(REPO, "usr_movie_review")


def stats_path(name):
    return os.path.join(data_path(), "word_statistics", name)


def judge_path():
    return os.path.join(OUT, "full_text", "checkpoints", "full_text.pt")


def device_args():
    device = getattr(_parallel, "device", None)
    return ["--device", device] if device else []


def common():
    if is_prepared():
        # HateXplain, Hotel and Yelp: no truncation (posts of at most 30 words, reviews of
        # at most 300); special tokens are never attended to or selected
        settings = token_settings()
        return ["--data_path", data_path(), "--batch_size", BATCH, "--seed", current_seed(), "--sparsity", settings["sparsity"],
                "--mask_special_tokens", "--num_epochs", settings["epochs"]] + device_args()
    truncation = ["--truncation_side", "left"] if TRUNCATION == "left" else []
    return ["--data_path", data_path(), "--batch_size", BATCH, "--seed", current_seed()] + truncation + device_args()


def window():
    # WINDOW, or the window of a stage given as "name@wN"
    override = getattr(_parallel, "window", None)
    return WINDOW if override is None else override


def current_seed():
    # SEED, unless the running stage has a seed of its own (stage@sN)
    override = getattr(_parallel, "seed", None)
    return SEED if override is None else override


def split_stage(stage):
    # "frozen@w5" -> ("frozen", 5, None); "a2r_ce@s2" -> ("a2r_ce", None, 2); "frozen" -> ("frozen", None, None)
    name, *options = stage.split("@")
    size, seed = None, None
    for option in options:
        kind, number = option[:1], int(option[1:]) if option[1:].isdigit() else 0
        if kind == "w" and number % 2 == 1:
            size = number
        elif kind == "s" and number > 0 and name in OWN_SEED_STAGES:
            seed = number
        elif kind == "s" and number > 0:
            raise ValueError(f"Stage {stage!r}: only these stages can have a seed of their own: {', '.join(OWN_SEED_STAGES)}")
        else:
            raise ValueError(f"Stage {stage!r}: after @ comes w and an odd number (the window) or s and a seed")
    return name, size, seed


def selection():
    # options of run_words.py only
    return ["--selection_window", window()] if window() > 1 else []


def run_name(name, seed = None, size = None):
    seed, size = current_seed() if seed is None else seed, window() if size is None else size
    if is_ce():
        return f"{DATASET}_{name}_seed{seed}"
    if is_prepared():
        epochs = token_settings()["epochs"]
        return f"{DATASET}_{name}" + (f"_w{size}" if size > 1 else "") + (f"_e{epochs}" if epochs != 5 else "") + f"_seed{seed}"
    return name + ("_tail" if TRUNCATION == "left" else "") + (f"_w{size}" if size > 1 else "") + f"_seed{seed}"


def sh(*command, cwd = None, ok_codes = (0,)):
    # runs a command and streams its output into the notebook, or into the
    # log file when it belongs to a parallel run
    output = getattr(_parallel, "log", None) or sys.stdout
    command = [str(part) for part in command]
    print("$ " + " ".join(command), file = output, flush = True)
    # progress bars are refreshed every 30 s to keep the logs short
    env = dict(os.environ, PYTHONUNBUFFERED = "1", TQDM_MININTERVAL = "30")
    process = subprocess.Popen(command, cwd = cwd, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT)
    for chunk in iter(lambda: process.stdout.read1(4096), b""):
        output.write(chunk.decode(errors = "replace"))
        output.flush()
    if process.wait() not in ok_codes:
        raise RuntimeError(f"Command failed with exit code {process.returncode}: {' '.join(command)}")
    return process.returncode


def python(script, *args, ok_codes = (0,)):
    return sh(sys.executable, script, *args, cwd = os.path.join(REPO, "model"), ok_codes = ok_codes)


def need(path, stage):
    if not os.path.exists(path):
        raise RuntimeError(f"Missing {path} - run the '{stage}' stage first")


def clone():
    if not os.path.exists(os.path.join(REPO, "model", "run_words.py")):
        sh("git", "clone", "-b", BRANCH, REPO_URL, REPO)


def ce_common():
    # options of run_ce.py shared by training and evaluation
    return ["--dataset", DATASET, "--data_path", data_path(), "--batch_size", BATCH, "--seed", SEED,
            "--selection_method", "sentences"] + device_args()


def ce_train_run(name, *args):
    # one full training + evaluation on MultiRC or FEVER
    name = run_name(name)
    save_path = os.path.join(OUT, name)
    if os.path.exists(os.path.join(save_path, "results.json")):
        print(f"== {name} is finished, skipping")
        return
    need(os.path.join(data_path(), "word_statistics", "train_replacement_probs.pkl"), "setup")
    if TRUNCATION != "right" or WINDOW != 1:
        print("Note: TRUNCATION and WINDOW do not apply to MultiRC/FEVER and are ignored")
    settings = CE[DATASET]
    print(f"== {name}")
    pause_at = SESSION_START + (SESSION_HOURS - EVAL_RESERVE_HOURS) * 3600
    if ce_training_done(save_path):
        print(f"== {name}: training is finished, evaluating only")
        python("run_ce.py", "--evaluate", *ce_common(), "--save_path", save_path, *args)
        return
    if os.path.exists(os.path.join(save_path, "checkpoints", "resume.pt")):
        print(f"== {name}: continuing from its saved state")
    code = python("run_ce.py", "--train", "--evaluate", *ce_common(), "--num_epochs", settings["epochs"],
                  "--patience", settings["patience"], "--validations_per_epoch", 1, "--time_limit_hours", TIME_LIMIT_HOURS,
                  "--pause_at", pause_at, "--save_path", save_path, *args, ok_codes = (0, CE_PAUSED))
    if code == CE_PAUSED:
        PAUSED_RUNS.append(name)
        print(f"== {name} PAUSED (session time is up); continue it in the next session (TO_RUN.md)")


def ce_training_done(save_path):
    # trained but not evaluated (a session cut off during the evaluation). Runs before
    # 2026-12-21 have no training_done.json: their training stopped by patience or the
    # time limit if the last entry of metrics.json says so
    checkpoints = os.path.join(save_path, "checkpoints")
    if os.path.exists(os.path.join(checkpoints, "resume.pt")) or not os.path.exists(os.path.join(checkpoints, "bb_model.pt")):
        return False
    if os.path.exists(os.path.join(checkpoints, "training_done.json")):
        return True
    try:
        with open(os.path.join(checkpoints, "metrics.json")) as f:
            last = json.load(f)[-1]
    except (OSError, ValueError, IndexError):
        return False
    return bool(last.get("stopped_by_time_limit")) or last.get("patience_left") == 0


def not_for_ce(stage):
    if is_ce():
        raise RuntimeError(f"Stage '{stage}' is not available for {DATASET}; see TO_RUN.md")


def train_run(name, *args):
    # one full training + evaluation
    name = run_name(name)
    save_path = os.path.join(OUT, name)
    if os.path.exists(os.path.join(save_path, "results.json")):
        print(f"== {name} is finished, skipping")
        return
    print(f"== {name}")
    # the faithfulness judge is used as soon as it has been trained
    judge = ["--faithfulness_model", judge_path()] if os.path.exists(judge_path()) else []
    # what the model selects during training, only for a generator and a predictor that learn together
    snapshots = [] if "--generators" in args else ["--snapshots", SNAPSHOTS]
    python("run_words.py", "--train", "--evaluate", *common(), *selection(), *judge, "--time_limit_hours", TIME_LIMIT_HOURS,
           *snapshots, "--save_path", save_path, *args)


def ce_setup():
    # download the ERASER dataset, then preprocess it as in the README
    if os.path.exists(os.path.join(data_path(), "word_statistics", "train_replacement_probs.pkl")):
        print(f"{DATASET} is ready in {data_path()}")
        return
    import nltk
    for resource in ["punkt", "punkt_tab"]:
        nltk.download(resource, quiet = True)
    raw = os.path.join(DATA_DIR, "raw")
    os.makedirs(raw, exist_ok = True)
    archive = os.path.join(raw, f"{DATASET}.tar.gz")
    if not os.path.exists(os.path.join(raw, DATASET, "train.jsonl")):
        import urllib.request
        print(f"Downloading {ERASER_URL.format(DATASET)}", flush = True)
        urllib.request.urlretrieve(ERASER_URL.format(DATASET), archive)
        with tarfile.open(archive) as tar:
            tar.extractall(raw, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    scripts = os.path.join(REPO, "data_preprocessing", DATASET)
    sh(sys.executable, "prepare_dataset.py", f"--data_path={os.path.join(raw, DATASET)}", f"--save_path={data_path()}",
       "--lower_case", cwd = scripts)
    sh(sys.executable, "generate_word_statistics.py", f"--data_path={data_path()}", cwd = scripts)
    sh("wc", "-l", *[os.path.join(data_path(), f"{split}.jsonl") for split in ["train", "valid", "test"]])


def stage_setup():
    sh(sys.executable, "-m", "pip", "install", "-q", "termcolor")
    if shutil.which("nvidia-smi"):
        sh("nvidia-smi")
    else:
        print("No GPU found - switch the accelerator on")
    if is_ce():
        ce_setup()
        return
    if is_hx():
        hx_setup()
    if is_hotel():
        hotel_setup()
    if is_yelp():
        yelp_setup()
    # word statistics of the training split (USR's script works for any dataset in its format)
    if not os.path.exists(stats_path("train_replacement_probs.pkl")):
        sh(sys.executable, "generate_word_statistics.py", f"--data_path={data_path()}",
           cwd = os.path.join(REPO, "data_preprocessing", "usr_movie_review"))


def checksum(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path, sha256):
    # downloads a file unless it is there, and checks it
    import urllib.request
    if not os.path.exists(path):
        print(f"Downloading {url}", flush = True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    found = checksum(path)
    if found != sha256:
        raise RuntimeError(f"{path} has checksum {found}, expected {sha256}: delete it and run setup again")


def yelp_setup():
    # Yelp: download the reviews and the human marks, check them, prepare the splits
    if os.path.exists(os.path.join(data_path(), "test.jsonl")):
        print(f"{DATASET} is ready in {data_path()}")
        return
    import urllib.parse
    raw = os.path.join(DATA_DIR, "raw", "yelp")
    marks = os.path.join(raw, "hat")
    os.makedirs(marks, exist_ok = True)
    archive = os.path.join(raw, "yelp.tgz")
    download(YELP_URL, archive, YELP_SHA256)
    for name, sha256 in HAT_SHA256.items():
        download(HAT_URL.format(name = urllib.parse.quote(name)), os.path.join(marks, name), sha256)
    sh(sys.executable, "prepare_dataset.py", "--yelp_path", archive, "--hat_path", marks, "--data_path", data_path(),
       cwd = os.path.join(REPO, "data_preprocessing", "yelp"))


def hotel_setup():
    # Hotel: download the archive of Bao et al. (2018), check it, prepare one aspect
    if os.path.exists(os.path.join(data_path(), "test.jsonl")):
        print(f"{DATASET} is ready in {data_path()}")
        return
    import hashlib
    import urllib.request
    raw = os.path.join(DATA_DIR, "raw", "hotel")
    os.makedirs(raw, exist_ok = True)
    archive = os.path.join(raw, "data.zip")
    if not os.path.exists(archive):
        print(f"Downloading {HOTEL_URL}", flush = True)
        urllib.request.urlretrieve(HOTEL_URL, archive + ".part")
        os.replace(archive + ".part", archive)
    digest = hashlib.sha256()
    with open(archive, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != HOTEL_SHA256:
        raise RuntimeError(f"{archive} has checksum {digest.hexdigest()}, expected {HOTEL_SHA256}: delete it and run setup again")
    aspect, split = HOTEL[DATASET]
    sh(sys.executable, "prepare_dataset.py", "--zip_path", archive, "--aspect", aspect, "--split", split,
       "--data_path", data_path(), cwd = os.path.join(REPO, "data_preprocessing", "hotel"))


def hx_setup():
    # HateXplain: download the pinned release and rebuild GenSPP's split
    if os.path.exists(os.path.join(data_path(), "test.jsonl")):
        print(f"hatexplain is ready in {data_path()}")
        return
    import urllib.request
    raw = os.path.join(DATA_DIR, "raw", "hatexplain")
    os.makedirs(raw, exist_ok = True)
    for name, commit in HX_FILES.items():
        target = os.path.join(raw, name)
        if not os.path.exists(target):
            url = HX_URL.format(commit = commit, name = name)
            print(f"Downloading {url}", flush = True)
            urllib.request.urlretrieve(url, target)
    sh(sys.executable, "prepare_dataset.py", "--raw_path", raw, "--data_path", data_path(),
       cwd = os.path.join(REPO, "data_preprocessing", "hatexplain"))


def stage_smoke():
    if is_ce():
        need(os.path.join(data_path(), "word_statistics", "train_replacement_probs.pkl"), "setup")
        python("run_ce.py", "--train", "--evaluate", "--inject_noise", "--noise_p", CE[DATASET]["p"], *ce_common(),
               "--train_subset", 800, "--valid_subset", 200, "--test_subset", 200, "--num_epochs", 1,
               "--save_path", os.path.join(OUT, f"{DATASET}_smoke"))
        return
    need(stats_path("train_replacement_probs.pkl"), "setup")
    python("run_words.py", "--train", "--evaluate", "--inject_noise", "--noise_p", P, *common(), *selection(),
           "--train_subset", 800, "--valid_subset", 200, "--test_subset", 200, "--num_epochs", 1,
           "--save_path", os.path.join(OUT, "smoke"))


def stage_ni():
    if is_ce():
        # NI with the alignment fixed
        return ce_train_run("ni", "--inject_noise", "--noise_p", CE[DATASET]["p"])
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("ni", "--inject_noise", "--noise_p", P)


def stage_released():
    if is_ce():
        # NI with the alignment defect of the released code (training only)
        return ce_train_run("released", "--inject_noise", "--noise_p", CE[DATASET]["p"], "--legacy_alignment")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    # exactly as released, to compare with the published "tuned gen. weights + NI" row
    train_run("ni_released", "--inject_noise", "--noise_p", P, "--legacy_alignment")


def stage_baseline():
    not_for_ce("baseline")
    stage_ni()
    stage_released()


def stage_control():
    not_for_ce("control")
    source = os.path.join(OUT, run_name("ni"))
    need(os.path.join(source, "checkpoints", "bb_model.pt"), "ni")
    # evaluation overwrites results.json, so it runs on a copy
    target = os.path.join(OUT, run_name("control_random"))
    shutil.rmtree(target, ignore_errors = True)
    shutil.copytree(source, target)
    python("run_words.py", "--evaluate", "--selection_method", "random", "--mask_special_tokens", *common(), *selection(),
           "--save_path", target)


def stage_judge():
    not_for_ce("judge")
    save_path = os.path.join(OUT, "full_text")
    if os.path.exists(os.path.join(save_path, "results.json")):
        print("== full_text is finished, skipping")
        return
    python("run_full_text.py", "--train", "--evaluate", *common(), "--save_path", save_path)


def stage_rescore():
    not_for_ce("rescore")
    need(judge_path(), "judge")
    # only valid for runs trained with the default selection options, as below
    for run_path in sorted(glob.glob(os.path.join(OUT, "*_seed*"))):
        if "control_random" in run_path or not os.path.exists(os.path.join(run_path, "checkpoints", "bb_model.pt")):
            continue
        print(f"== rescoring {os.path.basename(run_path)}")
        python("run_words.py", "--evaluate", *common(), *selection(), *training_options(run_path), "--faithfulness_model", judge_path(), "--save_path", run_path)


def stage_prep():
    not_for_ce("prep")
    need(judge_path(), "judge")
    if not os.path.exists(stats_path("train_mlm_candidates.npy")):
        python("build_mlm_replacements.py", "--data_path", data_path())
    if not os.path.exists(stats_path("train_replacement_probs_saliency.pkl")):
        python("build_saliency_probs.py", "--data_path", data_path(), "--classifier_path", os.path.join(OUT, "full_text"))


def stage_a2r():
    if is_ce():
        return ce_train_run("a2r")
    train_run("a2r")


def stage_a2r_ce():
    # A2R with the objective as published. The released code applies the softmax twice, among others
    not_for_ce("a2r_ce")
    train_run("a2r_ce", "--standard_loss")


def stage_ni_ce():
    # NI with the objective as published
    not_for_ce("ni_ce")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("ni_ce", "--inject_noise", "--noise_p", P, "--standard_loss")


def stage_a2r_weak():
    # The released code sums the closeness term over the batch but averages the cross-entropy, so its weight per review is
    # --proximity times the batch size. Here, it is 0.1, as published; the cross-entropy is that of the released code
    not_for_ce("a2r_weak")
    train_run("a2r_weak", "--proximity", 0.1/BATCH)


def stage_a2r_strong():
    # the other way round: the usual cross-entropy, and the weight that the closeness term has in the released code
    not_for_ce("a2r_strong")
    train_run("a2r_strong", "--standard_loss", "--proximity", 0.1*BATCH)


def stage_a2r_orig():
    # the objective in the code of the original A2R (Yu et al., 2021): the usual cross-entropy, the KL divergences in both
    # directions in place of the Jensen-Shannon divergence, and weight 1
    not_for_ce("a2r_orig")
    train_run("a2r_orig", *ORIGINAL_A2R)


def stage_released_ce():
    # NI as in the released code (with its alignment defect), but with the objective as published
    not_for_ce("released_ce")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("ni_released_ce", "--inject_noise", "--noise_p", P, "--legacy_alignment", "--standard_loss")


def stage_frozen_ce():
    # the frozen generator with the objective as published
    not_for_ce("frozen_ce")
    train_run("frozen_ce", "--freeze_encoder_bb", "--standard_loss")


def stage_a2r_alone():
    # no closeness term: the generator does not hear from the rationale-based predictor
    not_for_ce("a2r_alone")
    train_run("a2r_alone", "--proximity", 0)


def stage_a2r_mini():
    # a small encoder for the generator; the predictor and everything else as in A2R
    not_for_ce("a2r_mini")
    train_run("a2r_mini", *generator_options("mini"))


def stage_a2r_mini_ce():
    # the same with the objective as published
    not_for_ce("a2r_mini_ce")
    train_run("a2r_mini_ce", *generator_options("mini"), "--standard_loss")


def stage_a2r_half():
    # the first half of BERT's layers as the generator's encoder: as large per layer, but half as deep
    not_for_ce("a2r_half")
    train_run("a2r_half", "--generator_layers", HALF_OF_BERT)


def stage_a2r_half_ce():
    not_for_ce("a2r_half_ce")
    train_run("a2r_half_ce", "--generator_layers", HALF_OF_BERT, "--standard_loss")


def stage_a2r_neg():
    # A2R whose scorer starts in the direction of the evidence for class 0: made to look for criticism
    not_for_ce("a2r_neg")
    train_run("a2r_neg", "--start_side", 0)


def stage_a2r_pos():
    # the same for class 1: made to look for praise
    not_for_ce("a2r_pos")
    train_run("a2r_pos", "--start_side", 1)


def stage_a2r_abs():
    # A2R whose attention follows the strength of the evidence, whichever class it speaks for
    not_for_ce("a2r_abs")
    train_run("a2r_abs", "--strength_attention")


def stage_exp():
    not_for_ce("exp")
    train_run("ani_exp", "--inject_noise", "--noise_schedule", "exponential", "--noise_p0", P0, "--noise_p", P, "--noise_gamma", GAMMA)


def stage_cos():
    not_for_ce("cos")
    train_run("ani_cos", "--inject_noise", "--noise_schedule", "cosine", "--noise_p0", P0, "--noise_p", P)


def stage_closed():
    not_for_ce("closed")
    train_run("ani_closed", "--inject_noise", "--noise_schedule", "closed_loop", "--ctrl_signal", "jsd", "--noise_p", P)


def stage_full():
    not_for_ce("full")
    need(stats_path("train_mlm_candidates.npy"), "prep")
    need(stats_path("train_replacement_probs_saliency.pkl"), "prep")
    train_run("full", "--inject_noise", "--noise_schedule", "closed_loop", "--ctrl_signal", "jsd", "--noise_p", P,
              "--noise_source", "mlm", "--replacement_probs", "saliency")


def stage_frozen():
    # the generator's encoder keeps its pretrained weights, only its two
    # linear layers are trained
    if is_ce():
        return ce_train_run("frozen", "--freeze_encoder_bb")
    train_run("frozen", "--freeze_encoder_bb")


def stage_frozen_ni():
    not_for_ce("frozen_ni")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("frozen_ni", "--freeze_encoder_bb", "--inject_noise", "--noise_p", P)


def stage_frozen_en():
    not_for_ce("frozen_en")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("frozen_en", "--freeze_encoder_bb", "--inject_noise", "--noise_target", "evidence", "--noise_p", EVIDENCE_P)


def stage_frozen_closed():
    not_for_ce("frozen_closed")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("frozen_closed", "--freeze_encoder_bb", "--inject_noise", "--noise_target", "evidence",
              "--noise_schedule", "closed_loop", "--ctrl_signal", "exposure", "--ctrl_target", EXPOSURE,
              "--noise_p", P, "--noise_p_min", 0.0, "--noise_p_max", 1.0)


def stage_dr():
    # DR (Liu et al., 2023): the predictor learns more slowly than the generator
    not_for_ce("dr")
    train_run("dr", "--rp_lr", DR_RP_LR)


def stage_vicinal():
    # a random vicinity of the selection: PERTURBATION of the selected tokens
    # are swapped for other tokens of the review during training
    not_for_ce("vicinal")
    train_run("vicinal", "--selection_perturbation", PERTURBATION)


def stage_ni_coupled():
    # NI with a path from the predictor's loss to the generator (straight-through)
    not_for_ce("ni_coupled")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("ni_coupled", "--inject_noise", "--noise_p", P, "--coupling_weight", COUPLING)


def stage_a2r_coupled():
    # the same path without noise
    not_for_ce("a2r_coupled")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    train_run("a2r_coupled", "--inject_noise", "--noise_p", 0, "--coupling_weight", COUPLING)


def stage_frozen_x():
    # frozen generator that encodes the query with each sentence on its own
    if not is_ce():
        raise RuntimeError("Stage 'frozen_x' is for MultiRC/FEVER only")
    ce_train_run("frozen_x", "--generator", "pairwise", "--freeze_encoder_bb")


# Round 3, experiment 1: the joint generator attends to document tokens only
def ce_only(stage):
    if not is_ce():
        raise RuntimeError(f"Stage '{stage}' is for MultiRC/FEVER only")


def stage_a2r_dm():
    ce_only("a2r_dm")
    ce_train_run("a2r_dm", "--document_attention")


def stage_ni_dm():
    ce_only("ni_dm")
    ce_train_run("ni_dm", "--inject_noise", "--noise_p", CE[DATASET]["p"], "--document_attention")


def stage_released_dm():
    ce_only("released_dm")
    ce_train_run("released_dm", "--inject_noise", "--noise_p", CE[DATASET]["p"], "--legacy_alignment", "--document_attention")


def stage_frozen_dm():
    ce_only("frozen_dm")
    ce_train_run("frozen_dm", "--freeze_encoder_bb", "--document_attention")


# Round 3, experiment 2: product of experts with a query-only model
def query_only_path():
    return os.path.join(OUT, f"{DATASET}_query_only")


def stage_query_only():
    ce_only("query_only")
    if os.path.exists(os.path.join(query_only_path(), "query_probs_train.json")):
        print("== query_only is finished, skipping")
        return
    need(os.path.join(data_path(), "train.jsonl"), "setup")
    python("query_only.py", "--data_path", data_path(), "--save_path", query_only_path(), "--seed", QUERY_ONLY_SEED, *device_args())


def poe_options():
    need(os.path.join(query_only_path(), "query_probs_train.json"), "query_only")
    return ["--poe_probs", query_only_path()]


def stage_a2r_dm_poe():
    ce_only("a2r_dm_poe")
    ce_train_run("a2r_dm_poe", "--document_attention", *poe_options())


def stage_frozen_dm_poe():
    ce_only("frozen_dm_poe")
    ce_train_run("frozen_dm_poe", "--freeze_encoder_bb", "--document_attention", *poe_options())


def stage_frozen_x_poe():
    ce_only("frozen_x_poe")
    ce_train_run("frozen_x_poe", "--generator", "pairwise", "--freeze_encoder_bb", *poe_options())


# Round 5: a public relevance model as the encoder of the pairwise generator
def rel_options():
    return ["--generator", "pairwise", "--pair_encoder", REL_ENCODER, "--pair_revision", REL_REVISION, "--bb_head_lr", REL_HEAD_LR]


def stage_rel_frozen():
    ce_only("rel_frozen")
    ce_train_run("rel_frozen", *rel_options(), "--freeze_encoder_bb")


def stage_rel_tuned():
    ce_only("rel_tuned")
    ce_train_run("rel_tuned", *rel_options())


def stage_rel_untrained():
    ce_only("rel_untrained")
    ce_train_run("rel_untrained", *rel_options(), "--freeze_encoder_bb", "--pair_scorer", "relevance")


def stage_frozen_lr():
    # stage_frozen with a higher learning rate for the generator's two linear layers
    not_for_ce("frozen_lr")
    train_run("frozen_lr", "--freeze_encoder_bb", "--bb_lr", FROZEN_LR)


# Round 6: generators trained alone, averaged over seeds
def generator_options(encoder):
    model, revision = GENERATORS[encoder]
    return ["--generator_model", model, "--generator_revision", revision] if model else []


def generator_seeds():
    return list(range(AVERAGE_OVER*(SEED - 1) + 1, AVERAGE_OVER*SEED + 1))


def find_generators():
    # generators trained alone, of this session and of attached ones
    found = {}
    for path in (sorted(glob.glob(os.path.join(OUT, "*", "checkpoints", "bb_model.pt")))
                 + sorted(glob.glob(os.path.join(INPUTS, "**", "checkpoints", "bb_model.pt"), recursive = True))):
        run_path = os.path.dirname(os.path.dirname(path))
        if not os.path.exists(os.path.join(run_path, "checkpoints", "rp_model.pt")) and os.path.exists(os.path.join(run_path, "results.json")):
            found.setdefault(os.path.basename(run_path), run_path)
    return found


def alone(encoder):
    not_for_ce(f"alone_{encoder}")
    # the window plays no role in training a generator; its attention is saved for every window
    todo = {run_name(f"alone_{encoder}", seed, 1): seed for seed in generator_seeds()}
    for name in sorted(set(todo) & set(find_generators())):
        print(f"== {name} is finished, skipping")
        del todo[name]
    options = lambda name, seed: ["--train", "--evaluate", *common(), "--seed", seed, "--generator_only", "--save_attention",
                                  *generator_options(encoder), "--time_limit_hours", TIME_LIMIT_HOURS, "--save_path", os.path.join(OUT, name)]
    errors, not_started = on_all_gpus([(name, lambda name = name, seed = seed: python("run_words.py", *options(name, seed))) for name, seed in todo.items()],
                                      f"alone_{encoder}", within_session = True)
    NOT_STARTED.extend(not_started)
    if errors:
        raise RuntimeError(f"Failed: {', '.join(errors)}")


def has_to_wait(stage, runs):
    # for generators that this session has no time for
    late = sorted(set(runs) & set(NOT_STARTED))
    if late:
        print(f"== {stage} has to wait for {', '.join(late)}")
    return len(late) > 0


def average(encoder, name, seeds):
    not_for_ce(f"{name}_{encoder}")
    runs = [run_name(f"alone_{encoder}", seed, 1) for seed in seeds]
    if has_to_wait(f"{name}_{encoder}", runs):
        return
    train_run(f"{name}_{encoder}", "--generators", *locate([os.path.join(OUT, run) for run in runs]), "--save_attention")


def finished_generators(name, num_seeds = AVERAGE_OVER):
    # the fine-tuned generators of finished runs, which were trained with their own predictors
    finished = {run: path for run, path in runs_of_dataset().items() if os.path.exists(os.path.join(path, "results.json"))}
    wanted = [run_name(name, seed, 1) for seed in range(1, num_seeds + 1)]
    missing = [run for run in wanted if run not in finished]
    if missing:
        raise RuntimeError(f"Missing runs: {', '.join(missing)}. Attach the outputs of the sessions that trained them (ATTACH or Add Input)")
    return [finished[run] for run in wanted]


def average_finished(name):
    not_for_ce(f"average_{name}")
    train_run(f"average_{name}", "--generators", *finished_generators(name), "--save_attention")


def student(name, encoder, teachers, *options):
    # one generator that learns the mean attention of its teachers, a list of runs; SEED is its own seed
    run = run_name(f"student_{name}", SEED, 1)
    if run in find_generators():
        print(f"== {run} is finished, skipping")
        return
    print(f"== {run}")
    python("run_words.py", "--train", "--evaluate", *common(), "--generator_only", "--save_attention", *generator_options(encoder), *STUDENT,
           *options, "--time_limit_hours", TIME_LIMIT_HOURS, "--save_path", os.path.join(OUT, run), "--imitate", *teachers)


def single_student(name):
    # the rationale-based predictor on the selections of a student
    not_for_ce(f"single_student_{name}")
    run = run_name(f"student_{name}", SEED, 1)
    if has_to_wait(f"single_student_{name}", [run]):
        return
    train_run(f"single_student_{name}", "--generators", *locate([os.path.join(OUT, run)]), "--save_attention")


def stage_alone_mini():
    alone("mini")


def stage_alone_bert():
    alone("bert")


def stage_average_mini():
    average("mini", "average", generator_seeds())


def stage_average_bert():
    average("bert", "average", generator_seeds())


def stage_single_mini():
    average("mini", "single", generator_seeds()[:1])


def stage_single_bert():
    average("bert", "single", generator_seeds()[:1])


def stage_student_mini():
    # of the small generators trained alone that belong to this SEED
    not_for_ce("student_mini")
    runs = [run_name("alone_mini", seed, 1) for seed in generator_seeds()]
    if has_to_wait("student_mini", runs):
        NOT_STARTED.append(run_name("student_mini", SEED, 1))
        return
    student("mini", "mini", locate([os.path.join(OUT, run) for run in runs]))


def stage_student_ni_released():
    not_for_ce("student_ni_released")
    student("ni_released", "bert", finished_generators("ni_released"))


def stage_student_ni_released_mini():
    not_for_ce("student_ni_released_mini")
    student("ni_released_mini", "mini", finished_generators("ni_released"))


def student_sides(name, methods):
    if DATASET != "usr" or TRUNCATION != "left":
        raise RuntimeError(f"student_{name} learns from the finished generators of USR with TRUNCATION = 'left'")
    teachers = [path for method in methods for path in finished_generators(method, len(RANDOM_POSITIVE[method]))]
    student(name, "mini", teachers, "--train_subset", SIDES_SUBSET, "--teacher_random_positive", *[share for method in methods for share in RANDOM_POSITIVE[method]])


def stage_student_sides_a2r():
    student_sides("sides_a2r", ["a2r"])


def stage_student_sides_all():
    student_sides("sides_all", list(RANDOM_POSITIVE))


def stage_single_student_sides_a2r():
    single_student("sides_a2r")


def stage_single_student_sides_all():
    single_student("sides_all")


def stage_single_student_mini():
    single_student("mini")


def stage_single_student_ni_released():
    single_student("ni_released")


def stage_average_a2r():
    average_finished("a2r")


def stage_average_ni():
    average_finished("ni")


def stage_average_ni_released():
    average_finished("ni_released")


# A language model points to the evidence, without training
def language_model(path, *options):
    if is_prepared():
        raise RuntimeError("The stages 'llm' and 'smoke_llm' are for USR, MultiRC and FEVER")
    need(os.path.join(data_path(), "test.jsonl"), "setup")
    if len(get_devices()) < 2:
        raise RuntimeError("The language model needs two GPUs: choose the accelerator GPU T4 x2")
    # splits the model over the GPUs
    if importlib.util.find_spec("accelerate") is None:
        sh(sys.executable, "-m", "pip", "install", "-q", "accelerate")
    model, revision = LANGUAGE_MODEL
    python("llm_select.py", "--task", DATASET if is_ce() else "reviews", "--data_path", data_path(), "--model", model, "--revision", revision,
           *(["--truncation_side", "left"] if not is_ce() and TRUNCATION == "left" else []), "--save_path", path, *options)


def stage_llm():
    # writes one folder per answer, ..._seed1 to ..._seed5 and ..._best
    path = os.path.join(OUT, run_name("llm", 1, 1)[:-len("_seed1")])
    if os.path.exists(os.path.join(f"{path}_best", "answers.json")):
        print(f"== {path} is finished, skipping")
        return
    language_model(path)


def stage_smoke_llm():
    language_model(os.path.join(OUT, f"smoke_{DATASET}_llm"), "--test_subset", 16, "--samples", 2)


def stage_inputs():
    # the runs in the attached outputs, and whether their models are still there
    usable = set({**find_generators(), **find_runs()}.values())
    folders = sorted({os.path.dirname(path) for name in ("results.json", "config.json")
                      for path in glob.glob(os.path.join(INPUTS, "**", "runs", "*", name), recursive = True)} | {path for path in usable if not path.startswith(OUT)})
    print(f"{len(folders)} runs under {INPUTS}, {sum(path in usable for path in folders)} of them with their models")
    for path in folders:
        state = ("usable" if os.path.exists(os.path.join(path, "results.json")) else "not finished") if path in usable else "NO MODELS"
        print(f"{os.path.basename(path):45s} {state:12s} {path}")


def stage_smoke_r6():
    # two generators alone, their average and their student on small subsets for one epoch (minutes)
    not_for_ce("smoke_r6")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    subsets = ["--train_subset", 400, "--valid_subset", 100, "--test_subset", 100, "--num_epochs", 1]
    paths = [os.path.join(OUT, f"smoke_{DATASET}_alone_{encoder}") for encoder in GENERATORS]
    for encoder, path in zip(GENERATORS, paths):
        print(f"== smoke alone_{encoder}", flush = True)
        python("run_words.py", "--train", "--evaluate", *common(), *subsets, "--generator_only", "--save_attention", *generator_options(encoder), "--save_path", path)
    print("== smoke average", flush = True)
    python("run_words.py", "--train", "--evaluate", *common(), *subsets, "--generators", *paths, "--save_attention", "--selection_window", 3,
           "--save_path", os.path.join(OUT, f"smoke_{DATASET}_average"))
    print("== smoke student", flush = True)
    python("run_words.py", "--train", "--evaluate", *common(), *STUDENT, *subsets, "--generator_only", "--save_attention", *generator_options("mini"),
           "--save_path", os.path.join(OUT, f"smoke_{DATASET}_student"), "--imitate", *paths)


def stage_smoke_loss():
    # A2R and NI with the objective as published, and A2R with other options of 2026-12-26
    not_for_ce("smoke_loss")
    need(stats_path("train_replacement_probs.pkl"), "setup")
    smoke_runs([("a2r_ce", ["--standard_loss"]), ("ni_ce", ["--inject_noise", "--noise_p", P, "--standard_loss"]),
                ("a2r_neg", ["--start_side", 0]), ("a2r_abs", ["--strength_attention"])])


def stage_smoke_cause():
    # A2R with a strong closeness term: as in the code of its authors, and with the weight of the released code
    not_for_ce("smoke_cause")
    smoke_runs([("a2r_orig", ORIGINAL_A2R), ("a2r_strong", ["--standard_loss", "--proximity", 0.1*BATCH])])


def stage_smoke_mini():
    # A2R with the smaller generators
    not_for_ce("smoke_mini")
    smoke_runs([("a2r_mini", generator_options("mini")), ("a2r_half", ["--generator_layers", HALF_OF_BERT])])


def smoke_runs(runs):
    # small subsets, one epoch (minutes); "smoke" runs are ignored by probe and pack
    subsets = ["--train_subset", 400, "--valid_subset", 100, "--test_subset", 100, "--num_epochs", 1]
    for name, options in runs:
        print(f"== smoke {name}", flush = True)
        python("run_words.py", "--train", "--evaluate", *common(), *subsets, *options, "--snapshots", 25, "--snapshot_subset", 32,
               "--save_path", os.path.join(OUT, f"smoke_{DATASET}_{name}"))


def stage_smoke_r5():
    # each round-5 option on small subsets for one epoch (minutes); "smoke"
    # runs are ignored by probe and pack
    subsets = ["--train_subset", 400, "--valid_subset", 100, "--test_subset", 100, "--num_epochs", 1]
    if is_ce():
        need(os.path.join(data_path(), "word_statistics", "train_replacement_probs.pkl"), "setup")
        for name, options in [("rel_frozen", ["--freeze_encoder_bb"]), ("rel_tuned", []),
                              ("rel_untrained", ["--freeze_encoder_bb", "--pair_scorer", "relevance"])]:
            print(f"== smoke {name}", flush = True)
            python("run_ce.py", "--train", "--evaluate", *ce_common(), *subsets, "--patience", 2, "--validations_per_epoch", 1,
                   *rel_options(), *options, "--save_path", os.path.join(OUT, f"smoke_{DATASET}_{name}"))
        return
    need(stats_path("train_replacement_probs.pkl"), "setup")
    for name, options in [("frozen_lr", []), ("frozen_lr_w3", ["--selection_window", 3])]:
        print(f"== smoke {name}", flush = True)
        python("run_words.py", "--train", "--evaluate", *common(), *subsets, "--freeze_encoder_bb", "--bb_lr", FROZEN_LR, *options,
               "--save_path", os.path.join(OUT, f"smoke_{DATASET}_{name}"))


def stage_smoke_r3():
    # each round-3 option on small subsets for one epoch (minutes); "smoke"
    # runs are ignored by probe and pack
    subsets = ["--train_subset", 400, "--valid_subset", 100, "--test_subset", 100, "--num_epochs", 1]
    if is_ce():
        need(os.path.join(data_path(), "word_statistics", "train_replacement_probs.pkl"), "setup")
        query_only = os.path.join(OUT, f"smoke_{DATASET}_query_only")
        python("query_only.py", "--data_path", data_path(), "--save_path", query_only, "--subset", 400, "--num_epochs", 1)
        for name, options in [("a2r_dm", ["--document_attention"]),
                              ("ni_dm", ["--inject_noise", "--noise_p", CE[DATASET]["p"], "--document_attention"]),
                              ("frozen_dm_poe", ["--freeze_encoder_bb", "--document_attention", "--poe_probs", query_only]),
                              ("frozen_x_poe", ["--generator", "pairwise", "--freeze_encoder_bb", "--poe_probs", query_only])]:
            print(f"== smoke {name}", flush = True)
            python("run_ce.py", "--train", "--evaluate", *ce_common(), *subsets, "--patience", 2, "--validations_per_epoch", 1,
                   *options, "--save_path", os.path.join(OUT, f"smoke_{DATASET}_{name}"))
        return
    need(stats_path("train_replacement_probs.pkl"), "setup")
    for name, options in [("a2r", []), ("ni", ["--inject_noise", "--noise_p", P]),
                          ("frozen_w3", ["--freeze_encoder_bb", "--selection_window", 3])]:
        print(f"== smoke {name}", flush = True)
        python("run_words.py", "--train", "--evaluate", *common(), *subsets, *options,
               "--save_path", os.path.join(OUT, f"smoke_{DATASET}_{name}"))


def stage_smoke_new():
    # each round-2 option on small subsets for one epoch (minutes), to catch
    # errors before the long runs; "smoke" runs are ignored by probe and pack
    subsets = ["--train_subset", 400, "--valid_subset", 100, "--test_subset", 100, "--num_epochs", 1]
    if is_ce():
        need(os.path.join(data_path(), "word_statistics", "train_replacement_probs.pkl"), "setup")
        python("run_ce.py", "--train", "--evaluate", *ce_common(), *subsets, "--patience", 2, "--validations_per_epoch", 1,
               "--generator", "pairwise", "--freeze_encoder_bb", "--save_path", os.path.join(OUT, f"smoke_{DATASET}_frozen_x"))
        return
    need(stats_path("train_replacement_probs.pkl"), "setup")
    for name, options in [("dr", ["--rp_lr", DR_RP_LR]), ("vicinal", ["--selection_perturbation", PERTURBATION]),
                          ("ni_coupled", ["--inject_noise", "--noise_p", P, "--coupling_weight", COUPLING]),
                          ("a2r_coupled", ["--inject_noise", "--noise_p", 0, "--coupling_weight", COUPLING])]:
        print(f"== smoke {name}", flush = True)
        python("run_words.py", "--train", "--evaluate", *common(), *selection(), *subsets, *options,
               "--save_path", os.path.join(OUT, f"smoke_{name}"))


def training_options(run_path):
    # options of the training run that evaluation has to repeat
    config_path = os.path.join(run_path, "config.json")
    if not os.path.exists(config_path):
        return []
    with open(config_path) as f:
        config = json.load(f)
    options = []
    for key in ["model", "max_length", "sparsity", "generator_model", "generator_revision", "generator_layers"]:
        if config.get(key) is not None:
            options += [f"--{key}", config[key]]
    if config.get("mask_special_tokens"):
        options.append("--mask_special_tokens")
    if config.get("strength_attention"):
        options.append("--strength_attention")
    if config.get("generators"):
        options += ["--generators", *locate(config["generators"])]
    return options


def locate(generators):
    # the generators of a finished run; their paths differ if they come from an attached session
    found = find_generators()
    missing = [os.path.basename(path) for path in generators if not os.path.exists(path) and os.path.basename(path) not in found]
    if missing:
        raise RuntimeError(f"Missing generators: {', '.join(missing)}. Train them first (stage alone_..., same SEED), or attach "
                           "the output of the session that trained them with Add Input")
    return [path if os.path.exists(path) else found[os.path.basename(path)] for path in generators]


def find_runs():
    # trained runs of this session and of earlier sessions attached as input
    runs = {}
    here = sorted(glob.glob(os.path.join(OUT, "*", "checkpoints", "rp_model.pt")))
    attached = sorted(glob.glob(os.path.join(INPUTS, "**", "checkpoints", "rp_model.pt"), recursive = True))
    for rp_path in here + attached:
        run_path = os.path.dirname(os.path.dirname(rp_path))
        name = os.path.basename(run_path)
        if "__" in name:
            # a probe of an attached session (<run>__<probe>, with a link to the run's checkpoints), not a run
            continue
        # a run on averaged generators has no generator of its own
        complete = os.path.exists(os.path.join(run_path, "checkpoints", "bb_model.pt")) or "--generators" in training_options(run_path)
        if complete and "control_random" not in name and "smoke" not in name:
            runs.setdefault(name, run_path)
    return runs


def probe_table():
    # one line per run and setting
    rows = []
    for result_path in sorted(glob.glob(os.path.join(OUT, "probe", "*", "results.json"))):
        with open(result_path) as f:
            results = json.load(f)
        micro, selected = results["rationales"]["micro"], results["selection"]
        rows.append((os.path.basename(os.path.dirname(result_path)), 100 * results["accuracy"], 100 * micro["prec"], 100 * micro["rec"],
                     100 * micro["F1"], 100 * results["micro_iou"]["0.1"]["f1"], 100 * results["reference"]["random"]["F1"],
                     selected["trivial_word_share"], selected["mean_span_length"]))
    print(f"{'run__setting':40s} {'Acc':>5s} {'P':>5s} {'R':>5s} {'F1':>5s} {'IOU':>5s} {'floor':>5s} {'stopw':>5s} {'span':>5s}")
    for row in rows:
        print(f"{row[0]:40s} " + " ".join(f"{value:5.1f}" for value in row[1:7]) + f" {row[7]:5.2f} {row[8]:5.1f}")


def ce_generator_options(run_path):
    # the evaluation must build the generator the run was trained with
    config_path = os.path.join(run_path, "config.json")
    if not os.path.exists(config_path):
        return []
    with open(config_path) as f:
        config = json.load(f)
    if config.get("generator", "joint") == "pairwise":
        options = ["--generator", "pairwise", "--pair_max_length", config.get("pair_max_length", 128)]
        if config.get("freeze_encoder_bb"):
            options.append("--freeze_encoder_bb")
        for key in ["pair_encoder", "pair_revision", "pair_scorer"]:
            if config.get(key) is not None:
                options += [f"--{key}", config[key]]
        return options
    if config.get("document_attention"):
        return ["--document_attention"]
    return []


def ce_probes(run_path):
    # evaluation-only settings of a finished run: random selection for every run. A frozen
    # relevance encoder is still the public model, so its own score can rank the sentences too:
    # what training the ranking added
    probes = {"random": ["--random_selection"]}
    config_path = os.path.join(run_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
        if config.get("pair_encoder") and config.get("freeze_encoder_bb") and config.get("pair_scorer") == "trained":
            probes["relevance"] = ["--pair_scorer", "relevance"]
    return probes


def stage_restore():
    # first stage of a session that continues an earlier one: copies that session's
    # runs of this DATASET and SEED (finished or paused), its query-only model and its
    # logs from the attached output (Add Input) into runs/, where the stages find them
    ce_only("restore")
    wanted = lambda name: (name.startswith(f"{DATASET}_") and name.endswith(f"_seed{SEED}") and "smoke" not in name) \
        or name == f"{DATASET}_query_only"
    found = {}
    for runs_dir in sorted(glob.glob(os.path.join(INPUTS, "**", "runs"), recursive = True)):
        for path in sorted(glob.glob(os.path.join(runs_dir, "*"))):
            name = os.path.basename(path)
            if wanted(name) and os.path.isdir(path):
                found.setdefault(name, []).append(path)
    if not found:
        raise RuntimeError(f"No {DATASET} seed-{SEED} runs under {INPUTS}: attach the output of the earlier session with Add Input")
    if all(name == f"{DATASET}_query_only" for name in found):
        print(f"Note: only the query-only model was found under {INPUTS}, no seed-{SEED} run: the runs start from the beginning")
    twice = {name: paths for name, paths in found.items() if len(paths) > 1}
    if twice:
        raise RuntimeError("Attach the output of only the latest session; found more than one copy of " + ", ".join(twice))
    for name, (path, ) in sorted(found.items()):
        target = os.path.join(OUT, name)
        if os.path.exists(target):
            print(f"== {name} is already in {OUT}, not copied")
            continue
        state = "finished" if os.path.exists(os.path.join(path, "results.json")) else \
            "paused" if os.path.exists(os.path.join(path, "checkpoints", "resume.pt")) else \
            "trained, to be evaluated" if ce_training_done(path) else "copied"
        print(f"== restore {name} ({state}) from {path}", flush = True)
        shutil.copytree(path, target, symlinks = True)
        if state == "copied" and name != f"{DATASET}_query_only":
            print(f"   Note: {name} has neither results.json nor resume.pt; its training starts again from the beginning")
            shutil.rmtree(target)
    # probes of runs finished earlier (without their link to the checkpoints), so they are not run again
    for path in sorted(glob.glob(os.path.join(INPUTS, "**", "runs", "probe", "*", "results.json"), recursive = True)):
        probe_dir = os.path.dirname(path)
        target = os.path.join(OUT, "probe", os.path.basename(probe_dir))
        if wanted(os.path.basename(probe_dir).split("__")[0]) and not os.path.exists(target):
            shutil.copytree(probe_dir, target, ignore = shutil.ignore_patterns("checkpoints"))
    # earlier logs, so that the logs of a run stay complete
    for log in glob.glob(os.path.join(INPUTS, "**", "runs", "logs", "*.log"), recursive = True):
        os.makedirs(os.path.join(OUT, "logs"), exist_ok = True)
        target = os.path.join(OUT, "logs", os.path.basename(log))
        if not os.path.exists(target):
            shutil.copy(log, target)


def ce_probe():
    # evaluation-only controls (ce_probes) for every run of this dataset; needs
    # the checkpoints, so it runs in the session that trained the models
    runs = {name: path for name, path in find_runs().items() if name.startswith(DATASET + "_") and "smoke" not in name}
    # a paused run has checkpoints but is not finished: it is probed in the session that finishes it
    unfinished = sorted(name for name, path in runs.items() if not os.path.exists(os.path.join(path, "results.json")))
    for name in unfinished:
        print(f"== {name} is not finished yet, not probed in this session")
        del runs[name]
    if len(runs) == 0:
        if unfinished:
            return
        raise RuntimeError(f"No trained {DATASET} runs in {OUT}")
    rows = []
    for name, run_path in sorted(runs.items()):
        for probe, options in ce_probes(run_path).items():
            target = os.path.join(OUT, "probe", f"{name}__{probe}")
            if not os.path.exists(os.path.join(target, "results.json")):
                os.makedirs(target, exist_ok = True)
                link = os.path.join(target, "checkpoints")
                if not os.path.lexists(link):
                    os.symlink(os.path.join(run_path, "checkpoints"), link)
                python("run_ce.py", "--evaluate", *ce_common(), *ce_generator_options(run_path), "--save_path", target, *options)
        for result_path in [os.path.join(run_path, "results.json")] + sorted(glob.glob(os.path.join(OUT, "probe", f"{name}__*", "results.json"))):
            if not os.path.exists(result_path):
                continue
            with open(result_path) as f:
                results = json.load(f)
            micro = results["rationales"]["micro"]
            rows.append((os.path.basename(os.path.dirname(result_path)), 100 * results["accuracy"], 100 * micro["prec"],
                         100 * micro["rec"], 100 * micro["F1"], 100 * results.get("majority_class_share", float("nan"))))
    print(f"{'run__setting':45s} {'Acc':>5s} {'P':>5s} {'R':>5s} {'F1':>5s} {'1cls%':>5s}")
    for row in rows:
        print(f"{row[0]:45s} " + " ".join(f"{value:5.1f}" for value in row[1:]))


def on_all_gpus(jobs, log_name, within_session = False):
    # runs jobs, (name, function) each, one per GPU at a time, or on the GPU of this thread if it
    # belongs to a parallel run. Returns the names of those that failed and, if within_session, of
    # those that were not started because the session would probably end before they finish
    jobs, errors, longest, lock = list(jobs), [], [0], threading.Lock()
    devices = [_parallel.device] if getattr(_parallel, "device", None) else get_devices() or [None]
    outer_log, window_size = getattr(_parallel, "log", None), getattr(_parallel, "window", None)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok = True)

    def work(device):
        _parallel.device, _parallel.window = device, window_size
        with open(os.path.join(OUT, "logs", f"{log_name}_{device or 'default'}.log".replace(":", "")), "a") as log:
            _parallel.log = log
            while True:
                with lock:
                    if len(jobs) == 0:
                        return
                    if within_session and time.time() - SESSION_START + 1.1*longest[0] > (SESSION_HOURS - EVAL_RESERVE_HOURS)*3600:
                        return
                    name, job = jobs.pop(0)
                start = time.time()
                try:
                    job()
                    state = "done"
                except Exception as error:
                    errors.append(name)
                    state = f"FAILED: {error}"
                longest[0] = max(longest[0], time.time() - start)
                print(f"== {name} {state} ({(time.time() - start)/60:.0f} min)", file = outer_log or sys.stdout, flush = True)

    print(f"{len(jobs)} jobs on {len(devices)} device(s)", file = outer_log or sys.stdout, flush = True)
    threads = [threading.Thread(target = work, args = (device,)) for device in devices]
    for thread in threads:
        thread.start()
        # do not download a pretrained model twice at the same moment
        if within_session and len(threads) > 1:
            thread.join(timeout = 20)
    for thread in threads:
        thread.join()
    return errors, [name for name, _ in jobs]


def evaluate_all(jobs, evaluate):
    # evaluations of finished runs, (run, its folder, setting, options) each, spread over all GPUs;
    # evaluate(folder of the run, folder of the results, options) runs one of them
    def job(name, run_path, setting, options):
        target = os.path.join(OUT, "probe", f"{name}__{setting}")
        os.makedirs(target, exist_ok = True)
        # the models stay where they are
        link = os.path.join(target, "checkpoints")
        if not os.path.lexists(link):
            os.symlink(os.path.join(run_path, "checkpoints"), link)
        evaluate(run_path, target, options)

    todo = [entry for entry in jobs if not os.path.exists(os.path.join(OUT, "probe", f"{entry[0]}__{entry[2]}", "results.json"))]
    return on_all_gpus([(f"{entry[0]}__{entry[2]}", lambda entry = entry: job(*entry)) for entry in todo], "probe")[0]


def evaluate_words(run_path, target, options):
    python("run_words.py", "--evaluate", "--data_path", data_path(), "--batch_size", BATCH, "--seed", SEED,
           *device_args(), *training_options(run_path), "--save_path", target, *options)


def runs_of_dataset():
    others = tuple(f"{dataset}_" for dataset in list(CE) + ["hatexplain", "yelp"] + list(HOTEL))
    return {name: path for name, path in find_runs().items() if (of_dataset(name) if is_ce() or is_prepared() else not name.startswith(others))}


def stage_attention():
    # saves the attention of finished runs without training anything. Each of them should
    # reproduce the F1 of its original evaluation; those that do not are reported at the end
    if is_ce():
        evaluate = lambda run_path, target, options: python("run_ce.py", "--evaluate", *ce_common(), *ce_generator_options(run_path), "--save_path", target, *options)
    elif is_prepared():
        evaluate = evaluate_words
    else:
        raise RuntimeError("Stage 'attention' is for MultiRC, FEVER, HateXplain, Hotel and Yelp; the USR probes save the attention")
    runs = {name: path for name, path in runs_of_dataset().items() if os.path.exists(os.path.join(path, "results.json"))}
    if len(runs) == 0:
        raise RuntimeError(f"No finished {DATASET} runs in {OUT} or under {INPUTS}. Attach the output of earlier sessions with Add Input")
    print(f"{len(runs)} runs: {', '.join(sorted(runs))}")
    failed = evaluate_all([(name, path, "attention", ["--save_attention"]) for name, path in sorted(runs.items())], evaluate)
    PROBLEMS.extend(f"{name} failed, see runs/logs" for name in failed)
    print(f"{'run':45s} {'F1':>5s} {'again':>5s}")
    for name, path in sorted(runs.items()):
        scores = []
        for folder in (path, os.path.join(OUT, "probe", f"{name}__attention")):
            if os.path.exists(os.path.join(folder, "results.json")):
                with open(os.path.join(folder, "results.json")) as f:
                    scores.append(100*json.load(f)["rationales"]["micro"]["F1"])
        differs = len(scores) == 2 and abs(scores[0] - scores[1]) > 0.1
        if differs:
            PROBLEMS.append(f"{name} does not reproduce its F1: {scores[0]:.1f} before, {scores[1]:.1f} now")
        print(f"{name:45s} " + " ".join(f"{score:5.1f}" for score in scores) + ("  DIFFERENT" if differs else ""))


def stage_probe():
    if is_ce():
        return ce_probe()
    if is_prepared():
        probes = token_settings()["probes"]
    else:
        probes = {probe: options for probe, options in PROBES.items() if USR_PROBES is None or probe in USR_PROBES}
    runs = runs_of_dataset()
    if len(runs) == 0:
        raise RuntimeError(f"No trained runs in {OUT} or under {INPUTS}. Attach the output of an earlier session with Add Input")
    # attached runs only if this session has none of its own: they may be there to be averaged
    runs = {name: path for name, path in runs.items() if path.startswith(OUT)} or runs
    print(f"Runs: {', '.join(sorted(runs))}")
    errors = evaluate_all([(name, run_path, probe, options) for name, run_path in sorted(runs.items()) for probe, options in probes.items()], evaluate_words)
    probe_table()
    if errors:
        raise RuntimeError(f"Failed: {', '.join(errors)}")


def stage_table():
    not_for_ce("table")
    # every group of finished runs that differ in their seed only
    groups = {}
    for result_path in sorted(glob.glob(os.path.join(OUT, "*_seed*", "results.json"))):
        name = os.path.basename(os.path.dirname(result_path))
        if "alone_" in name:
            # no rationale-based predictor, so no accuracy
            continue
        groups.setdefault(name[:name.rindex("_seed")], os.path.join(OUT, name[:name.rindex("_seed")] + "_seed*"))
    if len(groups) == 0:
        raise RuntimeError(f"No finished runs in {OUT}")
    # significance tests need the fixed NI runs as the baseline
    baseline = ["--baseline", "ni"] if "ni" in groups else []
    python("aggregate_results.py", *baseline, "--runs", *[f"{name}={pattern}" for name, pattern in groups.items()])


def stage_pack():
    archive_path = os.path.join(os.path.dirname(OUT), "results.tar.gz")
    with tarfile.open(archive_path, "w:gz") as archive:
        for name in ["results.json", "per_example.json", "config.json", "metrics.json", "attention.npz", "snapshots.npz", "answers.json", "ratings.npz"]:
            for path in sorted(glob.glob(os.path.join(OUT, "**", name), recursive = True)):
                archive.add(path, arcname = os.path.relpath(path, OUT))
    print(f"Results saved to ==> {archive_path}")


def get_devices():
    if DEVICES is not None:
        return list(DEVICES)
    if not shutil.which("nvidia-smi"):
        return []
    listing = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output = True, text = True)
    return [f"cuda:{index}" for index in listing.stdout.split()]


def log_lines(log_path):
    # progress bars rewrite their line with \r, keep every version as a line
    with open(log_path, "r", errors = "replace") as log:
        return [line.strip() for line in log.read().replace("\r", "\n").split("\n") if line.strip()]


def run_parallel(*stages):
    # runs every stage at the same time, each on its own GPU
    not_parallel = [stage for stage in stages if split_stage(stage)[0] not in PARALLEL_STAGES]
    if not_parallel:
        raise ValueError(f"Cannot run in parallel: {', '.join(not_parallel)}. Parallel stages: {', '.join(PARALLEL_STAGES)}")
    if len(set(stages)) != len(stages):
        raise ValueError("A stage can only be given once")
    devices = get_devices()
    if len(stages) > len(devices):
        raise RuntimeError(f"{len(stages)} stages need {len(stages)} GPUs, found {len(devices)}")
    clone()
    os.makedirs(os.path.join(OUT, "logs"), exist_ok = True)
    errors = {}

    def work(stage, device, log_path):
        _parallel.device = device
        name, _parallel.window, _parallel.seed = split_stage(stage)
        with open(log_path, "a") as log:
            _parallel.log = log
            try:
                globals()[f"stage_{name}"]()
            except Exception as error:
                errors[stage] = error
                print(f"FAILED: {error}", file = log, flush = True)

    jobs = []
    for stage, device in zip(stages, devices):
        log_path = os.path.join(OUT, "logs", (f"{DATASET}_" if is_ce() or is_prepared() else "") + stage.replace("@", "_") + ("" if split_stage(stage)[2] else f"_seed{SEED}") + ".log")
        print(f"==== {stage} on {device}, log: {log_path}", flush = True)
        thread = threading.Thread(target = work, args = (stage, device, log_path))
        thread.start()
        jobs.append((stage, thread, log_path))
        # do not download the pretrained model twice at the same moment
        if len(jobs) < len(stages):
            thread.join(timeout = 20)

    start = time.time()
    while any(thread.is_alive() for _, thread, _ in jobs):
        deadline = time.time() + STATUS_EVERY
        while time.time() < deadline and any(thread.is_alive() for _, thread, _ in jobs):
            time.sleep(1)
        for stage, thread, log_path in jobs:
            if thread.is_alive():
                lines = log_lines(log_path)
                print(f"[{(time.time() - start)/60:5.0f} min] {stage}: {lines[-1][-150:] if lines else 'starting'}", flush = True)

    for stage, _, log_path in jobs:
        print(f"==== {stage}: {'FAILED' if stage in errors else 'done'}, end of {log_path}", flush = True)
        # without the progress bars
        lines = [line for line in log_lines(log_path) if "it/s]" not in line and "s/it]" not in line]
        print("\n".join(lines[-80:]), flush = True)
    if errors:
        raise RuntimeError(f"Failed: {', '.join(errors)}")


def attach():
    # attaches the outputs in ATTACH under INPUTS, where the stages look for earlier runs
    for handle in ATTACH:
        if handle in ATTACHED:
            continue
        import kagglehub
        path = kagglehub.notebook_output_download(handle)
        same = [other for other, other_path in ATTACHED.items() if other_path == path]
        if same:
            raise RuntimeError(f"Kaggle put {handle} at the same place as {same[0]} ({path}), so only one of them can be used. "
                               "Attach one version per session, or make a dataset of each output (New Dataset on its Output tab) and add those")
        if not path.startswith(INPUTS):
            raise RuntimeError(f"{handle} is at {path}, not under {INPUTS}")
        ATTACHED[handle] = path
        print(f"Attached {handle} at {path}")


def run(*stages):
    # a list of stages inside the list is run in parallel
    unknown = [stage for item in stages for stage in (item if isinstance(item, (list, tuple)) else [item])
               if f"stage_{split_stage(stage)[0]}" not in globals()]
    if unknown:
        raise ValueError(f"Unknown stage: {', '.join(unknown)}")
    clone()
    attach()
    for stage in stages:
        if isinstance(stage, (list, tuple)):
            run_parallel(*stage)
        else:
            print(f"==== {stage}", flush = True)
            name, _parallel.window, _parallel.seed = split_stage(stage)
            try:
                globals()[f"stage_{name}"]()
            finally:
                _parallel.window = _parallel.seed = None
    if PROBLEMS:
        print(f"\n==== {len(PROBLEMS)} PROBLEM(S), send me this list:")
        for problem in PROBLEMS:
            print(f"     {problem}")
    if PAUSED_RUNS:
        print("\n==== NOT FINISHED, paused for the next session: " + ", ".join(sorted(set(PAUSED_RUNS))))
        print("     Next version: attach this version's output (Add Input), put \"restore\" first in STAGES")
        print("     (after \"setup\") and keep the rest as it is. results.tar.gz of this session is incomplete")
    elif NOT_STARTED:
        print("\n==== NOT FINISHED, no time left in this session for: " + ", ".join(sorted(set(NOT_STARTED))))
        print("     Next version: attach this version's output (Add Input) and run the same STAGES again")
    elif any(stage == "restore" for stage in stages):
        print("\n==== All runs of this session are finished: results.tar.gz holds the complete results")


if __name__ == "__main__":
    # as a script: python kaggle_run.py setup smoke
    # in a notebook cell the arguments belong to the kernel and are ignored
    arguments = [] if "ipykernel" in sys.modules else sys.argv[1:]
    run(*(arguments or STAGES))
