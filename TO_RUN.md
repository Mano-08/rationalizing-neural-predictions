# Runs to do: MultiRC and FEVER

The paper evaluates only on USR Movie Review. Storek et al. (2023) also report
BERT-A2R and BERT-A2R+NI on **MultiRC** and **FEVER** (ERASER, sentence-level
rationales; their Table 2), and our Limitations names both as open. This file
lists the runs that add them, with the same models, seeds and protocol as the
USR runs in the paper.

## Round 6 (planned 2026-12-25, changed on 2026-12-26): half the evidence is enough

**New title and theme (2026-12-26):** "Half the Evidence Is Enough: Why Unsupervised Rationales Depend on
the Random Seed". The finished runs show what differs between seeds: 13 of our 21 fine-tuned USR models look
for the evidence of **one class only**, ten of them for praise and three for criticism. Chance decides which. If
such a model reads random words, it nearly always answers with the other class, so we can find these models
without human annotation. If every model counts only where it looks, the average of the five plain A2R models
rises from F1 27.1 to 35.0, and all 21 models together reach 38.5, our best result.

**New since then:** we can also *choose* which class a model looks for, by its starting values alone. Small test models did
this on the movie reviews and on seven other datasets, at nearly the same accuracy and the same training loss.

**What changed in this plan, and why.** No session of round 6 has run yet.

| Old | New | Why |
| --- | --- | --- |
| H1, D1 or S1 first | **C1, C2, C3 first** | The released code of the base paper computes the training loss differently from the formula in the paper: it applies the softmax twice. All our runs inherited this. Such a loss gives almost no correction for confident mistakes, and one-sided models make just such mistakes. So we have to know first whether A2R is also one-sided with the loss as published. If it is not, title and theme have to change |
| everything else fixed | everything else **waits for C1-C3** | they decide which of the two losses the other sessions should use |
| Step 1: a session of its own with `smoke_r6` | gone | C1 checks the new code itself in its first minutes (`smoke_loss`) |
| one seed per session | C1 trains seeds 1 and 2 **side by side** (`a2r_ce@s1`, `a2r_ce@s2`) | the first session already answers most of the question |

**Before the first session: commit, push to `ani` and paste the new `kaggle_run.py` into the notebook cell.**

### Run these now, in this order

`DATASET = "usr"`, `TRUNCATION = "left"`, `SEED = 1`, `BATCH = 16`, `ATTACH = []` in all three.
GPU T4 x2, Internet on, Save Version -> Save & Run All.

| # | STAGES | my estimate | save as |
| --- | --- | --- | --- |
| **C1** | `["setup", "smoke_loss", ["a2r_ce@s1", "a2r_ce@s2"], "probe", "pack"]` | 6-10 h (as v39, v41) | `results/results_v97` |
| **C2** | `["setup", ["a2r_ce@s3", "ni_ce@s1"], "probe", "pack"]` | 6-10 h | `results/results_v98` |
| **C3** | `["setup", ["ni_ce@s2", "ni_ce@s3"], "probe", "pack"]` | 6-10 h | `results/results_v99` |

- **Send me C1 as soon as you have it**, but start C2 without waiting for my answer: we need three seeds in any case.
- The three together need about 18-30 h, so they may use up this week's GPU hours. If not all fit, C3 can wait until January 2.
- `SEED` stays 1 in all three. The seed of a run is the number after `@s`.
- C1 begins with four very short test runs. If one of them fails, the session stops within the first minutes: send me the output.
- If a session ends with a list of `PROBLEM(S)` or with `NOT FINISHED`, send me that text. After `NOT FINISHED`,
  the next version attaches this one's output and runs the same `STAGES` again.

### Later sessions: do NOT start these yet

After C1-C3 I tell you which of them to run, and with which loss.

| # | DATASET | TRUNCATION | SEED | STAGES | ATTACH | my estimate | save as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | `"usr"` | `"left"` | 1 | `["setup", ["a2r_neg", "a2r_pos"], "probe", "pack"]` | - | 6-10 h (as v39, v41) | `results/results_v95` |
| Y1 | `"yelp"` | `"right"` | 1 | `["setup", ["a2r", "ni"], "probe", "attention", "pack"]` | - | 2.5-5 h | `results/results_v92` |
| Y2 | `"yelp"` | `"right"` | 2 | same as Y1 | - | 2.5-5 h | `results/results_v93` |
| Y3 | `"yelp"` | `"right"` | 3 | same as Y1 | - | 2.5-5 h | `results/results_v94` |
| S2 | `"usr"` | `"left"` | 2 | same as S1 | - | 6-10 h | `results/results_v96` |
| H1 | `"hotel_location"` | `"right"` | 1 | same as Y1 | - | 1.5-2.5 h | `results/results_v76` |
| H2 | `"hotel_location"` | `"right"` | 2 | same as Y1 | - | 1.5-2.5 h | `results/results_v77` |
| H3 | `"hotel_location"` | `"right"` | 3 | same as Y1 | - | 1.5-2.5 h | `results/results_v78` |
| W1 | `"usr"` | `"left"` | 1 | `["setup", ["student_sides_a2r", "student_sides_all"], ["single_student_sides_a2r@w5", "single_student_sides_all@w5"], "probe", "pack"]` | 14 versions, see below | 5-7 h | `results/results_v80` |
| Q0 | `"usr"` | `"left"` | 1 | `["setup", "smoke_llm"]` | - | 15 min | nothing to save |
| Q1 | `"usr"` | `"left"` | 1 | `["setup", "llm", "pack"]` | - | 2-4 h | `results/results_v81` |
| Q2 | `"multirc"` | `"right"` | 1 | same as Q1 | - | 2-4 h | `results/results_v82` |
| Q3 | `"fever"` | `"right"` | 1 | same as Q1 | - | 2-4 h | `results/results_v83` |

- `BATCH = 16` everywhere. GPU T4 x2, Internet on, Save Version -> Save & Run All.
- **Y1 and H1 are the first sessions with these data on Kaggle.** Their setup downloads the data and checks them. If one stops
  in the first minutes, send me the output before you start the next one.
- Q0-Q3 (a language model, Qwen3-8B, points to the evidence without training) need **GPU T4 x2**, because the model is
  split over both GPUs. One of the last lines of Q0 says how many seconds one review took. Up to 15 s is fine; if it is
  more, send me the output before Q1-Q3.
- The times are my estimates; for S1 and S2 they come from the plan of v39 and v41, which trained models of the same size.

**Before W1: are the old outputs still there? (no GPU, about 10 minutes)** W1 needs the models that earlier sessions
trained. The setting `ATTACH` attaches their versions:

```python
ATTACH = ["OWNER/NOTEBOOK/versions/8", "OWNER/NOTEBOOK/versions/9", ...]
STAGES = ["inputs"]
```

- `OWNER/NOTEBOOK` is the part of the notebook's address after `kaggle.com/code/`.
- The number is the one in the notebook's list of versions. It need not be the number of our `results_vNN`.
- List the 14 versions whose output you saved as **v8, v9, v10, v11, v12, v13, v14, v27, v28, v29, v39, v40, v41, v42**.
  Accelerator: None. Keep the list, W1 uses the same one. All other sessions have `ATTACH = []`.

Expected: 24 runs, all of them with their models. Send me the output if there are fewer, or if it says `NO MODELS`.

**Optional, only if GPU hours are left:**

| # | DATASET | TRUNCATION | SEED | STAGES | ATTACH | my estimate | save as |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U1 | `"usr"` | `"left"` | 1 | `["setup", "alone_mini", "student_mini", ["average_mini@w5", "single_student_mini@w5"], "probe", "pack"]` | - | 6-8 h | `results/results_v84` |
| D1 | `"usr"` | `"left"` | 4 | `["setup", ["dr", "vicinal"], "probe", "pack"]` | - | 5-10.5 h (as v27-v29) | `results/results_v79` |
| A1 | `"hatexplain"` | `"right"` | 1 | `["setup", "attention", "pack"]` | v64, v65, v66, v70, v71, v72 | under 1 h | `results/results_v85` |
| A2 | `"multirc"` | `"right"` | 1 | same as A1 | v15-v20, v33-v35, v67-v69 | 1.5 h | `results/results_v86` |
| A3 | `"fever"` | `"right"` | 1 | same as A1 | v21-v26, v36-v38, v73-v75 | 2 h | `results/results_v87` |
| D2 | `"usr"` | `"left"` | 5 | same as D1 | - | 5-10.5 h | `results/results_v88` |
| H4, H5 | `"hotel_location"` | `"right"` | 4, 5 | same as H1 | - | 1.5-2.5 h each | `results/results_v89`, `results/results_v90` |
| B1 | `"usr"` | `"left"` | 1 | `["setup", "alone_bert", "pack"]` | - | 6-12 h | `results/results_v91` |

The `attention` stage first prints how many runs it found: 18 for A1, 24 for A2, 21 for A3 and 2 in every Hotel and Yelp session.

### What decides (fixed 2026-12-26, before any of these runs)

A model is **one-sided** if it gives the same answer to more than 90% of the random selections. The **margin** is its F1 minus that
of random selections, for the reviews of one class.

| Sessions | The paper may say | only if |
| --- | --- | --- |
| C1-C3 | "one-sided models do not come from the released loss" (title and theme stay) | at least 2 of the 3 A2R models trained with the loss as published are one-sided |
| C1-C3 | nothing about one-sided models in general: title, abstract and claims change | none of the 3 is one-sided. If it is 1 of 3, seeds 4 and 5 follow, and at least 3 of 5 are needed |
| C2, C3 | "noise injection helps with the published loss too" | reported whatever it is: the mean F1 of the three NI models against that of the three A2R models |
| S1, S2 | "the side can be chosen" for the full-size method | in at least 3 of the 4 models, the margin of the chosen class is ahead by more than 10 points |
| S1, S2 | "the random words name a side that we know in advance" | they do so in at least 3 of the 4 models |
| S1, S2 | "at nearly the same accuracy" | the mean accuracy of the four is at most 2 points below that of the five plain A2R models (90.0) |
| S1, S2 | "two models with chosen sides are as good as five plain ones" | F1 of the two models of a seed, each where it looks, at least 34.0 on average (five plain models: 35.0) |
| Y1-Y3 | "one-sided models exist on a second dataset" | at least 1 of the 6 models is one-sided, and its margins differ by more than 10 points in the right direction. "Most plain models are": 2 of the 3 A2R models |
| Y1-Y3 | "the test names the right class" | every one-sided model has its larger margin on the class that the test names |
| Y1-Y3 | "noise injection makes more models look for both classes" there | the NI models look for more classes on average than the A2R models |
| H1-H3 | "noise injection helps only by making models look for both classes" | if at least 2 of the 3 plain models look for both classes there: the mean F1 of NI is less than 2 points above that of A2R |
| W1 | "a student of one-sided models looks for both classes" | its margin is at least 10 points on both classes, and its predictor passes the test |
| W1 | "one model keeps the repair" | F1 of the student of the five A2R models at least 34.0 (their weighted average: 35.0) |
| W1 | "one small model is more plausible than every single trained one" | F1 of the student of all 21 above 36.1, by a 95% interval |
| Q1-Q3 | the F1 of the language model | always, whatever it is: one run per dataset, and no other question tried afterwards |
| Q1 | "a language model without training is more plausible than every trained generator" | F1 above 38.5 (weighted average of all 21) |
| Q2, Q3 | "knowledge removes the bias towards early sentences" | F1 above BM25 (51.3 and 51.1), and above random (17.5 and 15.3) on the documents without early evidence |
| U1 | "five small generators are as plausible as the frozen generator with phrases" | mean F1 of the five at least 34.2 |
| U1 | "one student can take the place of five generators" | its F1 is at most 1 point below the average of the five and above their mean |
| D1 (D2) | "the test holds for models that we had not seen" | from the answers to random words alone, I predict F1 (one-sided 20-29.5, two-sided 28-36.5) and the class with the larger margin; both new models have to fit |
| A1-A3 | "the gain from averaging is predictable without annotation" on that dataset | the predicted F1 of the average of two seeds is within 2 points for at least 3 of 4 methods |
| B1 | "the predictor is needed for one-sidedness" | at most 1 of the 5 BERT generators trained alone has margins that differ by more than 10 points; "not needed" from 3 |

## Round 5 (planned 2026-12-24; done, v67-v75): a selector that already knows relevance; HateXplain trained to convergence

| # | Experiment | Stages | What it tests |
| --- | --- | --- | --- |
| 1 | MultiRC, FEVER: the generator of `frozen_x` with a public relevance model as its encoder instead of BERT (`cross-encoder/ms-marco-MiniLM-L6-v2`, trained on MS MARCO web search, not on MultiRC or FEVER) | `rel_frozen`: encoder frozen. `rel_tuned`: the same, encoder fine-tuned. `rel_untrained`: sentences ranked by the model's own score, the ranking is never trained | whether a selector that knows relevance finds the evidence, and whether it must be frozen to keep that knowledge |
| 2 | HateXplain: the frozen generator with learning rate 1e-3 instead of 2e-5 | `frozen_lr`, `frozen_lr@w3` | FG and FG+PS trained to convergence |

**Why experiment 1.** On MultiRC and FEVER, no trained generator of the paper beats BM25. In a pilot
on 2,000 validation documents (F1, MultiRC / FEVER), the first 20% of the sentences gave 25.1 / 39.0,
BM25 52.6 / 50.9, the relevance model's own score 55.1 / 55.3, and the frozen generator on top of it
54-55 / 57-58 in every seed. The pilot did not include `rel_tuned`, which decides the claim: if it
falls clearly below `rel_frozen`, freezing protects what the encoder knows; if both are equal, the
encoder matters and freezing does not. "Clearly", fixed before any run: lower test F1 in all three
seeds, each time with a 95% interval (paired bootstrap, as in the paper) that excludes zero. The two
datasets are judged separately. The relevance labels of MS MARCO are extra supervision that the
other models do not have, so the paper has to say so and report the untrained score next to the
trained one.

**Why experiment 2.** At 2e-5 the frozen generator needs about 20,000 updates, but its runs stopped
after 4,718-8,088 because the predictor had stopped improving (results_v64-v66). At 1e-3 it converges
within 750-1,500 updates. The rate was chosen by the loss on held-out training posts. The pilot also
measured F1 on the test posts: about 39 at either rate once converged, against 34.0 for FG in the paper.

Settings, fixed before any run: the two linear layers of the generator learn at 1e-3 in all `rel_*`
stages, the encoder of `rel_tuned` at 2e-5 like every other fine-tuned encoder, and everything else is
as in `frozen_x`. `rel_frozen` and `rel_tuned` therefore differ in freezing only. HateXplain is as in
H4-H6 except for the learning rate. The `probe` stage also evaluates every `rel_frozen` run with the
model's own score (`..__relevance`), so FEVER needs no `rel_untrained` run.

**Before the first session: commit, push to `ani` and paste the new `kaggle_run.py` into the notebook cell.**

### Session 0d: check (under 1 hour, first)

Main cell: `STAGES = ["setup", "smoke_r5"]`, `SEED = 1`, `BATCH = 16`, `DATASET = "multirc"`,
`TRUNCATION = "right"`. Then two more cells:

```python
DATASET = "fever"; run("setup", "smoke_r5")
DATASET = "hatexplain"; run("setup", "smoke_r5")
```

Expected: all 8 smoke runs (3 + 3 + 2) end with test metrics and no error. **Delete the two extra
cells afterwards.** Nothing to download.

### Sessions (after 0d, in this order)

**Changed on 2026-12-24** (the first version said "in any order"): `rel_tuned` has never run at full
size, and FEVER takes up to 33 hours, so one MultiRC session comes first.

1. In 0d, check that `smoke_multirc_rel_tuned` and `smoke_fever_rel_tuned` end with test metrics.
2. Run M3 seed 1 (v67). H7-H9 (v70-v72) can run at the same time.
3. When `multirc_rel_tuned_seed1` has finished normally, start M3 seeds 2-3 (v68, v69) and F5 (v73-v75).

`BATCH = 16`, `TRUNCATION = "right"` everywhere. GPU T4 x2, Internet on, Save Version -> Save & Run All.

| # | DATASET | SEED | STAGES | est. time | save as |
| --- | --- | --- | --- | --- | --- |
| M3 | `"multirc"` | 1 | `["setup", ["rel_frozen", "rel_tuned"], "rel_untrained", "probe", "pack"]` | 3-5 h | `results/results_v67` |
| M3 | `"multirc"` | 2 | same as above | 3-5 h | `results/results_v68` |
| M3 | `"multirc"` | 3 | same as above | 3-5 h | `results/results_v69` |
| H7 | `"hatexplain"` | 1 | `["setup", ["frozen_lr", "frozen_lr@w3"], "probe", "pack"]` | under 1 h | `results/results_v70` |
| H8 | `"hatexplain"` | 2 | same as H7 | under 1 h | `results/results_v71` |
| H9 | `"hatexplain"` | 3 | same as H7 | under 1 h | `results/results_v72` |
| F5 | `"fever"` | 1 | `["setup", ["rel_frozen", "rel_tuned"], "probe", "pack"]` | up to 11 h | `results/results_v73` |
| F5 | `"fever"` | 2 | same as above | up to 11 h | `results/results_v74` |
| F5 | `"fever"` | 3 | same as above | up to 11 h | `results/results_v75` |

All nine are needed. If an F5 session ends with
`NOT FINISHED, paused for the next session`, continue it as described below (attach the output, put
`"restore"` after `"setup"`, keep the rest).

Times: `frozen_x` took 1.4-1.6 h per MultiRC run and 8.0-8.7 h per FEVER run. `rel_tuned` has not been
timed; its training stops after 9.5 h at the latest.

## FEVER sessions longer than 12 hours (2026-12-21): v50, v56, v60, v61, v62

Kaggle stops every session after 12 hours. Since 2026-12-21 a MultiRC/FEVER training run pauses
10 hours after the start of the cell (`SESSION_HOURS - EVAL_RESERVE_HOURS` in `kaggle_run.py`).
It saves its whole state to `runs/<run>/checkpoints/resume.pt`: both models, both optimizers,
the position in the epoch, the best losses, patience and the random states. The session then
ends normally, so Kaggle keeps its output. The next version continues exactly where it stopped:
a run paused and resumed five times on the Mac gave the same losses and `results.json` as one
uninterrupted run. `TIME_LIMIT_HOURS = 9.5` counts the training time of all parts together, so the
protocol is the same as for seeds 1 and 2.

Each session is now done in parts, all in the same notebook with the same DATASET, TRUNCATION and
SEED:

| # | DATASET | SEED | STAGES of part 1 | STAGES of part 2, 3, ... | save as |
| --- | --- | --- | --- | --- | --- |
| F3 | `"fever"` | 1 | `["setup", "query_only", ["a2r_dm_poe", "frozen_x_poe"], "probe", "pack"]` | `["setup", "restore", "query_only", ["a2r_dm_poe", "frozen_x_poe"], "probe", "pack"]` | `results/results_v50` |
| F3 | `"fever"` | 2 | same as above | same as above | `results/results_v56` |
| F1 | `"fever"` | 3 | `["setup", ["a2r_dm", "ni_dm"], "probe", "pack"]` | `["setup", "restore", ["a2r_dm", "ni_dm"], "probe", "pack"]` | `results/results_v60` |
| F2 | `"fever"` | 3 | `["setup", ["released_dm", "frozen_dm"], "probe", "pack"]` | `["setup", "restore", ["released_dm", "frozen_dm"], "probe", "pack"]` | `results/results_v61` |
| F3 | `"fever"` | 3 | as F3 seed 1 | as F3 seed 1 | `results/results_v62` |

1. **Part 1:** run the session as before (Save Version -> Save & Run All). It ends after about
   10-10.5 hours. If a run had to pause, the end of the output says
   `NOT FINISHED, paused for the next session: ...`.
   If it does not, the session is complete: save its `results.tar.gz` as before.
2. **Part 2:** in the same notebook, Add Input -> Your Work -> this notebook -> the version of
   part 1 (its output). If the notebook does not list itself, use Copy & Edit and attach the
   original's output to the copy. Attach only the latest part: `restore` stops if it finds two
   copies of a run. Then set the STAGES of part 2 and Save & Run All. `restore` copies the runs of
   this DATASET and SEED, the query-only model, the probes and the logs into `runs/`:
   - paused runs continue from `resume.pt`;
   - runs trained but not evaluated are only evaluated;
   - finished runs are skipped.
3. Repeat part 2, attaching the newest part each time, until the output ends with
   `All runs of this session are finished: results.tar.gz holds the complete results`.
   Two parts should be enough in every case.
4. Download `results.tar.gz` of the **last** part only and save it as `results/results_vNN`. It
   holds every run of the session: results, probes, the full `metrics.json` of all parts and the
   config. The archives of earlier parts are incomplete; do not save them as `results_vNN`.

The output of a part with paused runs is about 7-8 GB (`resume.pt` is about 2.6 GB per fine-tuned
run; Kaggle allows 20 GB). `resume.pt` is deleted once its run is evaluated.

**Sessions that are still running now** were started with the old code and have no `resume.pt`.
Kaggle stops them at 12 hours. Then open each version's Output tab:
- If it has a `runs/` folder, use it as part 1: attach it and run part 2. Runs that reached the
  9.5-hour limit are only evaluated, the FEVER query-only model is reused, and runs stopped in
  the middle of training start again.
- If there is no output, start again from part 1.

## Round 4 (planned 2026-11-26; CANCELLED on 2026-12-25): Hotel Reviews

**Do not run the sessions below.** They were to show whether freezing helps on a second dataset of long
reviews. The paper no longer makes this claim. Round 6 has its own, shorter Hotel sessions (H1-H5, 2026-12-26),
and `results_v76` and up belong to round 6. The text below is kept for the record.

**Changed on 2026-12-24:** round 5 comes first, because it decides what the paper can claim on
MultiRC and FEVER. It takes the numbers v67-v75, so the Hotel sessions move from v67-v84 to
v76-v93; nothing else in them has changed. Do not start them before I have checked H7-H9: Location
has only about 890 updates per epoch, so `frozen` may stop before it has converged, as it did on
HateXplain, and may have to become `frozen_lr`.

A second dataset of long reviews, after HateXplain (short posts) showed no label
encoding: does freezing help where the label is spread over a long text, as on USR?
Hotel Reviews (Wang et al., 2010) with the human rationales of Bao et al. (2018) is
one of the two benchmarks of FR, MGR, DR and VER (VER, TACL 2025, Table 1 reports
RNP, NIR (noise injection), A2I and VER at a selection rate of about 15%). One
dataset per aspect: Location, Service, Cleanliness, each with 200 test reviews whose
aspect text people marked (8.5%, 11.3% and 8.8% of the words, spans of 7.5-10.7 words).

**The standard split contains its test reviews in the training set:** all 200
(Location, Service) and 199 of 199 (Cleanliness) test reviews are training reviews
(242, 292 and 258 copies in all), and 9-11 are also validation reviews. This likely
explains the 97% test accuracy reported for every model. We therefore run a **clean split**
(`hotel_location`, `hotel_service`, `hotel_cleanliness`): the test reviews are removed
from training and validation, and validation reviews that also occur in training are
dropped. For comparison with the published numbers, Location also runs on the
**standard split** (`hotel_location_std`). Prepared by
`data_preprocessing/hotel/prepare_dataset.py` from the archive of Bao et al.
(checked by its SHA-256 in `kaggle_run.py`):

| DATASET | training | validation | test |
| --- | --- | --- | --- |
| `hotel_location` | 14,230 | 1,479 | 200 |
| `hotel_service` | 101,192 | 9,628 | 200 |
| `hotel_cleanliness` | 149,840 | 14,239 | 199 (one review whose marks do not match its tokens is dropped) |
| `hotel_location_std` | 14,472 | 1,812 | 200 |

Settings, fixed before any run: selection rate 15% (as in VER's table), phrase window
5 (as on USR; there are no training rationales to set it from), at most 30 epochs with
patience 2 (as HateXplain H4-H6), the 9.5 h time limit, special tokens never selected,
NI at p = 0.2, batch 16, seeds 1-3. Models: A2R, +NI, FG and FG+PS (`frozen@w5`).
Probes: random selection, single tokens (`w1`: FG for the `frozen@w5` model) and
phrases (`w5`: +PS for the other models). Tested on the Mac (tiny BERT, real data):
all four datasets are prepared with the sizes above, the four models and three probes
run, the selection is exactly 15% of the wordpieces with no special tokens, the window
gives spans of about 3.9 words, and a corrupted archive is refused.

**Paste the new `kaggle_run.py` before these sessions.** `TRUNCATION` does not apply.

### Wave A: Location (clean and standard split)

| # | DATASET | SEED | STAGES | est. time | save as |
| --- | --- | --- | --- | --- | --- |
| L1 | `"hotel_location"` | 1 | `["setup", ["a2r", "ni"], ["frozen", "frozen@w5"], "probe", "pack"]` | 4-8 h | `results/results_v76` |
| L2 | `"hotel_location"` | 2 | same as L1 | 4-8 h | `results/results_v77` |
| L3 | `"hotel_location"` | 3 | same as L1 | 4-8 h | `results/results_v78` |
| L4 | `"hotel_location_std"` | 1 | same as L1 | 4-8 h | `results/results_v79` |
| L5 | `"hotel_location_std"` | 2 | same as L1 | 4-8 h | `results/results_v80` |
| L6 | `"hotel_location_std"` | 3 | same as L1 | 4-8 h | `results/results_v81` |

### Wave B (after I have checked wave A): Service and Cleanliness, clean split

Their training sets are 7-10 times larger, so the fine-tuned and the frozen models
run in separate sessions (each pair takes up to the 9.5 h limit):

| SEED | Service, `["setup", ["a2r", "ni"], "probe", "pack"]` | Service, `["setup", ["frozen", "frozen@w5"], "probe", "pack"]` | Cleanliness, `["setup", ["a2r", "ni"], "probe", "pack"]` | Cleanliness, `["setup", ["frozen", "frozen@w5"], "probe", "pack"]` |
| --- | --- | --- | --- | --- |
| 1 | `results_v82` | `results_v85` | `results_v88` | `results_v91` |
| 2 | `results_v83` | `results_v86` | `results_v89` | `results_v92` |
| 3 | `results_v84` | `results_v87` | `results_v90` | `results_v93` |

`DATASET = "hotel_service"` or `"hotel_cleanliness"`; about 10 h each. In
Cleanliness, the fine-tuned runs will probably reach the time limit after 2 epochs (as
on FEVER). About 300 GPU hours for both waves.

## Round 3 (planned 2026-11-25): experiments 1, 2, 3 and 5

Round 2 (results_v27-v38) is done and in the paper. Round 3 was chosen after a
second literature review; every setting below was fixed before any run.

| # | Experiment | Stages | What it tests |
| --- | --- | --- | --- |
| 1 | The joint generator attends to document tokens only (`--document_attention`). In the released code, its attention also covers the query, [SEP] and padding, so on FEVER it can meet its loss by attending to the claim | MultiRC, FEVER: `a2r_dm`, `ni_dm`, `released_dm`, `frozen_dm` | whether this design of the released code is why every trained model is far below BM25 |
| 2 | Product of experts with a query-only BERT: the generator is trained on what the selected evidence adds to the query (`--poe_probs`) | MultiRC, FEVER: `query_only`, then `a2r_dm_poe`, `frozen_dm_poe`, `frozen_x_poe` | whether removing the query shortcut makes the generator find the evidence |
| 3 | HateXplain, GenSPP's split (rebuilt from the original release), selection rate 10% (training highlight rate), phrase window 3 (mean training span 2.2 words), special tokens never selected | `hatexplain`: `a2r`, `ni`, `frozen`, `frozen@w3` | whether the USR findings hold on a second token-level dataset; comparison with GenSPP (ACL 2025) and ReSR (EMNLP 2026) |
| 5 | USR seeds 4 and 5 | `usr`: `a2r`, `ni`, `released`, `frozen@w5` | five seeds, like the published numbers |

The query-only model is cross-fitted (two halves, each predicting the other),
with seed 1 in every session, so all PoE runs of a dataset use the same one.
`frozen@w3` / `frozen@w5` run the frozen generator with that phrase window, so it
can share a session with single-token runs. Tested on the Mac (small BERT, real
data): every stage runs; all attention falls on document tokens; with a uniform
query-only model the PoE loss equals the old loss, with a confident correct one
the generator gets no gradient; the HateXplain split has GenSPP's sizes (10,783 /
1,369 / 1,355 posts).

**Before the first session: push the code to `ani` and paste the new
`kaggle_run.py` into the notebook cell.**

### Session 0c: check (about 1 hour, first)

Main cell: `STAGES = ["setup", "smoke_r3"]`, `SEED = 1`, `BATCH = 16`,
`DATASET = "multirc"`, `TRUNCATION = "right"`. Then two more cells:

```python
DATASET = "fever"; run("setup", "smoke_r3")
DATASET = "hatexplain"; run("setup", "smoke_r3")
```

Expected: each smoke run ends with test metrics and no error. **Delete the two
extra cells afterwards.** Nothing to download.

### Wave 1 (after 0c): all of experiments 3 and 5, seed 1 of experiments 1 and 2

`BATCH = 16` everywhere. GPU T4 x2, Internet on, Save Version -> Save & Run All.

| # | DATASET | TRUNCATION | SEED | STAGES | est. time | save as |
| --- | --- | --- | --- | --- | --- | --- |
| U1 | `"usr"` | `"left"` | 4 | `["setup", ["a2r", "ni"], "probe", "pack"]` | 6-10 h | `results/results_v39` |
| U2 | `"usr"` | `"left"` | 4 | `["setup", ["released", "frozen@w5"], "probe", "pack"]` | 6-10 h | `results/results_v40` |
| U3 | `"usr"` | `"left"` | 5 | `["setup", ["a2r", "ni"], "probe", "pack"]` | 6-10 h | `results/results_v41` |
| U4 | `"usr"` | `"left"` | 5 | `["setup", ["released", "frozen@w5"], "probe", "pack"]` | 6-10 h | `results/results_v42` |
| H1 | `"hatexplain"` | `"right"` | 1 | `["setup", ["a2r", "ni"], ["frozen", "frozen@w3"], "probe", "pack"]` | 1-2 h | `results/results_v43` |
| H2 | `"hatexplain"` | `"right"` | 2 | same as H1 | 1-2 h | `results/results_v44` |
| H3 | `"hatexplain"` | `"right"` | 3 | same as H1 | 1-2 h | `results/results_v45` |
| M1 | `"multirc"` | `"right"` | 1 | `["setup", ["a2r_dm", "ni_dm"], ["released_dm", "frozen_dm"], "probe", "pack"]` | 9-10 h | `results/results_v46` |
| M2 | `"multirc"` | `"right"` | 1 | `["setup", "query_only", ["a2r_dm_poe", "frozen_dm_poe"], "frozen_x_poe", "probe", "pack"]` | 6-8 h | `results/results_v47` |
| F1 | `"fever"` | `"right"` | 1 | `["setup", ["a2r_dm", "ni_dm"], "probe", "pack"]` | 10.5 h | `results/results_v48` |
| F2 | `"fever"` | `"right"` | 1 | `["setup", ["released_dm", "frozen_dm"], "probe", "pack"]` | 10.5 h | `results/results_v49` |
| F3 | `"fever"` | `"right"` | 1 | `["setup", "query_only", ["a2r_dm_poe", "frozen_x_poe"], "probe", "pack"]` | 11 h | `results/results_v50` |
| F4 | `"fever"` | `"right"` | 1 | `["setup", "query_only", ["frozen_dm_poe"], "probe", "pack"]` | 7-8 h | `results/results_v51` |

USR sessions need `TRUNCATION = "left"`. F3 is the longest session (about 11 of
Kaggle's 12 hours: round-1 FEVER sessions took 10.1 h, plus the query-only model).

### Wave 2 (after I have checked M1, M2 and F1-F4): seeds 2 and 3

The same six MultiRC/FEVER sessions (M1, M2, F1-F4) with `SEED = 2` and `SEED = 3`:

| SEED | M1 | M2 | F1 | F2 | F3 | F4 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | `results_v52` | `results_v53` | `results_v54` | `results_v55` | `results_v56` | `results_v57` |
| 3 | `results_v58` | `results_v59` | `results_v60` | `results_v61` | `results_v62` | `results_v63` |

About 330 GPU hours for both waves.

### Sessions H4-H6 (added 2026-11-26): HateXplain with up to 30 epochs

**Change from the plan above, and why:** H1-H3 (results_v43-v45) trained every model
for at most 5 epochs, as on USR. HateXplain has 674 updates per epoch (USR: 2,500), and
in five of the six frozen-generator runs the generator's validation loss was still
falling at epoch 5 (the sixth flattened after epoch 4; e.g. 0.679 -> 0.627, while the
fine-tuned A2R reaches 0.567-0.577), so the frozen generator was not trained to
convergence. The fine-tuned runs had all stopped by
patience within 5 epochs. `kaggle_run.py` now sets `HX_EPOCHS = 30` (at most 20,220
updates; patience 2 still decides) and names these runs `hatexplain_<name>_e30_seed<N>`.
The selection criterion is still the validation loss only (no rationale labels).
Paste the new `kaggle_run.py` before these sessions; other datasets are unaffected.

| # | DATASET | TRUNCATION | SEED | STAGES | est. time | save as |
| --- | --- | --- | --- | --- | --- | --- |
| H4 | `"hatexplain"` | `"right"` | 1 | `["setup", ["a2r", "ni"], ["frozen", "frozen@w3"], "probe", "pack"]` | about 1 h | `results/results_v64` |
| H5 | `"hatexplain"` | `"right"` | 2 | same as H4 | about 1 h | `results/results_v65` |
| H6 | `"hatexplain"` | `"right"` | 3 | same as H4 | about 1 h | `results/results_v66` |

## Round 2 (planned 2026-11-23): experiments 1, 2, 4 and 5

**This replaces "No further runs are planned" below.** Four experiments chosen
after the literature review; every setting was fixed before any run.

| # | Experiment | Stage(s) | What it tests |
| --- | --- | --- | --- |
| 1 | Frozen generator that encodes the query with each sentence on its own (`--generator pairwise`) | `frozen_x` (MultiRC, FEVER) | whether the frozen generator fails on MultiRC/FEVER because it cannot relate a sentence to the query |
| 2 | Random vicinity of the selection: 20% of the selected tokens swapped for other tokens of the review during training (Liu et al., TACL 2025) | `vicinal` (USR) | whether scrambling *which* tokens are selected breaks the encoding where NI does not |
| 4 | Straight-through path from the predictor's loss to the generator, weight 1.0 | `ni_coupled`, `a2r_coupled` (USR) | whether NI steers the generator once a gradient reaches it (exposure below 1?) |
| 5 | DR: predictor learning rate = selection rate x generator's = 4e-6 (Liu et al., 2023) | `dr` (USR) | freezing vs. the closest published remedy |
| 5 | BM25 sentence selector, no training | done on the Mac: `results/bm25/` | MultiRC F1 51.3, FEVER F1 51.1 (every trained model: 17-39) |

USR runs pair by seed with the existing `a2r_tail_seed*` and `ni_tail_seed*`
runs (results_v8-v11): same batch (16), window (TAIL), single tokens and noise
level (0.2); only the tested option differs. Tested on the Mac (tiny BERT, real
data): every stage runs, the coupling passes gradient to the generator only
when on, the perturbation swaps exactly 20% of the selected word tokens, the
pairwise generator's sentence attentions reach the selector unchanged, and the
new 9.5 h time limit of USR runs stops training cleanly.

### Session 0b: check (about 40 minutes, first)

Push the code to `ani` first. Then, in the main cell:

```python
STAGES = ["setup", "smoke_new"]
SEED = 1
BATCH = 16
DATASET = "usr"
TRUNCATION = "left"
```

and in a second cell: `DATASET = "multirc"; run("setup", "smoke_new")`.
Expected: four USR smoke runs and one MultiRC smoke run, each ending with test
metrics and no error. **Delete the second cell afterwards.**

### Sessions R1-R12

Change only these lines (GPU T4 x2, Internet on, Save Version -> Save & Run All).
**USR sessions need `TRUNCATION = "left"`; MultiRC/FEVER sessions `TRUNCATION = "right"`.**

| # | DATASET | TRUNCATION | SEED | STAGES | est. time | save as |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | `"usr"` | `"left"` | 1 | `["setup", ["dr", "vicinal"], "probe", "pack"]` | 5-10.5 h | `results/results_v27` |
| R2 | `"usr"` | `"left"` | 2 | `["setup", ["dr", "vicinal"], "probe", "pack"]` | 5-10.5 h | `results/results_v28` |
| R3 | `"usr"` | `"left"` | 3 | `["setup", ["dr", "vicinal"], "probe", "pack"]` | 5-10.5 h | `results/results_v29` |
| R4 | `"usr"` | `"left"` | 1 | `["setup", ["ni_coupled", "a2r_coupled"], "probe", "pack"]` | 5-10.5 h | `results/results_v30` |
| R5 | `"usr"` | `"left"` | 2 | `["setup", ["ni_coupled", "a2r_coupled"], "probe", "pack"]` | 5-10.5 h | `results/results_v31` |
| R6 | `"usr"` | `"left"` | 3 | `["setup", ["ni_coupled", "a2r_coupled"], "probe", "pack"]` | 5-10.5 h | `results/results_v32` |
| R7 | `"multirc"` | `"right"` | 1 | `["setup", "frozen_x", "probe", "pack"]` | 2-3 h | `results/results_v33` |
| R8 | `"multirc"` | `"right"` | 2 | `["setup", "frozen_x", "probe", "pack"]` | 2-3 h | `results/results_v34` |
| R9 | `"multirc"` | `"right"` | 3 | `["setup", "frozen_x", "probe", "pack"]` | 2-3 h | `results/results_v35` |
| R10 | `"fever"` | `"right"` | 1 | `["setup", "frozen_x", "probe", "pack"]` | 6-9 h | `results/results_v36` |
| R11 | `"fever"` | `"right"` | 2 | `["setup", "frozen_x", "probe", "pack"]` | 6-9 h | `results/results_v37` |
| R12 | `"fever"` | `"right"` | 3 | `["setup", "frozen_x", "probe", "pack"]` | 6-9 h | `results/results_v38` |

`BATCH = 16` in all sessions. The sessions are independent: run them in any
order and in parallel on different accounts, each account its owner's. The
USR probe stage now runs only the `tail` and `tail_random` probes
(`USR_PROBES` in `kaggle_run.py`). About 115 GPU hours in total.

## Status (2026-11-23): round 1 done

All 24 runs are in `results/results_v15` to `results_v26` and in the paper
(Sec. 7.3, Table 3, App. I: Tables 13-14). Measured times differ from the
estimates in section 4: a fine-tuned FEVER epoch took 3.6-4.3 h (not
1.8-2.5 h), so all nine fine-tuned FEVER runs stopped at the 9.5 h limit
after 2.2-2.6 epochs (checkpoint: epoch 2 in seven runs, epoch 1 in two).
Analysis scripts: `~/noise_injection_cache/ce_analysis/` (`analyze.py`,
`make_tables.py`).

## Changes from the first version of this file (2026-11-17)

|                      | first version                              | now                        | why                                                                                                                                                                          |
| -------------------- | ------------------------------------------ | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| validation           | twice per epoch (released `run_ce.py`)     | once per epoch             | as in our USR runs (`run_words.py`), so "patience 2" means 2 epochs as in Table 11                                                                                           |
| MultiRC patience     | none (Storek et al.)                       | 2                          | Table 11 of the paper: one protocol for every run ("Epochs, patience: 5, 2")                                                                                                 |
| `released`           | released selection + released NI alignment | released NI alignment only | in the paper, NI_released differs from NI only in the training-time alignment defect (App. A item 3); selection fixes apply to every model, like the evaluation fixes on USR |
| probe `__fixed_eval` | re-scored `released` with fixed selection  | removed                    | no longer needed: `released` is evaluated like every other model                                                                                                             |

Session list, stages and results folders are unchanged.

## 1. What is run

| Stage      | Name in the paper     | Generator      | Noise                                                              |
| ---------- | --------------------- | -------------- | ------------------------------------------------------------------ |
| `a2r`      | A2R                   | fine-tuned     | none                                                               |
| `ni`       | A2R+NI (as described) | fine-tuned     | NI, alignment fixed                                                |
| `released` | A2R+NI_released       | fine-tuned     | NI with the alignment defect (`--legacy_alignment`, training only) |
| `frozen`   | FG                    | frozen encoder | none                                                               |

2 datasets x 4 models x seeds 1-3 = **24 training runs**, plus `probe`:
each trained predictor evaluated on k randomly chosen sentences
(`<run>__random`), the encoding diagnostic of Sec. 8 (accuracy on random
selections and share in one class, column `1cls%`).

Protocol (paper Table 11 unless noted): `bert-base-uncased`, Adam 2e-5,
batch 16, at most 5 epochs, one noise-free validation per epoch, patience 2,
checkpoint of the last epoch in which both validation losses improved,
lambda = 0.1, 20% selection, 512 wordpieces. Per dataset (Storek et al.):

|                               | MultiRC                                          | FEVER                  |
| ----------------------------- | ------------------------------------------------ | ---------------------- |
| train / valid / test          | 24,029 / 3,214 / 4,848                           | 97,957 / 6,122 / 6,111 |
| noise level p                 | 0.3                                              | 0.05                   |
| selection unit                | sentence: top 20% of sentences by mean attention | same                   |
| test docs over 512 wordpieces | 8.1%                                             | 16.8%                  |

**Not applicable:** phrase selection (the unit is already a sentence), so the
method here is FG, not FG+PS; HEAD/TAIL (the query comes first, documents
keep their beginning); the independent classifier; noise on FG.

**Comparing with the published rows.** Applying the paper's R/P test
(App. D) to Storek et al.'s Table 2: published R/P is 1.18-1.19 (MultiRC) and
1.21 (FEVER), while a 20% sentence budget on these test sets gives S/G =
1.22-1.23 and 1.38-1.49, whatever the rounding. As for USR, the published
numbers were not produced by the released evaluation, so the paired
comparisons among our own runs are the main result and the published rows are
shown for reference only:

| Dataset | Model       | Acc        | P          | R          | F1         |
| ------- | ----------- | ---------- | ---------- | ---------- | ---------- |
| MultiRC | BERT-A2R    | 66.1 (1.9) | 18.5 (1.6) | 21.9 (2.2) | 19.3 (1.8) |
| MultiRC | BERT-A2R+NI | 66.4 (0.8) | 22.6 (1.2) | 26.9 (1.8) | 23.8 (1.4) |
| FEVER   | BERT-A2R    | 82.1 (3.2) | 36.3 (0.6) | 44.0 (0.3) | 36.7 (0.5) |
| FEVER   | BERT-A2R+NI | 78.2 (1.9) | 39.0 (2.5) | 47.2 (2.9) | 39.5 (2.5) |

## 2. Code changes (commit bc97ac6 on `final_review`, pushed to `ani` as 2e5528e)

The released MultiRC/FEVER code (`model/run_ce.py`, `models_ce.py`,
`datasets_ce.py`) had never been run in this project. Defects found and
checked on the Mac with the real data:

1. **Sentence scores from the wrong words, every model** (training and
   evaluation): the selector subtracts a token position from word ids, so
   19.4% (MultiRC) and 8.4% (FEVER) of the test evidence tokens count towards
   the wrong sentence. Fixed for all runs (`--legacy_selection` restores it).
2. **NI alignment** (training only, the USR defect, larger here): the
   predictor gets the words (query wordpieces - query words + 1) positions
   before the selected ones, often another sentence. Example: selecting
   "dogs bark loudly at night ." gave the predictor "the cat sat on the mat".
   Fixed; `--legacy_alignment` restores it (`released`).
3. Sentences beyond 512 tokens got a NaN score, which `topk` ranks first.
   Fixed for all runs (`--legacy_selection` restores it).
4. The input for comprehensiveness held the query twice and could exceed 512
   tokens (crash). Fixed for all runs.
5. Training with noise crashed: validation/test asked for replacement
   statistics that are never written (and never used).
6. No seed and no per-example output.

Added: `--seed` (same-seed reruns identical), `config.json`,
`per_example.json` (tp/fp/fn, label, prediction per document, for the paired
bootstrap), `comp_suff_prob`, `--random_selection`, `majority_class_share`,
`--validations_per_epoch`, `--time_limit_hours`, `--*_subset`;
`kaggle_run.py` gets `DATASET`, downloads and preprocesses the data in
`setup`. Verified on CPU (tiny BERT, real data): preprocessing gives the
split sizes above, every stage runs on both datasets, same-seed reruns give
identical per-example results.

## 3. Kaggle sessions

Notebook: **GPU T4 x2**, Internet **On**. Paste `kaggle_run.py` into one cell,
change only these lines at its top, run. For long sessions use **Save
Version -> Save & Run All**. Download `results.tar.gz` and keep it as the
folder in the last column. Leave `TRUNCATION`, `WINDOW` and
`TIME_LIMIT_HOURS` as they are.

### Session 0: check (about 15 minutes, first)

```python
STAGES = ["setup", "smoke"]
SEED = 1
BATCH = 16
DATASET = "multirc"
```

then in a second cell: `DATASET = "fever"; run("setup", "smoke")`.
Expected: `wc -l` shows 24029 / 3214 / 4848 and 97957 / 6122 / 6111, and each
smoke run ends with "Sentence-level Micro-Averaged ...".

### Sessions 1-12 (`BATCH = 16` in all)

| #   | DATASET     | SEED | STAGES                                               | est. time | save as               |
| --- | ----------- | ---- | ---------------------------------------------------- | --------- | --------------------- |
| 1   | `"multirc"` | 1    | `["setup", ["a2r", "ni"], "probe", "pack"]`          | 3-6.5 h   | `results/results_v15` |
| 2   | `"multirc"` | 1    | `["setup", ["frozen", "released"], "probe", "pack"]` | 3-6.5 h   | `results/results_v16` |
| 3   | `"multirc"` | 2    | `["setup", ["a2r", "ni"], "probe", "pack"]`          | 3-6.5 h   | `results/results_v17` |
| 4   | `"multirc"` | 2    | `["setup", ["frozen", "released"], "probe", "pack"]` | 3-6.5 h   | `results/results_v18` |
| 5   | `"multirc"` | 3    | `["setup", ["a2r", "ni"], "probe", "pack"]`          | 3-6.5 h   | `results/results_v19` |
| 6   | `"multirc"` | 3    | `["setup", ["frozen", "released"], "probe", "pack"]` | 3-6.5 h   | `results/results_v20` |
| 7   | `"fever"`   | 1    | `["setup", ["a2r", "ni"], "probe", "pack"]`          | 5-10.5 h  | `results/results_v21` |
| 8   | `"fever"`   | 1    | `["setup", ["frozen", "released"], "probe", "pack"]` | 5-10.5 h  | `results/results_v22` |
| 9   | `"fever"`   | 2    | `["setup", ["a2r", "ni"], "probe", "pack"]`          | 5-10.5 h  | `results/results_v23` |
| 10  | `"fever"`   | 2    | `["setup", ["frozen", "released"], "probe", "pack"]` | 5-10.5 h  | `results/results_v24` |
| 11  | `"fever"`   | 3    | `["setup", ["a2r", "ni"], "probe", "pack"]`          | 5-10.5 h  | `results/results_v25` |
| 12  | `"fever"`   | 3    | `["setup", ["frozen", "released"], "probe", "pack"]` | 5-10.5 h  | `results/results_v26` |

Session 1, for example:

```python
STAGES = ["setup", ["a2r", "ni"], "probe", "pack"]
SEED = 1
BATCH = 16
DATASET = "multirc"
```

- `probe` must run in the same session as the training (`pack` keeps no
  checkpoints).
- If a session is cut off, run the same cell again: finished runs are skipped.
- Essential: `a2r`, `ni`, `frozen`. `released` is optional, but it shares the
  GPU-parallel session with `frozen`, so dropping it saves no session time.

## 4. Time and budget

**Measured, session 1 (MultiRC seed 1, `a2r` + `ni` in parallel):** about
56 min per epoch; both runs stopped by patience after epoch 3 (best
checkpoint: epoch 1); training 2.8 h, test evaluation 6 min, each random
probe 7 min; session about 3.3 h. The estimates below hold.

From Storek et al.'s per-epoch times (USR 110 min, MultiRC 70, FEVER 150) and
our USR epochs on T4 (fine-tuned 1.3-1.8 h, frozen 0.7-0.9 h):

- MultiRC: about 0.8-1.2 h per fine-tuned epoch; with patience 2, 3-5 epochs.
- FEVER: about 1.8-2.5 h per fine-tuned epoch. `TIME_LIMIT_HOURS = 9.5` stops
  training so the session ends within Kaggle's 12 hours; the best checkpoint
  so far is evaluated, the log says "Time limit of 9.5 h reached" and
  `metrics.json` holds `"stopped_by_time_limit": true`. Such a run trained
  fewer than 5 epochs and the paper must say so.
- Total: roughly 30 session hours for MultiRC and up to 65 for FEVER.

## 5. Afterwards

Bring the folders back; from the JSON files (never from log tables): a table
per dataset like Table 2 (Acc, sentence-level P/R/F1, comp/suff on both
scales, mean (sd) over 3 seeds; no IOU), random-selection accuracy and
one-class share per run, paired bootstrap per seed (FG - NI, FG - A2R,
NI - A2R, NI_released - NI), defects 1-4 in App. A, and the Limitations
"Scope" item. The paper ends on page 8, so the new table needs room.
