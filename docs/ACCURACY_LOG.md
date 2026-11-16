# Accuracy log

A running record of every accuracy decision: what was measured, on what data,
which values were chosen and why. Newest entry first. Read the glossary at the
bottom if a metric is unfamiliar.

---

## 2026-11-13 · Steps 2–4: our own labelled data, the answer key, first training

### The dataset we built (step 3)

Source: the 7-camera plaza recording (a public dataset). Cut into clean
single-person pieces ("tracklets") by `tools/make_tracklets.py` (YOLO11m @ 960,
ByteTrack, 6 frames/s, a piece ends whenever someone overlaps the person).

**Split by time, with gaps, so test people are never trained on:**

| Set | Minutes of the recording | Windows (1 min each) | People | Seen in 2+ cameras | Pictures |
|---|---|---|---|---|---|
| Training | 0–22 | 8 | 175 | 66 | 11,503 |
| (gap) | 22–24 | – | – | – | – |
| Validation | 24–28 | 2 | 38 | 10 | 1,222 |
| (gap) | 28–30 | – | – | – | – |
| Test | 30–35 | 3 | 38 | 13 | 1,202 |

**How the labels were made** (about 1 hour of human time in total):

1. The app proposed groups per window (Intel 0277 distance below its strict
   threshold, never joining two pieces seen at once in one camera).
2. The labeller answered one question at a time, "are these the same
   person?": 1,240 answers over the 13 windows.
3. A **second look** at all 108 joins ("are these two groups one person?",
   the answers that can merge two people): 8 were separated again.
4. A **lookalike check** across windows: 1,470 pairs decided (278 same).
   Same person in two windows of one set: joined (190). Same person in two
   different sets: a **leak**, so the person was removed from the later set
   (**51 people removed** from validation/test).

Quality control: a visual spot check of the 13 test-window joins before the
second look found about 2 wrong ones; the second look exists because of that.

Known bias, stated honestly: the first guesses came from Intel 0277, and a
human correcting guesses tends to accept borderline ones. This can favour
Intel 0277 a little in every comparison below.

### Measurement 4: Re-ID models on OUR validation people (the "before")

Cross-camera only (a match in the same camera does not count), Market-1501
protocol, `tools/eval_reid_dataset.py`. 26 query pictures, 1,196 gallery.

| Model | Rank-1 | mAP | d′ |
|---|---|---|---|
| osnet_x0_25 (the app's original model) | 0.846 | 0.730 | 2.78 |
| **Intel person-reidentification-retail-0277 (step 1 choice)** | **0.923** | **0.928** | **4.01** |
| OSNet-AIN x1.0 MSMT17, before our training | 0.731 | 0.741 | 3.40 |

The step 1 model change (osnet_x0_25 → Intel 0277) is now confirmed on
human-labelled, cross-camera data: mAP 0.73 → 0.93.

### Measurement 5: the whole app against the answer key (step 2)

`tools/score_run.py --analyse`: the app (step 1 settings: YOLO11m @ 960,
Intel 0277 with calibrated thresholds) analysed the 3 test minutes
(run `answer_key_step1_20261113_125849`). Each of the 105 labelled test pieces
was matched to the app's box at the same moment (all 105 matched). Then every
pair of pieces is a link the app made or not, compared with the labels.

| Pairs of pieces | Precision | Recall | F1 | True links | App's links |
|---|---|---|---|---|---|
| **Different cameras, confident links only** | **0.976** | **0.513** | **0.672** | 80 | 42 |
| Different cameras, "possible" included | 0.932 | 0.513 | 0.661 | 80 | 44 |
| Same camera, confident | 1.000 | 0.847 | 0.917 | 177 | 150 |
| Same camera, "possible" included | 1.000 | 0.881 | 0.937 | 177 | 156 |

How to read it: when the app links two sightings in different cameras it is
right 41 times out of 42, but it finds only about half of the true links. That
is the deliberate step 1 trade-off (a wrong link, like #2 jumping to a
stranger, is worse than a missed one). The way to raise recall without losing
precision is a Re-ID model that separates people better on these cameras:
exactly what the training below is for.

Small numbers: 80 true cross-camera links, so a 95% interval on the 0.51
recall is 0.40–0.62 and on the 0.976 precision 0.88–1.00 (Wilson intervals).
Report them as "about half" and "about 19 in 20 or better".

### Measurement 6: the first training run (step 4)

**Run `ain_ft_v1`** (Google Colab, Tesla T4, 13:24–14:04, about 1 minute per round),
`training/train_osnet.py` through `training/colab_train.ipynb`:

| Setting | Value | Why |
|---|---|---|
| Starting model | OSNet-AIN x1.0, MSMT17 (4,101 people, 15 cameras) | transfer learning; open and trainable (Intel 0277 is inference-only) |
| Pictures | 256 × 128 | OSNet's pre-training size, standard for Re-ID |
| Loss | cross-entropy (label smoothing 0.1) + batch-hard triplet (margin 0.3) | identity + distance; the standard strong Re-ID baseline |
| Batch | P 16 people × K 4 pictures | triplet needs positives and negatives in every batch |
| Optimiser | Adam (AMSGrad), lr 3e-4, weight decay 5e-4 | torchreid default; small enough to keep the pre-trained knowledge |
| Schedule | warm-up 3 rounds, cosine to 0 at round 40 | gentle start, smooth settling |
| Frozen start | rounds 1–2 train only the new 175-person layer | its random start would otherwise damage the network |
| Augmentation | flip, pad + crop, colour jitter, random erasing 0.5 | variety from few pictures; erasing imitates people walking in front |
| Selection | best validation mAP (round 0 = starting model counts) | early stopping on validation; test scored once |

| Round | Loss | Val Rank-1 | Val mAP | Val d′ |
|---|---|---|---|---|
| 0 (before) | – | 0.731 | 0.741 | 3.39 |
| 1–2 (new layer only) | 5.13 → 3.72 | 0.846 | 0.779 → 0.764 | 2.7 |
| **5 (best, kept)** | 0.93 | **0.923** | **0.871** | **3.66** |
| 10 | 0.88 | 0.885 | 0.783 | 3.22 |
| 20 | 0.86 | 0.885 | 0.833 | 3.28 |
| 40 (last) | 0.85 | 0.923 | 0.844 | 3.31 |

Reading it: the loss reached its floor (about 0.84 is the minimum possible
with label smoothing 0.1 over 175 classes) by round 6, while validation peaked at
round 5. The model memorised the 175 training people quickly (overfitting); the
cure is more labelled cross-camera people, not more rounds.

**Laptop comparison** (`ain_partial_v1`, CPU, only conv4 + conv5 learn, 60
batches per round): 17–24 minutes per round; best val mAP 0.766 after 4 rounds;
stopped. Same work on the T4 is many times faster, which is why training is on Colab.

**Test people (scored once, never used for any choice):**

Same tool as Measurement 4 (`tools/eval_reid_dataset.py --split test`): 32 query
pictures against 1,170 gallery pictures, cross-camera only.

| Model | Test Rank-1 | Test mAP | Test d′ |
|---|---|---|---|
| osnet_x0_25 (original) | 0.719 | 0.654 | 2.56 |
| OSNet-AIN x1.0, before training | 0.938 | 0.815 | 2.67 |
| OSNet-AIN x1.0, after our training (`ain_ft_v1`, round 5) | 0.750 | 0.742 | 2.96 |
| OSNet-AIN x1.0, only conv4 + conv5 learn (`ain_partial_v2`, 15 rounds, best round 5, val mAP 0.800) | 0.781 | 0.798 | 2.99 |
| **Intel 0277 (app's model)** | **0.969** | **0.954** | **3.70** |

The ranking on the test people matches validation: Intel 0277 is best, and the
original osnet_x0_25 is clearly worst.

**The validation gain did not generalise.** On validation, fine-tuning raised
OSNet-AIN's mAP from 0.741 to 0.871. On the test people (scored once, never used
for any choice) the same model is *worse* than before training (0.815 → 0.742;
Rank-1 0.938 → 0.750). Partial fine-tuning (experiment A, aimed at the
overfitting) is also below the start (0.798). d′ rises slightly (2.67 → 2.96), so
the classes separate a little more on average while the right person is ranked
first less often. Causes: 175 training people (66 in 2+ cameras) are memorised
within 5 rounds; 26 validation queries are too few to choose a round that
generalises; narrowing a 4,101-person model to 175 people loses general knowledge.
Experiment B (full fine-tuning, lr 1e-4) did not run: the Colab session ended
after experiment A.

**Decision:** the app keeps Intel 0277. The next steps are
more labelled people (only 8 of the 22 training minutes are labelled), training on
our data together with MSMT17, distillation from Intel 0277, and 3 seeds for error bars.

### Measurement 7: our own layer on top of Intel 0277 (laptop, no GPU)

Intel 0277 is the best model here but is published for inference only, so it
cannot be retrained. Instead it is frozen and a layer is trained on top
(`training/extract_features.py`, then `training/train_adapter.py`): Intel's 256
numbers per picture (and its mirror image) are saved once (2.5 minutes on the
iGPU), then each option trains in seconds on the 175 training people.

| Option (learned from training people only) | Val Rank-1 | Val mAP | Val d′ |
|---|---|---|---|
| none (Intel 0277 as it is; must reproduce 0.928) | 0.923 | 0.928 | 4.01 |
| center (subtract our cameras' mean feature) | 0.923 | 0.927 | 4.03 |
| whiten, shrinkage 0.3 / 1 / 3 | 1.000 | 0.967 / 0.975 / 0.973 | 3.70 / 3.86 / 3.98 |
| linear + triplet, margin 0.1, decay 1e-3 (**chosen**, round 7) | 1.000 | **0.986** | 3.98 |
| linear + triplet, margin 0.2, decay 1e-3 | 1.000 | 0.985 | 4.08 |
| linear + triplet, margin 0.1, decay 1e-2 | 1.000 | 0.953 | 3.88 |

The rule was fixed before looking at the test people: test only the validation winner.

| Test people, scored once | Rank-1 | mAP | d′ |
|---|---|---|---|
| Intel 0277 as it is | 0.969 | 0.954 | 3.69 |
| Intel 0277 + our layer | 0.969 | 0.957 | 3.89 |

**Lesson (winner's curse):** the validation gain (+0.058 mAP) shrank to +0.003 on
test. Choosing the best of 8 options on 26 validation queries flatters the
winner. That is why the test people exist and are scored once.

Calibration on the app's footage (`tools/reid_benchmark.py`, same rules as step 1):
recalibrating Intel 0277 reproduced its thresholds exactly (0.46 / 0.64 / 0.41 /
0.087). With our layer: strict **0.31**, possible 0.65, switch 0.41, margin 0.092,
d′ 10.37 (Intel alone: 10.80). One different-person pair came closer, so the strict
threshold dropped.

**Whole app on the 3 test minutes** (`tools/score_run.py --analyse --reid person_reid_retail_0277_ours`,
run `answer_key_ours_20261113_150910`; everything else identical to Measurement 5):

| Cross-camera, confident links | Precision | Recall | F1 | App's links |
|---|---|---|---|---|
| Intel 0277 (Measurement 5) | 0.976 | **0.513** | **0.672** | 42 |
| Intel 0277 + our layer | 1.000 | 0.150 | 0.261 | 12 |

Same camera, "possible" included: 0.937 → 0.974 F1 (recall 0.88 → 0.95), but
cross-camera matching is what this work is for.

**Decision: the app keeps Intel 0277 alone.** The layer barely changes picture
matching, but the app's strict threshold is set by the single closest
different-person pair, and that one pair moved closer (0.46 → 0.31), which cut
confident cross-camera links from 42 to 12. Lesson: a threshold rule based on
one worst pair is fragile. The next calibration should use the human labels at
a fixed false-match rate. The model stays in the registry as
`person_reid_retail_0277_ours` for experiments only (not in the auto choice).

### Measurement 8: are the app's link thresholds the bottleneck? (validation minutes)

`tools/score_run.py --block val --analyse` (run `val_baseline_20261113_191245`,
the app exactly as it is) and `tools/link_diagnosis.py --block val`:

| Validation minutes, cross-camera | Precision | Recall | F1 | True links |
|---|---|---|---|---|
| App today (confident links) | **1.000** | **0.842** | **0.914** | 221 |

Why the 35 missed links were missed (distance between the two app tracks):

| Cause | Visible at once | One after the other |
|---|---|---|
| too different (above "possible", 0.64) | 4 | 24 |
| not certain (between strict 0.46 and 0.64) | 3 | 4 |

A plain distance threshold on these track pairs keeps precision 1.000 up to
0.475 (recall 0.774 → 0.778) and falls below 0.99 from 0.50. Different people
already start at 0.68 (1% of pairs), so the 28 "too different" links cannot be
reached by any safe threshold.

**Decision: no threshold change, and no test look spent on one.** The app is
already at precision 1.0 on validation; what it misses are people whose
appearance changes between cameras (mostly walking from one view to another).
Only a better Re-ID model or a camera-layout (time between cameras) rule can
reach those. The test minutes are harder (recall 0.51 there vs 0.84 here), but
tuning on them would turn the test into a second validation set.

Engineering note: the final-test step first crashed in the resume code (the saved
random-number state was mapped to the GPU; `torch.set_rng_state` needs a CPU
tensor). Fixed with `.cpu()`; training itself was unaffected.

### Measurement 9: how consistent are the human answers? (lookalike check, 2026-11-14)

After labelling 7 more training minutes (auto01–07) and one more validation
minute (val03), the lookalike check between windows had 2,006 questions left,
on top of 2,257 already answered (902 "same", 1,355 "different").

**Contradictions.** The export joined people by *chaining* "same" answers
(A = B and B = C ⇒ one person). That ignores "different" answers: 142 of them
sat inside a chain, and one chain joined 34 groups into a single "person".
A wrong "same" click spreads along the chain.

**Fix: correlation clustering.** Treat every answer as a vote (+1 same, −1
different) and choose the grouping of people that disagrees with the fewest
votes (local search from 20 seeded starts per chain). Only **67 of 2,257
answers (3%)** disagree with the best grouping, so the answers are 97%
self-consistent and the disagreeing ones are the likely mistakes. Those are
asked again first ("re-check", counted 5× once answered); the export uses the
grouping, so the largest person now spans 11 windows instead of 34 groups.

**Fewer questions, same accuracy.** A pair is not asked when the grouping
already settles it (same group: 116; groups an answer keeps apart: 928), and
two groups are asked about once, not once per piece (101). Training/training
pairs at distance ≥ 0.60 are skipped (447): there, people said "same" 4 times
in 657 (0.6%), and a missed join in training costs little. **Every leak check
is still asked**, because a leak makes the test dishonest.

| | Questions left |
|---|---|
| Before | 2,006 |
| After (73 re-checks + 233 leak checks + 181 others) | **487** |

**Dry run of round 2's datasets on the answers so far** (`tools/prepare_round2.py --force`):
15 human minutes 268 training people (22,604 pictures); first 8 minutes 178
(11,503); 8 human + 7 automatic minutes 233 (12,580; the automatic step kept 55
of 204 automatic people, dropping 26 as possible test/validation people and 82
as duplicates). Validation 54 people, test 39 people (40 query pictures),
identical in all three.

**Final round 2 datasets** (labelling finished, `tools/prepare_round2.py`):
h15 263 training people / 22,604 pictures; h8 177 / 11,503; auto 177 + 55
automatic. Validation 50 people (21 queries), test 38 people (38 queries,
1,482 gallery), identical in all three; 75 people dropped as leaks.

**Round 2 baseline: the models we already have, on the new test people**
(`tools/eval_reid_dataset.py --data datasets/reid/ug_plaza_v2 --split test`; no
choice is made from these):

| Model | Test Rank-1 | Test mAP | Test d′ |
|---|---|---|---|
| osnet_x0_25 (original) | 0.763 | 0.700 | 2.37 |
| OSNet-AIN x1.0, before training | 0.921 | 0.827 | 2.90 |
| **Intel 0277 (app's model)** | **0.921** | **0.933** | **3.46** |

The bar for round 2: beat OSNet-AIN's own 0.827 mAP (training helped instead of
hurt), and ideally approach Intel 0277's 0.933.

### Measurement 10: training round 2 (Colab T4, `training/colab_round2.ipynb`)

All four: OSNet-AIN x1.0 (MSMT17), only conv4 + conv5 learn, 15 rounds, lr
3e-4, P16 × K4; best round chosen on validation. Winner chosen on validation
(**`r2_h15_distill`**) before the test was scored once for each run.

| Run | Training people | Best round | Val mAP | Test Rank-1 | Test mAP | Test d′ |
|---|---|---|---|---|---|---|
| OSNet-AIN before training | — | — | — | 0.921 | 0.827 | 2.90 |
| `r2_h8` (8 human minutes) | 177 | 11 | 0.888 | 0.816 | 0.752 | 2.80 |
| `r2_h15` (15 human minutes) | 263 | 9 | 0.854 | 0.842 | 0.763 | 2.81 |
| `r2_auto` (8 human + 7 automatic) | 232 | 6 | 0.861 | 0.763 | 0.730 | 2.66 |
| **`r2_h15_distill`** (h15 + "do not forget", weight 1.0) | 263 | 9 | 0.961 | **0.868** | **0.839** | **3.21** |
| Intel 0277 (app's model) | — | — | — | 0.921 | 0.933 | 3.46 |

Reading it:
1. **Forgetting was the round-1 problem, and distillation fixes most of it.**
   Without it every run ends below the starting model on new people (mAP
   0.73–0.76 vs 0.827); with it the model beats its starting point (0.839, d′
   2.90 → 3.21). Rank-1 is still lower than before training (0.868 vs 0.921).
2. **More human minutes: small gain** (0.752 → 0.763 mAP); with 38 test queries
   (one query = 0.026 Rank-1) this is within chance, a hint rather than proof.
3. **Automatic labels hurt** (0.730, below h8 alone): the model's own grouping
   mistakes teach wrong pairs. Human labels were worth the time.
4. **Winner's curse:** validation 0.961 vs test 0.839. Validation has only 21
   query pictures, so the best-looking run there is partly luck.
5. **Decision: the app keeps Intel 0277**; `r2_h15_distill` is the best model we
   trained and the base for further work.

Engineering note: the ONNX export failed on Colab (`onnx` package not installed
in the new Colab image); the scores were already saved. Both notebooks now
install `onnx` first.

### Measurement 18: stronger ready-made models (CLIP-ReID, SOLIDER); default unchanged (2026-11-16)

After three rounds of fine-tuning the same small model, we tried stronger
published models, without training them. Same tool and protocol as before
(`tools/eval_reid_dataset.py`, flip-averaged, cross-camera only).

**CLIP-ReID** (ViT-B/16, Market-1501; ONNX conversion from Hugging Face, MIT):
plaza validation mAP 0.63 (ImageNet normalisation) / 0.67 (CLIP-style), WILDTRACK
exam Rank-1 0.375, mAP 0.157, d′ 0.77. Trained on one small campus, it does not
carry over to our cameras. **Rejected.**

**SOLIDER Swin-Small** (MSMT17, published 0.77 mAP there; MIT code). Exported with
`tools/export_solider.py` (four fixes to the 2021 code, two of them batch sizes
baked into the graph; ONNX = PyTorch to 1e-5 at batch 1, 2 and 7). On the iGPU it
must run in f32 (`gpu_precision: f32`): OpenVINO's f16 compiler crashes on it
(divide by zero). iGPU f32 output = CPU output (cosine 0.9999998); about 107 ms
per picture at batch 8 on the iGPU (Intel 0277: about 6 ms).

| Rank-1 / mAP / d′ | Plaza validation (21 q.) | WILDTRACK exam (400 q.) | MOT17 exam (228 q.) |
|---|---|---|---|
| Intel 0277 | 0.905 / 0.932 / 4.56 | 0.610 / 0.336 / 1.34 | 0.904 / 0.816 / 3.50 |
| SOLIDER alone | 1.000 / 0.977 / 4.22 | 0.580 / 0.349 / 1.27 | 0.803 / 0.713 / 3.11 |
| **Ens. r2 (default)** | 1.000 / 0.980 / 5.00 | 0.598 / 0.343 / 1.37 | 0.895 / 0.816 / 3.54 |
| Ens. 0277 + SOLIDER | 1.000 / 0.953 / 4.77 | **0.628 / 0.359** / 1.40 | **0.912 / 0.830** / 3.61 |
| Ens. 0277 + r2 + SOLIDER | **1.000 / 0.992 / 5.13** | 0.598 / 0.356 / 1.40 | 0.899 / 0.827 / 3.61 |
| (for comparison) Ens. r3 | 0.952 / 0.952 / 4.71 | 0.625 / 0.359 / **1.50** | 0.912 / 0.823 / **3.66** |

What it says:
- SOLIDER alone is excellent on our plaza without ever seeing it (mAP 0.977, the
  best single model), but in crowds it is no better than Intel 0277.
- The three-model ensemble is the only option that is at least as good as the
  default on all three sets, but the crowd gains are small: +0.013 mAP and
  +0.03 d′ on WILDTRACK (about 5 of 400 queries), +0.011 mAP on MOT17.
- Crowd d′ is still about 1.4 against a target of 2.0. No model tried so far,
  trained or ready-made, moves it by more than about 0.1.

**Decision: the default stays `person_reid_ensemble_r2`; the new-site test was
not spent.** The gain is too small to justify a slower app (SOLIDER adds about
100 ms per picture on the iGPU) and another look at the test footage. The
candidates stay in the registry as experiments (SOLIDER: research /
non-commercial, MSMT17 data).

Lesson: the crowd problem is not mainly the recogniser's capacity. In a crowd the
pictures themselves are poor (people partly hidden, boxes cut). The next lever
is what goes INTO the recogniser and how sightings are combined: picture
quality and visibility, which body parts are visible, and time/position
evidence.

### Measurement 17: round 3b (balanced batches) and a second crowded exam (MOT17); NOT adopted (2026-11-16)

**Model.** `osnet_ain_ours_r3b`: round 3's data, but each batch has half its
people from our plaza (`--own-share 0.5`). Best epoch 3 by plaza validation.
**New exam.** MOT17 (7 public street videos, other places than any training
data; never trained on): the first and second half of each video count as two
cameras, so it asks "find this person again later". 427 people, 228 queries,
3832 gallery pictures. Easier than WILDTRACK: same camera, same light, a gap
of seconds to a minute.

| | WILDTRACK exam: R1 / mAP / d′ | MOT17 exam: R1 / mAP / d′ | Plaza val: R1 / mAP / d′ |
|---|---|---|---|
| Intel 0277 | 0.610 / 0.336 / 1.34 | 0.904 / 0.816 / 3.50 | 0.905 / 0.932 / 4.56 |
| Ours r2 | 0.463 / 0.242 / 1.14 | 0.737 / 0.609 / 2.85 | 1.000 / 0.962 / 4.69 |
| Ours r3 | 0.513 / 0.275 / 1.44 | 0.820 / 0.693 / 3.30 | 0.952 / 0.916 / 3.96 |
| Ours r3b | 0.470 / 0.248 / 1.23 | 0.816 / 0.677 / 3.23 | 0.952 / 0.919 / 4.44 |
| **Ens. r2 (default)** | 0.598 / 0.343 / 1.37 | 0.895 / 0.816 / 3.54 | **1.000 / 0.980 / 5.00** |
| Ens. r3 | **0.625 / 0.359 / 1.50** | **0.912 / 0.823 / 3.66** | 0.952 / 0.952 / 4.71 |
| Ens. r3b | 0.595 / 0.342 / 1.42 | 0.904 / 0.821 / 3.66 | 0.952 / 0.962 / 4.98 |

What it says:
- **Balancing kept the plaza but gave back the WILDTRACK gain**: r3b sits
  between r2 and r3 everywhere. There is no free lunch in the mix: more crowd
  share = better on public crowds, worse on our cameras.
- **On MOT17 every trained model beats r2 by a lot alone (mAP 0.61 → 0.68–0.69)**,
  but the ensembles differ by under 0.01 mAP (about 2 of 228 queries): Intel
  0277 already does most of the work there.
- **Decision: the default stays `person_reid_ensemble_r2`; the new-site test
  was NOT run.** The exams show no clear win, so spending the test footage on
  it would only wear it out.
- Lesson: three rounds of fine-tuning the same small model (OSNet-AIN, 2.2 M
  parameters) moved crowd scores by a few hundredths. The next lever is a
  stronger model family, not more of the same recipe.

### Measurement 16: round 3 (trained with crowds) — better in crowds, worse on our sites; NOT adopted (2026-11-15)

**Model.** `osnet_ain_ours_r3`: round 2's recipe (conv4+conv5, distillation 1.0,
10 epochs) on plaza v2 + WILDTRACK training people + MOT20 (2489 people,
61,413 pictures), Kaggle T4. Best epoch 6 by plaza validation mAP.
`person_reid_ensemble_r3` = Intel 0277 + r3, equal weights. Decision rule fixed
before scoring: r3 replaces the default only if it wins without losing on our
own sites.

| | Ens. r2 (default) | **Ens. r3** | Ours r2 | Ours r3 |
|---|---|---|---|---|
| Crowded exam (88 WILDTRACK people): Rank-1 / mAP / d′ | 0.598 / 0.343 / 1.37 | **0.625 / 0.359 / 1.50** | 0.463 / 0.242 / 1.14 | 0.513 / 0.275 / 1.44 |
| Plaza validation (21 queries): Rank-1 / mAP / d′ | **1.000 / 0.980 / 5.00** | 0.952 / 0.952 / 4.71 | 1.000 / 0.962 / 4.69 | 0.952 / 0.916 / 3.96 |
| Plaza test (38, study set), single model: Rank-1 / mAP | — | — | 0.868 / 0.839 | 0.842 / 0.820 |

Whole app on the NEW site (test only, never tuned on), ensembles:

| New site | **Ens. r2 (default)** | Ens. r3 |
|---|---|---|
| Cross-camera, same minute: precision / recall | **1.000 / 0.667** (6 of 9) | 1.000 / 0.444 (4 of 9) |
| Cross-camera, minutes apart: wrong links | **0** | 2 |
| Same camera, minutes apart: precision / recall | **0.750 / 0.500** | 0.692 / 0.500 |
| Same camera, same minute: precision / recall | **0.946 / 0.862** | 0.935 / 0.821 |
| Purity of app identities (per person) | **1.000** | 0.971 |

**Decision: the default stays `person_reid_ensemble_r2`.** Round 3 learnt the
public crowds (its exam is the same square and cameras as its WILDTRACK training
people, only different people), but lost a little on everything from OUR sites,
including the new site where it made two wrong cross-camera links. Each new-site
row rests on few links (9 cross-camera), but every row moved the same way.

Lesson: adding other people's crowds to training does not by itself transfer to
our cameras; our plaza went from all of the training pictures (round 2) to 37%
of them (22,604 of 61,413), and the model drifted toward the public scenes. Both
round-3 models stay in the registry as experiments (non-commercial licence).

Engineering notes: Colab's GPU limit was reached, so round 3 trained on Kaggle
(the package first missed `export_osnet.py`; the notebook now writes it and
checks the code imports before the long steps). `train_osnet.py` now prints
progress, saves inside an epoch (`--checkpoint-every`) and can continue a CPU
run on a GPU and back; CPU training was measured at ~60 s per 64-picture batch
(about 140 h for this recipe), so it is not an option.

### Measurement 15: the crowded exam, BEFORE round 3 (2026-11-15)

The crowded exam = WILDTRACK people whose ID ends in 0, 1 or 2 (88 people,
410 query / 2397 gallery pictures, 7 overlapping cameras over a dense square).
None of them is in any training set, ours or round 3's. Scored with
`tools/eval_reid_dataset.py` (cross-camera Rank-1 / mAP / d′, Market protocol;
flip-averaged; the ensemble's members flip-averaged separately, then joined).

| Model | Rank-1 | mAP | d′ |
|---|---|---|---|
| Intel 0277 (off the shelf) | **0.610** | 0.336 | 1.34 |
| OSNet-AIN MSMT17 (public start point) | 0.463 | 0.232 | 1.08 |
| Ours, round 2 | 0.463 | 0.242 | 1.14 |
| Ensemble r2 (0277 + ours r2), today's default | 0.598 | **0.343** | **1.37** |

What it says, plainly:
- **Crowds are much harder than the plaza.** The same ensemble has d′ 3.65 on
  the plaza test and 1.37 here: same-person and different-person distances
  overlap heavily. This confirms Measurement 14: appearance is the crowd
  bottleneck.
- **Round 2 learnt our plaza, not crowds in general.** It barely moved from its
  public start point here (mAP 0.232 → 0.242).
- The ensemble is still the best overall (highest mAP and d′; Rank-1 within one
  query in a hundred of 0277's).
- This is the bar for round 3: it must beat **mAP 0.343 / d′ 1.37** here and
  must not lose on the plaza validation or the new site.

Engineering note: the WILDTRACK zip (6.8 GB, made on a Mac) stores file
positions past 4 GB minus 4 GB without the ZIP64 fields, which gave "Bad magic
number" on Colab; `open_zip` in `training/prepare_public_crowds.py` finds each
file where its header really is (test included). Colab's GPU limit was reached,
so round 3 also runs on Kaggle (`training/kaggle_round3.ipynb` +
`tools/pack_for_kaggle.py`), same recipe.

### Measurement 14: today's default on the crowded plaza test minutes; round 3 prepared (2026-11-14)

The full default (ensemble + camera geometry + joining identities) on the plaza
test minutes (15 people in 2+ cameras; run `test_full_default_*`):

| Plaza test | Extra cameras joined | Purity | Cross-camera, same minute P / R | Minutes apart P / R |
|---|---|---|---|---|
| Intel 0277, appearance only | 0.367 | 0.991 | 0.981 / 0.398 | 1.000 / 0.107 |
| + geometry | 0.333 | 0.990 | 0.977 / 0.316 | 0.444 / 0.143 |
| **Full default** | **0.413** | 0.989 | 0.978 / 0.338 | 0.545 / 0.214 |

Per person slightly better, per same-minute pair slightly worse (the geometry
again lowers same-minute recall on these minutes). **Crowds are not solved by
today's changes.** These test minutes have now been looked at four times and
are from here on a study set; the exams are the held-out WILDTRACK people and
the user's footage.

**Round 3 (prepared, `training/colab_round3.ipynb`):** the round-2 recipe on our
plaza labels + public crowded data: WILDTRACK (EPFL; 7 overlapping cameras,
dense square; research use) and MOT20 (4 very crowded videos; CC BY-NC-SA 3.0,
non-commercial): 2,004 MOT20 people / 31,492 pictures (checked on the real
labels). Crowded exam: WILDTRACK people whose ID ends in 0, 1 or 2, never in
training (split by person). PRW left out: no reliable official download.
**Licence consequence: models from round 3 are for research / non-commercial
use only.**

### Measurement 13: the whole app on a NEW site, never tuned on (2026-11-14)

**Data.** The user's own footage from a different place: two cameras that do
NOT overlap (Old Gate 1, 1920×1080; Pilkington Parking, 3840×2160), five
2-minute samples 18 minutes apart (`datasets/tracklets/newsite_test`), labelled
by the user as a TEST-ONLY set (never trained, tuned or fitted on): 109 pieces,
51 people, of whom only 4 walked between the two cameras. No choice in the app
was made on this site; camera geometry does not apply (unknown site); joining
identities is on. Decision rule fixed before scoring: the ensemble becomes the
default if it wins.

| New site | Intel 0277 alone | **Intel 0277 + our model** |
|---|---|---|
| Cross-camera: precision / recall | 1.000 / 0.444 (4 of 9 links) | **1.000 / 0.667 (6 of 9)** |
| Same camera, samples 18 min apart: precision / recall | 0.545 / 0.500 | **0.750 / 0.500** |
| Same camera, same sample: precision / recall | 0.936 / 0.837 | **0.946 / 0.862** |
| Purity of app identities (per person) | 0.981 | **1.000** |
| Wall time, 5 samples × 2 cameras | 608 s | **590 s** |

**Decision: the ensemble is the app's default** (`PERSON_REID_PREFERENCE`).
Better on every measure, same speed (detection, not Re-ID, sets the pace). The
cross-camera gain rests on only 9 true links (4 people): a hint, not proof; the
other rows rest on 36–123 links.

Engineering notes: the first ensemble run crashed (its mixing weights were stored
under `weights`, the registry's file-path key: renamed `member_weights`); the
second ran on the CPU (device placement skipped a model without its own file:
now placed by its heaviest member, on the iGPU). Accuracy was identical on both
devices.

### Measurement 12: joining split identities, and two models together (2026-11-14)

**Joining identities after a run** (`consolidate.py`, on by default). Study on
the development run: of 91 pairs of app identities that are one person, about
27 look alike enough to join safely ("mean nearest" distance <= 0.45: 27 right,
2 wrong; with the "two places at once" geometry rule); the other 64 look too
different between camera angles (median 0.55). Replayed on the existing runs:

| | Extra cameras joined (per person) | Purity | Cross-camera pairs P / R |
|---|---|---|---|
| Development: geometry → + joining | 0.552 → **0.585** | 0.978 → 0.977 | 0.862 / 0.367 → 0.864 / 0.375 |
| Validation | 0.556 → 0.556 | 0.949 → 0.949 | unchanged |

Small, safe gain. The limit follows the model's strict threshold by default.

**Intel 0277 + our round-2 model, equal weights** (distance = 0.5 × each
model's distance; concatenating the two unit vectors scaled by √0.5 gives
exactly this). The weight was NOT chosen on validation: our model was picked
on those validation people in round 2, so they flatter it (alone 0.962 there,
0.840 on test); equal weights is the no-tuning choice. Test people, scored
once:

| Model (38 test people) | Rank-1 | mAP | d′ |
|---|---|---|---|
| Intel 0277 alone | 0.921 | 0.933 | 3.46 |
| Our model alone (`osnet_ain_ours_r2`) | 0.868 | 0.840 | 3.23 |
| **Both, equal weights** | **0.947** | **0.940** | **3.65** |

The first result where our trained model improves the app's best model: the
two make different mistakes. Not yet in the app (needs its own calibrated
thresholds, and an app-level check on people it never trained on: our model
trained on the development minutes auto01–07, so they cannot judge it).

### Measurement 11: where and when (camera geometry) — decided before the test (2026-11-14)

**Method.** Homographies between all 21 camera pairs, learned from labelled
moments where one person is seen by two cameras at once (RANSAC; train01–08
only; median error 2–10 px). Evidence, as log likelihood ratios converted to
appearance-distance units with a logistic fit (k = 23.1): same spot at the same
moment (< 0.1 body heights) −0.23; elsewhere at the same moment up to +0.11;
reappearing on the spot −0.13; impossible walking speed up to +0.09. The app
uses appearance distance − evidence for every rule; the same spot also lifts
"already seen in another camera now". Off by default until measured.

**Development set.** The 7 human-labelled minutes auto01–07 (never fitted or
tuned on). They are much harder than validation: even clean labelled pieces of
the same person in two cameras have median appearance distance 0.45 (0.32 on
validation), so appearance alone finds only 30% of same-minute cross-camera
links there (93% on validation minutes val01–02).

Pairs of labelled pieces, cross-camera, confident links:

| | Precision | Recall | F1 |
|---|---|---|---|
| Development, same minute: before → geometry | 0.973 → 0.956 | 0.297 → **0.433** | 0.456 → **0.596** |
| Development, minutes apart | 0.767 → 0.797 | 0.153 → **0.326** | 0.256 → **0.463** |
| Validation val01–03, all | 0.946 → 0.855 | 0.285 → **0.431** | 0.438 → **0.573** |

Pair counts weight people by the square of their pieces, and val02 has only 8
people (one person split in two moves its recall from 0.98 to 0.34), so the
decision uses a per-person view as well:

| | People in 2+ cameras | Extra cameras joined to the person's main ID | Purity of app IDs |
|---|---|---|---|
| Development: before → geometry | 96 | 0.482 → **0.552** | 0.989 → 0.978 |
| Validation: before → geometry | 9 | 0.407 → **0.556** | 1.000 → 0.949 |

The remaining wrong links on development look alike (median appearance
distance 0.13) AND stand on the same spot; no stricter same-spot rule removes
any of them without removing right links (likely crowd box mix-ups), so the
rule is not tuned further.

**Decision (before the test): `camera_geometry: auto` (on for videos the
geometry file matches).** Both sets follow people across more cameras
(+7 and +15 points) for about 1 point of purity on the larger set.

Lessons: (1) validation was too small and too easy; a development set of 96
people gave the reliable answer. (2) The app never merges two identities once
created; a person split early stays split (one cause of "minutes apart" misses).

**The test (scored once, after the decision; runs `test_final_off_*` and
`test_final_geometry_*`, same code, same test minutes test01–03):**

| Test, cross-camera | Precision | Recall | F1 |
|---|---|---|---|
| Same minute: off → geometry | 0.981 → 0.977 | 0.398 → 0.316 | 0.567 → 0.477 |
| Minutes apart | 1.000 → 0.444 (3 → 9 links) | 0.107 → 0.143 | 0.194 → 0.216 |
| All, confident | 0.983 → 0.885 | 0.348 → 0.286 | 0.514 → 0.432 |

| Test, per person | People in 2+ cameras | Extra cameras joined | Purity |
|---|---|---|---|
| off → geometry | 15 | 0.367 → 0.333 | 0.991 → 0.990 |

**The gain did not show on the test minutes**: per person it is neutral to
slightly worse (0.367 → 0.333 of extra cameras joined is about one camera link
of 15 people; purity unchanged), and in pairs the few extra "minutes apart"
links were mostly wrong (5 of 9). Across all three sets (96 + 9 + 15 people)
the per-person effect is still positive, but the test does not confirm it, so
it is reported as **not proven**. The setting stays as decided (changing it now
would turn the test into a second validation set); a larger labelled test is
the honest way to settle it.

Note: the test numbers with geometry off (recall 0.348) differ from
Measurement 5 (0.513) because the test labels were regrouped by the
consistency fix (Measurement 9) and the app code changed since; within this
measurement both runs use the same labels and code.


## 2026-11-12 · Step 1: reliable tracking with the models we have

### The problem we started from

Watching results, a selected man's ID (#2) ended up on a woman. Measured on
the run `run_20261112_160657`:

| Measurement | Value | What it means |
|---|---|---|
| Camera tracks | 13,696 | pieces of people's paths inside one camera |
| Identities they were merged into | 104 | far too few: different people were being merged |
| Largest identity | 330 tracks | one "person" built from hundreds of tracks |
| Matches that were a near coin-flip (margin < 0.05) | 50% | half the decisions had another candidate almost as close |
| Re-ID model used | `osnet_x0_25` | the smallest, weakest model on disk |

Causes found in the code:

1. The clicked picture was thrown away after 5 matches (only the 5 most recent
   views were kept), so one wrong merge put a stranger's look into the identity,
   which then attracted more strangers (**snowballing**).
2. The weakest Re-ID model was running ("auto" fell back to it).
3. IDs were decided after 3 frames (0.6 s) and always forced; no "not sure".
4. Inside one camera, the tracker follows motion only; in a crowd it can jump
   from one person to another and the ID goes with it.
5. One threshold (0.4) for every model, although each model measures distance
   on its own scale.

### What we changed (and the values)

| Change | Value(s) | Why |
|---|---|---|
| Detector | YOLO11m at 960 px (was YOLO11n at 640) | measured below: finds 94% of recognisable people instead of 65% |
| Clean pictures only | a crop is used only if no other person's box overlaps it (IoU <= 0.05) and it is not cut by the frame edge | crops containing two people describe neither |
| Enough evidence | >= 3 clean pictures, person >= 100 px tall, >= 5 frames | decide on good evidence, not on the first blurry glimpse |
| Pictures per track | best 5 clean pictures, averaged (was 3, any picture) | an average of more views is more stable |
| Anchors | clicked picture + up to 4 nearby-frame poses + reviewer-confirmed pictures + new angles from strong links (max 8); never evicted | stops snowballing |
| Three levels | strong / possible / new | uncertainty is shown instead of hidden |
| Only strong links teach | "possible" links never change an identity's references | a guess cannot snowball |
| Margin rule | strong needs the best match to beat the nearest *different-looking* identity by 0.05 | ambiguous choices go to a human; duplicates of the same person don't count as rivals |
| Busy elsewhere | an identity seen right now in another camera only takes strong links | "two people at once" is the classic wrong merge |
| Clothing clash | warm vs cool upper-body colour can never be strong | cheap common sense; black/white/grey are ignored because lighting changes them |
| Swap check | selected people's tracks re-checked every 1 s; 2 failed checks in a row cut the track | catches the tracker jumping to someone else in a crowd |
| Thresholds per model | calibrated on our own footage (below) | 0.4 meant nothing for most models |
| Results | journey, player, live view and exports use only strong/new or reviewer-confirmed sightings; "possible" ones are shown as "Is this the same person?" | the screen never claims more than the evidence supports |

### Measurement 1: which detector

Tool: `tools/detector_benchmark.py`. 140 frames sampled evenly from the 7
cameras of the "first try" footage. With no hand labels yet, the biggest model
(YOLO11x at 1280 px) is used as a stand-in **teacher**; each candidate is scored
by agreement with it (2,516 people in the 140 frames, ~18 per frame).

| Detector | Precision | Recall | F1 | Recall, recognisable people (>= 100 px) | ms / frame (iGPU) |
|---|---|---|---|---|---|
| YOLO11n @ 640 (old default) | 0.975 | 0.528 | 0.685 | 0.655 | 27 |
| YOLO11s @ 640 | 0.960 | 0.657 | 0.780 | 0.764 | 28 |
| YOLO11s @ 960 | 0.943 | 0.777 | 0.852 | 0.860 | 52 |
| YOLO11s INT8 @ 960 | 0.827 | 0.697 | 0.757 | 0.798 | 61 |
| YOLO11s @ 1280 | 0.863 | 0.899 | 0.881 | 0.946 | 106 |
| YOLO11m @ 640 | 0.962 | 0.720 | 0.824 | 0.820 | 54 |
| YOLO11m @ 800 | 0.945 | 0.820 | 0.878 | 0.899 | 114 |
| **YOLO11m @ 960 (chosen)** | **0.927** | **0.880** | **0.903** | **0.942** | **142** |
| YOLO11l @ 640 | 0.981 | 0.628 | 0.766 | 0.750 | 68 |

How to read it: the old detector was very precise (what it found was right)
but found only about half of the people. Every missed person breaks a track,
and broken tracks are where IDs get swapped. YOLO11m at 960 px has the best F1
and finds 94% of the people big enough to recognise. INT8 compression *lost*
accuracy (precision 0.94 → 0.83) and was not faster on this iGPU, so it is not
used. Picture size mattered more than model size: YOLO11l at 640 px is worse
than YOLO11s at 960 px.

Caveat to state when presenting: the teacher also makes mistakes, so these are
agreement scores, not true accuracy. Step 2 replaces the teacher with real labels.

Cost: about 5× slower detection per frame; the measured end-to-end speed is in Measurement 3.

### Measurement 2: which Re-ID model, and its thresholds

Tools: `tools/make_tracklets.py` then `tools/reid_benchmark.py --write-registry`.

**Data.** 14 one-minute windows (2 per camera, at 25% and 70% of the
recording) were cut into **306 clean tracklets / 3,612 pictures** with
YOLO11m@960 + ByteTrack at 8 frames/s. A tracklet is split whenever another
person overlaps it or the tracker loses them, so every picture in it is the
same person.

**Pairs.** Each tracklet is cut into an earlier and a later half (3 pictures
averaged each, like the app): 306 same-person pairs. Two tracklets visible at
the same moment in the same camera are certainly different people: 1,266
different-person pairs.

| Model | d′ | Strangers accepted at the old 0.4 | Calibrated strict / possible / swap / margin | ms per picture |
|---|---|---|---|---|
| **Intel person-reidentification-retail-0277 (chosen)** | **10.80** | **0.0%** | **0.46 / 0.64 / 0.41 / 0.087** | 6.0 |
| Intel retail-0286 | 10.68 | 0.0% | 0.42 / 0.64 / 0.39 / 0.086 | 5.8 |
| Intel retail-0287 | 10.25 | 0.0% | 0.47 / 0.64 / 0.43 / 0.085 | 4.1 |
| OSNet-AIN x1.0, MSMT17 (step 4 starting point) | 8.83 | 6.0% | 0.28 / 0.34 / 0.26 / 0.051 | 7.3 |
| OSNet-IBN x1.0, MSMT17 | 8.41 | 2.6% | 0.28 / 0.36 / 0.27 / 0.060 | 7.1 |
| Intel retail-0288 | 8.38 | 0.1% | 0.37 / 0.59 / 0.46 / 0.083 | 3.2 |
| OSNet x1.0, MSMT17 | 8.34 | 3.2% | 0.26 / 0.34 / 0.26 / 0.058 | 5.8 |
| OSNet x0.25 (old model) | 6.83 | **17.2%** | 0.21 / 0.27 / 0.24 / 0.049 | 2.6 |
| OSNet x0.25 INT8 (removed) | 2.68 | 100% | broken | 3.6 |

How to read it:

- **Every model scored AUC 1.000 on this test**, so AUC cannot rank them:
  separating two people standing in the same camera at the same moment is
  easy. That is why **d′** is used (how many "spreads" apart the same-person
  and different-person distances are; bigger = a safer gap).
- **The old setup explains the bug.** With `osnet_x0_25` and the 0.4
  threshold, 17% of pairs of *different people in the same camera at the same
  moment* counted as the same person. On a crowded camera that means constant
  wrong merges.
- **Each model has its own scale.** The same 0.4 is far too loose for OSNet
  and far too strict for the Intel models. Thresholds now live with each model
  in `models/registry.yaml`.
- The INT8 copy of the old model accepted *every* stranger at 0.4; it was
  deleted so it can never be selected.

**How the thresholds were set (per model, automatically):**

| Threshold | Rule | Intel 0277 |
|---|---|---|
| strict (confident link) | just below the closest different-person pair ever observed: 0 of 1,266 false matches | 0.46 |
| possible (human check) | 1% of different-person pairs fall below it | 0.64 |
| swap check | 99% of single pictures of the same person fall below it | 0.41 |
| margin | 10% of the typical different-person distance | 0.087 |

For Intel 0277 the same person (3-picture average, same camera) has a median
distance of 0.05 and at most 0.38; two different people are never closer than
0.46 (median 0.87).

**Honest limits.** Both halves of a tracklet come from the same camera, so
these numbers say nothing yet about *cross-camera* recall: the same person seen
by another camera will be further away (other angle, light, colours). The
strict threshold is set from different people, so it protects precision; how
many true cross-camera links fall into "possible" instead of "strong" is what
the step 2 answer key will measure. The two leading families are kept so step 2
can compare them on real cross-camera pairs: Intel 0277 (best now) and
OSNet-AIN (trainable in step 4).

### Measurement 3: the whole pipeline on the 7 × 30 s test clips

Same clips as the earlier `run_test_clips` run. Default settings, no selected
person (so no swap checks), 5 frames/s.

| | Old (`run_test_clips`) | New, first try | New, final |
|---|---|---|---|
| Detector / Re-ID | YOLO11n@480 / osnet_x0_25, threshold 0.4 | YOLO11m@960 / Intel 0277, calibrated | same |
| Camera tracks | 303 | 695 | 695 |
| Identities | 39 | 198 | 227 |
| Links: strong / possible / new | (no levels) | 81 / 416 / 198 | **213 / 255 / 227** |
| Tracks with too little clean evidence | – | 534 (77%) | **295 (42%)** |
| Analysis time | 41 s | 113 s | **90 s** (≈0.33× real time) |
| Peak memory | – | 2.7 GB | 2.4 GB |

Twice as many tracks are found now (the better detector), so the same people
are followed in many more moments.

What happened between "first try" and "final" (two lessons worth telling):

1. **Rule too strict.** A picture was "clean" only if no other box touched it
   (IoU <= 0.05). In a crowd boxes always touch. Changed to *share of the box
   covered by someone else <= 20%* and 2 clean pictures instead of 3.
2. **Bug found by measuring.** 440 weak tracks had *zero* clean pictures. The
   tracker reports a smoothed box, so a person's own detection often overlapped
   it by less than the 0.9 used to recognise "itself", and the person counted
   as covering themselves. Fixed by taking the best-overlapping detection as
   their own. This is why every change is measured, not assumed.

**Visual check** of the 8 identities seen in the most cameras (one picture per
camera; the contact sheet is not stored in the repository because it shows
real people). Consistent across cameras: #3, #4, #5, #13, #124. Unclear
(backlit or back views): #16, #26. **Probably a wrong merge: #1** (a yellow bag
in one camera, a blue bag in another). So step 1 reduces mistakes but does not
remove them; that is what the human check of "possible" sightings and the
training in step 4 are for.

**Important observation about the footage.** The 7 cameras overlap: they film
the same plaza, so one person is often visible in 4–6 cameras at once. Seeing
someone in many cameras at the same moment is therefore normal here, not a sign
of merging. The footage closely resembles the public **WILDTRACK** dataset
(ETH Zurich, 7 overlapping cameras). If it is WILDTRACK, its official
multi-camera labels (first ~200 s) can serve as a real answer key for step 2.

**Speed.** ~0.33× real time: a 7-camera, 35-minute recording takes about
1 h 45 min (the old setup: about 45 min). Accepted, because reliable results
come first; the placement planner put the detector on the NPU.

---

## Glossary

- **Precision**: of the things the system said, how many were right.
  "Of the sightings labelled #2, what share really are #2?"
- **Recall**: of the things that exist, how many the system found.
  "Of all the times #2 was on camera, what share did we find?"
- **F1**: `2 × precision × recall / (precision + recall)`. High only when both
  are high, so you cannot game it by being very cautious or very greedy.
- **Threshold**: the distance below which two pictures are called "the same
  person". Lower = stricter: fewer wrong merges (higher precision) but more
  missed links (lower recall). Choosing it is a trade-off, made with data.
- **False-match rate (FMR)**: share of different-person pairs that the
  threshold would wrongly accept. Our *strict* threshold allows 1%.
- **Cosine distance**: how different two appearance vectors are, 0 = identical
  direction, 1 = unrelated. Each Re-ID model has its own scale.
- **AUC**: chance that a random same-person pair is closer than a random
  different-person pair. 1.0 = perfect separation, 0.5 = coin flip.
  Threshold-free, so good for comparing models.
- **Rank-1**: for a query picture, is the correct person the closest one in the
  gallery? Share of queries where yes.
- **mAP (mean average precision)**: like Rank-1 but also rewards putting the
  correct person near the top when not first.
- **IDF1**: tracking metric: the F1 of "the right ID on the right person over
  time". The main number for "did we follow them correctly?" (needs labels).
- **ID switch**: a moment the ID jumps from one real person to another.
- **Teacher / pseudo-ground-truth**: a stronger model's output used as the
  answer key when no human labels exist yet. Useful for ranking, not proof.
- **Tracklet**: a short, clean piece of one person's track inside one camera.
- **Anchor**: a reference picture of a person that is never thrown away.
