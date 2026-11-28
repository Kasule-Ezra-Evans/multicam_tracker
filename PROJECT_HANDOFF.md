# Multi-Camera Tracker: Complete Project Handoff

**Owner:** Kasule Ezra Evans, S24B2/036  
**Written:** 18 November 2026  
**Repository:** `C:\Users\who\Documents\Qoder\2026-11-09\215b0ff6\multicam_tracker`  
**Working branch:** `new-main` (never merge to `main`)  
**Last commit at writing:** `c57a9c8`; important uncommitted work is listed in section 2.

This file is ordered by importance. If you are an LLM taking over, read sections 1 to 6 before changing anything.

---

## 1. What this project is and where it stands

An offline, laptop-based post-incident CCTV tool. The user loads videos from several cameras, selects a person, and the app finds and follows that person within and across cameras, then produces evidence (timeline, review screen, report, exported video). It targets an ordinary laptop: Intel Core Ultra 5 125U, 12 cores / 14 threads, 16 GB RAM, integrated GPU and NPU, no NVIDIA GPU. Footage stays local. Scope is **people only**; earlier car and plate features were removed from the active product.

### Current default pipeline

| Step | Implementation | Key settings |
|---|---|---|
| Sampling | 5 processed frames/s per camera | `process_fps: 5` |
| Detection | YOLO11m ONNX | `imgsz: 960`, `conf: 0.3`, `iou: 0.5` |
| Tracking | ByteTrack | `track_buffer_seconds: 2.0` |
| Picture choice | Clean crops only | covered <= 20% by others, not at frame edge, top 5, at least 2 clean crops and 100 px height for confidence |
| Re-ID | `person_reid_ensemble_r2` = Intel `person_reid_retail_0277` + `osnet_ain_ours_r2`, equal weights | strict 0.35, possible 0.52, switch 0.28, margin 0.072 |
| Evidence | Geometry evidence only when a matching camera file exists | `camera_geometry: "auto"`; only plaza has one |
| Clean-up | Join identities after the run | `identity_merge: "on"`, threshold defaults to strict |
| Output | Results UI, review questions, report, exported clip | export shows one camera at a time |

### Headline results for the current default

| Metric | Current | Source and warning |
|---|---:|---|
| Cross-camera precision | **1.000** (6 of 6) | New-site footage; only 9 true links, 4 people |
| Cross-camera recall | **0.667** (6 of 9) | Same test |
| Cross-camera F1 | **0.800** | Same test |
| Purity | **1.000** | Same test |
| Rank-1 | **0.895** | MOT17 exam, 228 queries |
| mAP | **0.816** | MOT17 exam |
| d-prime | **3.54** | MOT17 exam |
| Speed | **7.37 processed FPS** | 7-camera development benchmark, 17,191 frames in 2,332 s |

The main weakness is **busy scenes and matching people across time**. On the busy plaza study set, same-minute cross-camera recall is 0.338 and minutes-apart recall is 0.214.

---

## 2. Immediate state and exact next actions

### Committed on 28 November 2026

- `min_track_seconds` setting in `src/multicam/pipeline.py`, `src/multicam/config.py`, `config/default.yaml`. Default `0` means **no behaviour change**; it only matters when an experiment sets it.
- `tools/handoff_scripts/`: analysis scripts and PDF templates, saved from a temporary folder.
- `PROJECT_HANDOFF.md`: this file.

Still deliberately **not** committed: `config/last_selection.yaml` (user UI state; never commit unless asked), root PDFs, the stale `HANDOFF.md` (11 November) and the user's `video_compressor.py`.

Tests: 72 of 72 passed before `min_track_seconds`; the 29 relevant quick tests passed after it. The full suite has not been rerun since.

**The final validation was started on 18 November but stopped when that session ended. No result exists.** The app's default is unchanged.

### Best next engineering sequence

1. Run `.venv/Scripts/python -m pytest -q` (full suite, about 12 minutes).
2. Rerun the validation: current default vs **watch 6 s + spread 8 + strict 0.32** on `--block val`. Decision rule fixed in advance: adopt only if cross-camera F1 improves and precision falls by no more than 1 point; then check once on `newsite_test`.
3. Test **watch 10 s + strict 0.32** on development minutes. It has not been run.
4. Choose one candidate before looking at validation. Current candidates are watch 6 s + strict 0.32 and watch 10 s + strict 0.32.
5. Run the chosen setting and the current default on validation minutes (`--block val`).
6. Only if it holds up, run once on `newsite_test`, make it the default, update thresholds if needed, and record **Measurement 19** in `docs/ACCURACY_LOG.md`.
7. Fix the crowd exam problem in section 4.

Commands:

```bash
# Development comparison
PYTHONIOENCODING=utf-8 .venv/Scripts/python tools/score_run.py --dataset ug_plaza_v1 --block train \
  --windows auto01,auto02,auto03,auto04,auto05,auto06,auto07 --analyse --name dev19_watch10s_strict32 \
  --config '{"min_track_seconds": 10, "crop_selection": "spread", "top_k_crops": 8}' \
  --thresholds '{"strict": 0.32}'

# Split scores for a run
PYTHONIOENCODING=utf-8 .venv/Scripts/python tools/handoff_scripts/split_score.py runs/<run> train \
  auto01,auto02,auto03,auto04,auto05,auto06,auto07

# Validation
PYTHONIOENCODING=utf-8 .venv/Scripts/python tools/score_run.py --dataset ug_plaza_v1 --block val --analyse \
  --name val_candidate --config '<same JSON>' --thresholds '<same JSON>'
```

### Most promising experiment so far

Spread pictures over several seconds and delay the live identity decision. Results below are on development minutes **that `osnet_ain_ours_r2` trained on**, so they are optimistic until validated.

Each cell is precision / recall / F1.

| Config | Cross, same minute | Cross, minutes apart | Same camera, minutes apart | Same camera, same minute | Time |
|---|---|---|---|---|---:|
| Today | .969 / .540 / .694 | .840 / .429 / .568 | .874 / .530 / .660 | .994 / .846 / .914 | 2344 s |
| `crop_refresh: on` | .969 / .547 / .699 | .842 / .435 / .573 | .875 / .532 / .661 | .993 / .851 / .917 | 2640 s |
| Decide at end, spread 8 | .931 / .751 / .831 | .641 / .677 / .659 | .727 / .683 / .704 | .968 / .830 / .894 | 2185 s |
| Watch 3 s, spread 8 | .959 / .590 / .731 | .802 / .489 / .607 | .849 / .584 / .692 | .989 / .872 / .927 | 2042 s |
| Watch 6 s, spread 8 | .964 / .674 / .793 | .810 / .545 / .652 | .855 / .641 / .733 | .991 / .888 / .937 | 2254 s |
| Watch 10 s, spread 8 | .968 / .673 / .794 | .798 / .608 / .690 | .882 / .757 / .815 | .997 / .888 / .940 | 2145 s |
| **Watch 6 s, spread 8, strict .32** | **.969 / .722 / .828** | **.823 / .625 / .710** | **.863 / .683 / .763** | **.993 / .882 / .934** | 1961 s |
| Watch 15 s, spread 8 | .959 / .589 / .730 | .774 / .514 / .618 | .869 / .720 / .788 | .995 / .878 / .933 | about 2124 s |

Do not assume "longer is always better": 15 s was worse than 10 s. Decide-at-end was rejected because live safety rules stop working: it produced chains of different people and 40 labelled pairs in the same camera at the same moment under one identity.

---

## 3. Rules from the user that must be followed

- **Accuracy first, then speed.** People only. Use the best models that do not make the laptop unusable.
- **Propose before implementing substantial changes**, unless the user already approved that line of work.
- Work on **`new-main`** and commit there. **Never merge to `main`.**
- Explain in **simple, plain English**, keeping technical terms available. Teach the values and metrics so the user can defend the work.
- **Minimise user involvement.** Batch what the user must do, give exact steps, and then work independently.
- User footage from Old Gate and Pilkington Parking is **test-only**: never train, tune, calibrate or fit on it. Keep the test instance isolated.
- The user's additional **4-camera footage must remain completely unused** until there are substantial results. It is intended as a later fresh test. Do not label or inspect it yet.
- Report results honestly, including failures and small sample sizes.
- The user wants documents to look professional and not generic. The preferred PDF style is `System_Design_Report.pdf`; its HTML source is copied to `tools/handoff_scripts/design.html`.

---

## 4. Critical corrections and traps

1. **The plaza videos are the WILDTRACK recording.** Verified 18 November: WILDTRACK exam crops match `E:\camN.mp4` at the same camera and time (frame ID x 6). Correlation reached 0.972, compared with 0.40-0.67 at the wrong time or camera. WILDTRACK labels cover the first 200 s. Our training windows `train01` (0-60 s), `auto01` (90-150 s) and `train02` (180-240 s) overlap that period. Therefore WILDTRACK is **not independent** for `osnet_ain_ours_r2`, r3, r3b or their ensembles. Intel 0277 alone is unaffected.
2. **Do not claim the default was not trained on WILDTRACK data.** The plaza footage is that recording, and research-use terms need checking.
3. **The two recognisers mostly make the same first-guess mistakes.** Held-out plaza test: both right 33, only Intel right 2, only ours right 0, both wrong 3, pair right 36. WILDTRACK: both right 170, only Intel 75, only ours 16, both wrong 139, pair 240 versus Intel 245. Wrong guesses tend to be similar clothing and often from the same camera view.
4. **Older documents contain outdated claims:** `Panel_Briefing.pdf`, `Panel_Briefing_Simple.pdf`, and `docs/PROJECT_SUMMARY_PLAIN.md` say or imply WILDTRACK is an independent exam, and that the two models make different mistakes. Correct them before external use.
5. **One-page user PDF:** `Pipeline_and_Metrics_Kasule_Ezra_Evans.pdf` still says step 1 is "via URL" and step 6 is "OSNet-AIN". The real system uses video files and Intel 0277 + OSNet-AIN. The user was warned and has not yet approved changing those lines.
6. Development minutes `auto01-07` are in `osnet_ain_ours_r2` training, so they are optimistic for that model.
7. The plaza test has been inspected several times. Treat it as a **study set**, not a pristine final exam.
8. New-site results are valuable but small. Each use makes the test less clean. Use it only after a validated decision.
9. `min_track_seconds` works only for tracks that live long enough. Short tracks are still decided when they end, where the live same-moment safety checks are weaker.
10. Do not kill all `python.exe` processes. The app servers may be running.

---

## 5. Environment and how to run

- Windows 11, Python 3.11.9, project venv: `.venv`.
- App venv intentionally has no PyTorch. Training runs on Colab or Kaggle. For local PyTorch work, use a separate environment. The temporary test venv used in the session may be deleted.
- Set `PYTHONIOENCODING=utf-8` for tools that print non-ASCII.
- Video locations:
  - Plaza: `E:\cam1.mp4` to `E:\cam7.mp4`; 1920x1080, 59.94 FPS, about 2,100 s each.
  - New site: `E:\Old-Gate 1\Dahua-NVR_ch50_20261102073014_20261102090012.mp4` (1080p, 30 FPS).
  - New site: `E:\Pilkington Parking\Dahua-NVR_ch54_20261102073003_20261102090009.mp4` (4K, 30 FPS).
  - Both new-site videos have a keyframe about every 2 s.

```bash
# Main app
.venv/Scripts/python app.py --port 8001

# Isolated new-site test instance: separate workspace and runs
MULTICAM_WORKDIR="C:/Users/who/Documents/Qoder/multicam_test_8005" .venv/Scripts/python app.py --port 8005

# Tests
.venv/Scripts/python -m pytest -q
```

The 8005 workspace is `C:\Users\who\Documents\Qoder\multicam_test_8005`. Its latest run, `run_20261118_094337` ("Second run"), was cancelled after 8,672 processed frames and can be used for export. If the app was started by an agent session, it may stop when that session ends.

Important folders:

| Path | Purpose |
|---|---|
| `src/multicam/pipeline.py` | Main analysis orchestration |
| `matching.py` | Gallery and three-level matching |
| `reid.py` | Re-ID models and `EnsembleReID` |
| `selection.py` | Crop keeper, including `spread` |
| `consolidate.py` | Post-run identity joining |
| `geometry.py` | Homography/time evidence |
| `labeling.py` | Labels, correlation clustering, exports |
| `export.py` | Evidence video |
| `inference.py`, `placement.py`, `accel.py` | OpenVINO/ONNX and device placement |
| `src/multicam/server/` | FastAPI app, jobs, replay and investigation API |
| `web/static/` | Browser UI |
| `tools/` | Benchmarks, scoring, dataset and export tools |
| `training/` | Training code and notebooks |
| `docs/ACCURACY_LOG.md` | Detailed measurements 1-18; keep updating it |
| `models/registry.yaml` | Models, licences, thresholds and status |
| `datasets/tracklets/ug_plaza_v1` | Plaza labels and tracklets |
| `datasets/reid/ug_plaza_v2` | Round-2 Market-style dataset |
| `datasets/tracklets/newsite_test` | New-site test labels only |
| `datasets/bench/dev` | Crowd bench cache |

---

## 6. Metrics and evaluation rules

- **Precision:** of links made, how many are right. Most important because a wrong link can mislead an investigator.
- **Recall:** of true links, how many were found.
- **F1:** balance of precision and recall.
- **Purity:** whether app identities contain one real person.
- **Rank-1:** first retrieval result is correct.
- **mAP:** correct matches rank highly overall.
- **d-prime:** separation of same-person and different-person distances.
- **Speed:** use processed FPS on the same footage and settings.

Targets used so far:

| Measure | Target |
|---|---:|
| Cross-camera precision | >= 0.98 |
| Cross-camera recall | >= 0.80 |
| Cross-camera F1 | about 0.88 |
| Purity | >= 0.98 |
| Same camera, minutes apart | precision >= 0.90, recall >= 0.70 |
| Crowd Re-ID | Rank-1 >= 0.75, mAP >= 0.50, d-prime >= 2.0, on a clean crowd exam |

Evaluation discipline: choose on development or validation, fix a decision rule before testing, score test sets once, and do not tune on new-site or held-back footage.

Current result tables:

| Whole app | Precision | Recall | F1 |
|---|---:|---:|---:|
| New site, cross-camera | 1.000 | 0.667 | 0.800 |
| New site, same camera, minutes apart | 0.750 | 0.500 | 0.600 |
| New site, same camera, same sample | 0.946 | 0.862 | 0.902 |
| Busy plaza, cross-camera, same minute | 0.978 | 0.338 | 0.502 |
| Busy plaza, cross-camera, minutes apart | 0.545 | 0.214 | 0.307 |

| Recogniser (Rank-1 / mAP / d-prime) | Plaza validation | Plaza test | WILDTRACK* | MOT17 |
|---|---|---|---|---|
| Intel 0277 | .905 / .932 / 4.56 | .921 / .933 / 3.46 | .610 / .336 / 1.34 | .904 / .816 / 3.50 |
| Ours r2 | 1.000 / .962 / 4.69 | .868 / .839 / 3.21 | .463 / .242 / 1.14 | .737 / .609 / 2.85 |
| **Default pair** | 1.000 / .980 / 5.00 | .947 / .940 / 3.65 | .598 / .343 / 1.37 | .895 / .816 / 3.54 |
| 0277 + SOLIDER | 1.000 / .953 / 4.77 | not run | .628 / .359 / 1.40 | .912 / .830 / 3.61 |
| 0277 + r2 + SOLIDER | 1.000 / .992 / 5.13 | not run | .598 / .356 / 1.40 | .899 / .827 / 3.61 |
| Pair with r3 | .952 / .952 / 4.71 | not recorded | .625 / .359 / 1.50 | .912 / .823 / 3.66 |
| Pair with r3b | .952 / .962 / 4.98 | not recorded | .595 / .342 / 1.42 | .904 / .821 / 3.66 |

\*WILDTRACK is not independent for models trained on plaza footage.

---

## 7. Full project history

### Baseline: 10-11 November

- Built an ONNX multi-camera tracker with a click-to-track web app, replay, charts, model management and tests.
- Early scope included people, cars and plates. Scope later narrowed to people.
- First full 7-camera, 35-minute run: `run_20261111_152918`, YOLO11n at 480, **4.06 hours**, 5.03 FPS.

### Speed optimization: 11-12 November

- Added Intel iGPU support through OpenVINO and automatic CPU/iGPU/NPU placement.
- Restructured processing into parallel stages: per-camera readers, background Re-ID worker, background writer, motion gate, and no further crop collection after identity decision.
- Hardware video decoding: 22 ms to about 2.7 ms per 1080p source frame.
- Keyframe-only decoding when keyframes are frequent enough: 30 s of 1080p60 from 13.5 s to 0.9 s.
- 7 cameras x 30 s benchmark: 246.9 s old, 76.0 s new on CPU, 30.0 s with iGPU.
- Full 7-camera run with small detector later reached 52 minutes, 20.94 FPS (`run_20261112_150328`), analysing about 11% fewer frames.

Current decoding bottleneck on the new site: 1080p decode 63 ms per analysed frame; 4K Pilkington 207 ms, longer than detector time (165 ms). Keyframe shortcut is not used there because keyframes are every 2 s.

### Reliable tracking: 12 November

Problem: a selected man's ID ended on a woman. 13,696 tracks had collapsed into 104 identities. Changes: stronger detector, Intel Re-ID, clean-picture rules, anchors, strong/possible/new levels, calibrated thresholds, busy-elsewhere rule, clothing clash, swap check.

Detector benchmark, agreement with YOLO11x@1280 on 140 frames:

| Detector | Precision | Recall | F1 | Recognisable people found | ms/frame |
|---|---:|---:|---:|---:|---:|
| YOLO11m@960 | .927 | .880 | .903 | 94.2% | 142 |
| YOLO11s@1280 | .863 | .899 | .881 | 94.6% | 106 |
| YOLO11m@800 | .945 | .820 | .878 | 89.9% | 114 |
| YOLO11s@960 | .943 | .777 | .852 | 86.0% | 52 |
| YOLO11m@640 | .962 | .720 | .824 | 82.0% | 54 |
| YOLO11s@640 | .960 | .657 | .780 | 76.4% | 28 |
| YOLO11l@640 | .981 | .628 | .766 | 75.0% | 68 |
| YOLO11s INT8@960 | .827 | .697 | .757 | 79.8% | 61 |
| YOLO11n@640 | .975 | .528 | .685 | 65.5% | 27 |

Same-camera Re-ID benchmark chose Intel 0277 (d-prime 10.80). Old `osnet_x0_25` accepted 17.2% of different-person pairs at threshold 0.4.

### Labels and training: 13-14 November

- Built labelling UI and dataset exports.
- Plaza labels contain 2,597 tracklets, 21 windows, 2,664 pair answers, 133 re-checks.
- Split by time with gaps. Windows: `train01-08`, `auto01-07`, `val01-03`, `test01-03`. Training range 0-22 min, gap, validation 24-28 min, gap, test 30-35 min.
- Final round-2 data: 263 training people, 22,604 pictures; validation 50 people; test 38 people; 75 people removed by leak checks.
- Correlation clustering replaced transitive "same" chains. Human answers were 97% self-consistent; remaining questions fell 2,006 to 487.
- Round 1 fine-tuned OSNet-AIN; test got worse (mAP .815 to .742).
- Adapter layer on Intel 0277 improved retrieval but cut app links 42 to 12; rejected.
- Round 2 with distillation: test mAP .827 to .839. Selected `r2_h15_distill` as `osnet_ain_ours_r2`.
- Training recipe: OSNet-AIN x1.0 MSMT17 start, train `conv4,conv5`, lr 3e-4, P16 x K4, distillation 1.0, 256x128.

### Cross-camera improvements: 14 November

- Camera geometry: homographies from labelled simultaneous views, same-moment and walking-speed evidence. It helped development but was **not proven** on test.
- Post-run identity joining: small safe gain.
- Equal-weight ensemble: became default after winning on new site.
- New-site labelled test: 109 pieces, 51 people, 4 cross-camera people.
- Added isolated port 8005 instance and sequence-style exported video.

### Crowd work: 14-16 November

- Round 3: plaza + WILDTRACK training people + MOT20, 2,489 people, 61,413 pictures, Kaggle T4. Improved WILDTRACK scores but hurt plaza and new-site results. Not adopted.
- Round 3b: `--own-share 0.5` balanced batches. Landed between r2 and r3. Not adopted.
- MOT17 exam added: first and second halves of each video are treated as two cameras; 427 people, 228 queries, 3,832 gallery images.
- CLIP-ReID rejected: plaza mAP .63-.67, WILDTRACK mAP .157.
- SOLIDER Swin-Small exported with `tools/export_solider.py`; good alone on plaza but no meaningful crowd win and about 18x slower. Not adopted.
- `tools/crowd_bench.py` showed spread pictures work much better than sharpest pictures: 5 spread d-prime 5.00 versus 4.15 for current best-5 selection on same-minute development pairs.
- Added `CropKeeper("spread")`, optional `crop_refresh`, and `keep_last_descriptions`.
- Tested looser joining thresholds; rejected because minutes-apart precision falls.

### Reports created

Root PDFs include `Panel_Briefing.pdf`, `Panel_Briefing_Simple.pdf`, `System_Explained_Simply.pdf`, and the one-page `Pipeline_and_Metrics_Kasule_Ezra_Evans.pdf`. See section 4 before reusing their claims.

---

## 8. Datasets

| Dataset | Use | Status |
|---|---|---|
| Plaza / `ug_plaza` | Main labels, training, validation, test study | Same recording as WILDTRACK |
| First try | Early detector and Re-ID choices | Our earlier 7-camera footage |
| New site | Test only | Do not train or tune |
| WILDTRACK | Round 3 training and held-out people | Exam not independent for plaza-trained models |
| MOT20 | Round 3/3b training | Non-commercial; crowd-trained models not adopted |
| MOT17 | Independent exam | Same-camera time-gap task, easier than cross-camera |
| MSMT17 | Pretraining behind OSNet-AIN and SOLIDER | Research/non-commercial considerations |
| Market-1501 | Behind CLIP-ReID | Candidate rejected |
| PRW | Considered | Dropped: no reliable official source |
| 4-camera footage | Future fresh test | Keep unused |

Cloud material: Google Drive folder `MyDrive/reid` has notebooks and prepared zips such as `round3_wildtrack.zip` and `round3_mot20.zip`; Kaggle uses private dataset `round3-crowds`.

---

## 9. Models in `models/registry.yaml`

- Default: `person_reid_ensemble_r2`.
- Single recognisers: `person_reid_retail_0277`, `osnet_ain_ours_r2`, `osnet_ain_ours_r3`, `osnet_ain_ours_r3b`, `solider_swin_small_msmt17`, `clip_reid_vitb16_market_*`.
- Experimental ensembles: `person_reid_ensemble_r3`, `person_reid_ensemble_r3b`, `person_reid_ensemble_solider`, `person_reid_ensemble_r2_solider`.
- SOLIDER needs `gpu_precision: f32`; OpenVINO's f16 iGPU compile crashes.
- Licence notes: YOLO11 AGPL-3.0; Intel 0277 Apache-2.0; OSNet MIT; ByteTrack MIT; public datasets and pretrained weights may impose research/non-commercial limits. Commercial use needs review.

---

## 10. Future plan, in priority order

1. **Finish and validate the waiting-time work** from section 2.
2. **Create a clean crowd exam.** Options: retrain without WILDTRACK's first 200 s and keep held-out people clean; or use a truly independent multi-camera crowd dataset. Keep MOT17 as an extra independent check.
3. **Reduce chain mistakes.** Add explicit time-overlap checks for decisions made after a track ends, and prevent identity drift when long-term references accumulate.
4. **Improve minutes-apart precision**, currently the riskiest error type.
5. **Handle partial bodies:** compare visible regions when people are occluded. The bench showed only 9% of development pictures are covered by someone in front, so measure carefully.
6. **Handle brief tracks** that cannot be watched for several seconds.
7. **Decode 4K more efficiently:** test hardware decoding to a smaller detector stream while preserving detail for Re-ID crops; measure speed and accuracy.
8. **Investigate geometry's lower same-minute recall** on the test/study set.
9. **Build a repeatable optimization benchmark:** same clips, original versus current, speed, RAM, CPU and accuracy.
10. **Add a metrics scoreboard to the app:** precision, recall, F1, purity, Rank-1, mAP, d-prime and FPS.
11. **Use the 4-camera footage only after substantial results**, labelled as test-only.
12. Correct older reports and prepare the supervisor report.

---

## 11. Practical implementation notes

- `tools/score_run.py --analyse` runs the app and scores labelled windows. `--config` supplies pipeline overrides, and `--thresholds` overrides registry thresholds for an experiment. Lowering `strict` also lowers the default identity-merge threshold.
- `top_k_crops`, thresholds and many model settings are managed by `config.py`; add new user-facing analysis keys to `MANAGED_KEYS` when they must come from defaults.
- YAML values such as `"off"` must stay quoted, otherwise YAML may turn them into booleans.
- Ensemble registry entries use `member_weights`; `weights` is the model file path key.
- For large public zips, use `open_zip` in `training/prepare_public_crowds.py`; WILDTRACK's macOS zip stores positions incorrectly past 4 GB.
- Training supports resume and in-epoch checkpoints. CPU training for round 3 was estimated at 100-140 hours, so use a GPU.
- Exported ONNX Swin models need dynamic batch checks; `tools/export_solider.py` contains the fixes.
- PDFs matching the report style are made from HTML with headless Chrome. Use project fonts in `web/static/fonts`. If a shell heredoc fails because of apostrophes, write the file directly.
- Before publishing a metric, say which dataset it came from and whether that dataset is independent.

---

## 12. Prompt to give the next LLM

> You are taking over the Multi-Camera Tracker project. Read `PROJECT_HANDOFF.md` first, then inspect the repository and `docs/ACCURACY_LOG.md`. Follow the user rules exactly. Work on `new-main`, never merge to `main`, keep new-site footage test-only, leave the 4-camera footage unused, and do not commit `config/last_selection.yaml`. Start by checking `git status`, running tests, and continuing the validated waiting-time experiment. Explain results in simple English, separate measured facts from estimates, and do not reuse the outdated WILDTRACK or "different mistakes" claims.
