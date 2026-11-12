# Training our own Re-ID model: the full path, and your part in it

Steps marked **YOU** need a person: they are where your judgement and your
accounts are required. Everything else is automated.

| # | What | Who | Time | Why it matters |
|---|---|---|---|---|
| 0 | Permission to use the footage for training | **YOU** | – | It shows real people; training uploads crops to Google Drive (Uganda Data Protection and Privacy Act, 2019). Get it in writing from the footage owner. If the footage is the public WILDTRACK dataset, read its terms instead. |
| 1 | Cut tracklets from the footage (test, validation, training windows) | app | ~1.5 h, background | `python tools/make_tracklets.py --name ug_plaza_v1` |
| 2 | Label the **3 Test windows** in *Label people* | **YOU** | ~15–25 min per window | These are the answer key: every accuracy number we report depends on them being right. |
| 3 | Score the app against them (step 2 of the plan) | app | ~15 min | `python tools/score_run.py --dataset ug_plaza_v1 --analyse` → the app's real cross-camera precision / recall / F1 |
| 4 | Label the **2 Validation** and **8 Training** windows | **YOU** | ~15–25 min each, in sessions | The model learns only from what you label. |
| 5 | *Lookalike check* tab: decide the shown pairs | **YOU** | ~10 min | Joins the same person across training windows; removes people who appear in both training and test (a leak would fake a good score). |
| 6 | Export, score the baselines on validation | app | 2 min | *Export training set* button, then `python tools/eval_reid_dataset.py --data datasets/reid/ug_plaza_v1 --split val` |
| 7 | Pack, upload one zip to Google Drive, run the Colab notebook | **YOU** (your Google account) | ~10 min of clicks, then 1–3 h of GPU | `python tools/pack_for_colab.py --dataset ug_plaza_v1`, upload to `MyDrive/reid/`, open `training/colab_train.ipynb` |
| 8 | Read the curves, choose the next experiment (e.g. lower learning rate) | **YOU** (I explain) | – | This is the "what values did you change and why" part of your report. |
| 9 | Final test, once; bring `osnet_ours.onnx` back; compare | **YOU** + app | 15 min | The before/after result you present. |

## How to label well (the rules that make the numbers honest)

- **Check every card before pressing "Window done".** The app's first guess is
  made by the current model; accepting it unchecked would make the test favour
  that model and teach the new model its mistakes.
- **When unsure, keep people apart.** A missed link costs a little recall; a
  wrong link teaches the model that two people are one.
- Use clothes, bags, hair, build, shoes. Not faces (the system never uses them).
- **Not usable** = half a person, two people in one picture, not a person.
- Test windows first: they are the answer key.
- Never look at test scores to decide training settings; decide on validation.

## Files

| Path | What |
|---|---|
| `datasets/tracklets/<name>/` | tracklets, your labels (`labels.json`), cached vectors. Git-ignored: personal data. |
| `datasets/reid/<name>/` | exported dataset (train / val / test, Market-1501 layout) |
| `datasets/colab_<name>.zip` | the one file to upload to Google Drive |
| `MyDrive/reid/runs/<RUN>/` | checkpoints (`last.pth`, `best.pth`), `history.csv`, `summary.json`, `osnet_ours.onnx` |

## If Colab disconnects

Reconnect and run all cells again. Training continues after the last finished
epoch (`last.pth` holds the model, the optimizer, the learning-rate position,
the epoch and the best score so far).
