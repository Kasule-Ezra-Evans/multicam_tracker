# Training our own Re-ID model: the full path, and your part in it

Steps marked **YOU** need a person: they are where your judgement and your
accounts are required. Everything else is automated.

| # | What | Who | Time | Why it matters |
|---|---|---|---|---|
| 0 | Permission to use the footage for training | **YOU** | – | It shows real people; training uploads crops to Google Drive (Uganda Data Protection and Privacy Act, 2019). Get it in writing from the footage owner. If the footage is the public WILDTRACK dataset, read its terms instead. |
| 1 | Cut tracklets from the footage (test, validation, training windows) | app | ~1.5 h, background | `python tools/make_tracklets.py --name ug_plaza_v1` |
| 2 | Answer the questions for the **3 Test windows** in *Label people* | **YOU** | ~5–10 min per window (about 50 questions) | These are the answer key: every accuracy number we report depends on them being right. |
| 3 | Score the app against them (step 2 of the plan) | app | ~15 min | `python tools/score_run.py --dataset ug_plaza_v1 --analyse` → the app's real cross-camera precision / recall / F1 |
| 4 | Same for the **2 Validation** and **8 Training** windows | **YOU** | ~5–10 min each, in sessions | The model learns only from what you label. |
| 5 | *Lookalike check* tab: decide the shown pairs | **YOU** | ~10 min | Joins the same person across training windows; removes people who appear in both training and test (a leak would fake a good score). |
| 6 | Export, score the baselines on validation | app | 2 min | *Export training set* button, then `python tools/eval_reid_dataset.py --data datasets/reid/ug_plaza_v1 --split val` |
| 7 | Pack, upload one zip to Google Drive, run the Colab notebook | **YOU** (your Google account) | ~10 min of clicks, then 1–3 h of GPU | `python tools/pack_for_colab.py --dataset ug_plaza_v1`, upload to `MyDrive/reid/`, open `training/colab_train.ipynb` |
| 8 | Read the curves, choose the next experiment (e.g. lower learning rate) | **YOU** (I explain) | – | This is the "what values did you change and why" part of your report. |
| 9 | Final test, once; bring `osnet_ours.onnx` back; compare | **YOU** + app | 15 min | The before/after result you present. |

## How labelling works (one question at a time)

Open *Label people*. The page shows **one task** (a window) and **one
question** at a time, with pictures on the left and on the right:

> **Is the person on the right the same as the person on the left?**

| Answer | Key | Use it when |
|---|---|---|
| Same person | Y | you are sure it is the same person |
| Different people | N | you are sure it is someone else |
| Can't tell | U | you are not sure (it keeps them apart, which is always safe) |
| Right picture is unusable | J | half a person, two people in one picture, or not a person |
| Undo | Z | you pressed the wrong button |

The app chooses the questions, applies your answers, and finishes the window
by itself when the questions run out. Then press *Start the next task*.
Order: the 3 Test windows, then the 2 Validation windows, then the 8 Training
windows.

Rules that keep the numbers honest:
- Look at clothes, bags, hair, shoes and build; ignore camera angle and light.
  Never faces (the system does not use them).
- When unsure, **Can't tell**. A missed link costs a little; a wrong "same"
  teaches the model a mistake.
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
