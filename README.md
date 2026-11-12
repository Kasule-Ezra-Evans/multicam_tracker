# multicam_tracker

A local, offline research toolkit that detects, tracks and re-identifies
**people** across several camera videos. You select a person by **clicking them
in a paused video** (no reference images needed); they keep one global ID
across all cameras, and the results show only what the app is confident about,
with uncertain sightings kept apart for a human to check.

Accuracy comes first: the models are the most accurate ones *measured on real
footage* that still run comfortably on an ordinary laptop, and every accuracy
decision is recorded with its numbers in [docs/ACCURACY_LOG.md](docs/ACCURACY_LOG.md).
(Car and number-plate tracking were removed on 2026-11-12 to focus on people.)

Everything runs on your machine through a browser UI served by a FastAPI app.
Inference uses **ONNX Runtime or OpenVINO + OpenCV + NumPy — no PyTorch is
required to run the app** (see Decisions). On a laptop with an Intel integrated
GPU the models and video decoding use it automatically; otherwise everything
runs on the CPU. Nothing is uploaded anywhere.

## Install

Python 3.10 or 3.11.

Windows (PowerShell or Git Bash):

```
python -m venv .venv
.venv\Scripts\activate        # Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
```

Linux / macOS:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional extras (not needed to run): `requirements-openvino.txt` (NNCF, to make INT8 models with
`tools/quantize_models.py`), and
`requirements-training.txt` (PyTorch/Ultralytics, only for the training and
export scripts).

## Quick start

```
python app.py
```

Open http://127.0.0.1:8000 (use `--port` to change). Then in the browser:

1. **Cameras** — upload one video per camera.
2. **Who to follow** — pick a camera, play, **pause** on a clear frame and
   click the person. Repeat for every person you care about. Each click creates
   a target with a global ID and several pictures of them.
3. **Settings / Analyse** — the models are fixed (measured best); press *Start*.
4. **Replay** — load the run: multi-camera grid on one timeline, boxes coloured
   by global ID, trails toggle, ID filter, identity table, graphs and summary.
5. **Models** — see weight statuses, download missing weights, add your own.
6. **Compare** — run an experiment YAML over the same videos.

Command line equivalents:

```
python run.py --self-test                       # synthetic end-to-end proof
python run.py --interactive                     # text menu from the registry
python run.py --cameras config/cameras.yaml --detector yolo11n --tracker ocsort
python manage_models.py list | download --all | verify
python compare.py config/experiments/tracker_comparison.yaml
python evaluate.py --run runs/<name> --ground-truth ground_truth
python view.py                                  # opens the web replay viewer
```

## Interface ("Studio" design)

A calm light workspace in the caramel / cream / espresso palette: a sidebar with
the workflow in order (Footage, Who to follow, Settings, Analyse, Investigate)
and the research tools apart (Compare settings, Model library). Fraunces is used
for headings, Inter for text and Inconsolata for times and numbers. Fonts are
bundled, so nothing loads from the internet. Status is shown in words with
muted colours (confirmed, check, not this person). Each case has a link
(`#investigate/<analysis>/<id>`) that opens it directly. The stylesheet is
Tailwind, compiled to `web/static/tailwind.css`:

    npx tailwindcss@3.4.17 -c web/build/tailwind.config.js -i web/build/input.css -o web/static/tailwind.css --minify

## Smooth, digestible playback

Results and the live view use one **smooth player** (`web/static/player.js`):

- **Real video, not snapshots.** The browser plays the original recording with
  its own hardware decoder at full frame rate. The server sends only the
  selected person's boxes, a few KB.
- **Gliding boxes.** Boxes are interpolated between the analysed frames, eased,
  and faded in and out, so they move continuously instead of jumping.
- **A director, not instant switching.** Sightings become chapters. Each camera
  stays on screen for at least 4 s. When the person is visible in 2-4 cameras
  at once, those cameras sit side by side and slide in and out smoothly. Brief
  glimpses don't interrupt. Dead time between cameras is skipped with a short
  chapter card ("Camera 1 → Camera 3 · off camera 12 s"), which also hides
  video seeking. A still picture of the right moment shows until the video has
  drawn its frame.
- **Queued live view.** During an analysis only finished chapters are played,
  in order at a steady 1×, a little behind the analysis. It waits calmly
  ("Waiting for the next sighting") instead of blinking. The analysis writes
  only the selected people's boxes (`live_boxes.csv`) instead of preview
  pictures.
- **Visual summary.** An animated Journey strip shows the person's picture at
  each camera, joined by moving connectors with the time off camera. Timeline
  bars grow in, and a playhead follows the video. Motion is switched off for
  users who ask their system for reduced motion.

## Selecting people in crowds

A click is checked on the **exact frame on screen** with a dedicated
**high-resolution selection detector** (picture size 1280, confidence 0.15,
about 0.1 s for one frame on the iGPU). The analysis may use 480 for speed;
on a crowded 1080p plaza that size finds about a third of the people (13 of 36
on our test frame). The selection detector finds all 36. If nothing is under
the click, the app zooms into the area around it and looks again. If that
also fails (people mostly hidden), **Draw a box** lets you drag a box around
them. After selecting, the app checks whether the analysis settings would
see this person. If not (too small or far away), it offers to raise the
**detector picture size for that camera only** (step 1, camera card), so other
cameras stay fast. Selected frames are cached, so hovering then clicking costs
one decode.

Analyses can be **paused and resumed** (step 4 or the live view). While
paused, the camera readers and detectors stop by themselves (bounded queues),
so the CPU and iGPU are free. Paused time is not counted in the speed figures.

The live view **follows only your selection**. Cameras where a selected person
is visible get a picture with a box on them only, about twice a second. A
camera stays on screen for a few seconds after they leave it, so the view does
not flicker. New pictures replace old ones only after they have fully
downloaded, so nothing blinks. Other cameras get a plain overview every 15 s.

**Experimental tools** (tick *Show experimental features* in step 3, advanced
settings): head count over time per camera; zones drawn on a camera with
who entered, for how long, and loitering flags; a floor-plan picture with the
cameras placed on it and a case's route drawn as arrows; and **focused
re-analysis**, which re-reads only the minutes around one person's sightings,
in every camera, at more detail (e.g. 10 fps, size 960), seeded with their
appearance.

## How click-to-track works

A click is mapped to the detector box under the cursor on that frame (high
resolution, with a zoomed second look in crowds, or a hand-drawn box). The app
also follows that box one second before and after the click and keeps up to
four extra pictures of the person (only when nobody overlaps them), so the
person starts with several poses. All of them become **anchors**: reference
pictures that are never thrown away. During a run they are re-embedded with the
run's own Re-ID model, so a selection made with another model still works.

## How identities are decided (accuracy rules)

1. **Clean pictures only.** A crop is used to describe a person only if no other
   person's box overlaps it and it is not cut by the picture edge.
2. **Enough evidence.** A track is decided once it has at least 3 clean pictures
   and the person is at least 100 px tall; otherwise it waits until it ends and
   can never be a confident link.
3. **Three levels.** `strong` (distance below the model's calibrated strict
   threshold, clearly closer than any different-looking person, no clothing
   clash), `possible` (below the possible threshold: shown as "Is this the same
   person?" for a human), or `new`. Only strong links teach an identity new
   views, so one wrong guess cannot snowball.
4. **Common sense.** One person cannot have two tracks in one camera; a person
   being seen right now in another camera only takes strong links; warm vs cool
   clothing colours never give a strong link; pictures a reviewer rejected act
   as "not this person" examples.
5. **Swap check.** The selected people's tracks are re-checked about once a
   second. If the picture stops looking like them twice in a row (the in-camera
   tracker jumped to someone else in a crowd), the track is cut there and the
   new part gets its own decision.
6. **Honest results.** The journey, smooth player, live view and exports use
   only confident or reviewer-confirmed sightings.

## Models

There is no model menu: the app uses the models that measured best (see
[docs/ACCURACY_LOG.md](docs/ACCURACY_LOG.md) and `comparisons/*.json`).

| Role | Model | Why |
|---|---|---|
| Find people | YOLO11m at 960 px | finds ~94% of recognisable people (>= 100 px) vs 65% for YOLO11n at 640 px |
| Follow in one camera | ByteTrack + appearance swap check | motion tracking; appearance re-checks catch swaps |
| Recognise across cameras | Intel person-reidentification-retail-0277 | best separation of different people on our footage (d′ 10.8 vs 6.8 for the old osnet_x0_25); thresholds calibrated on our own cameras |

`models/registry.yaml` records every model with weight source, trained-on
dataset, licence and status. The Compare page can still put models side by
side for research.

```
python manage_models.py list
python manage_models.py verify
python manage_models.py add --type reid --name my_reid --arch osnet_ain_x1_0 --weights m.onnx --trained-on my_cameras
```

### Measuring and calibrating on your own footage

```
python tools/detector_benchmark.py             # detectors vs a YOLO11x@1280 "teacher"
python tools/make_tracklets.py --name first_try   # clean single-person tracklets -> datasets/ (git-ignored)
python tools/reid_benchmark.py --tracklets datasets/tracklets/first_try
```

`training/export_osnet.py` turns an OSNet checkpoint (the author's public ones
or our own fine-tuned ones) into ONNX for the app; `training/osnet/` holds the
MIT-licensed OSNet architecture used for training.

## Training our own Re-ID model

Full path, with what needs a person and why: [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

1. `tools/make_tracklets.py` cuts the footage into clean single-person pieces in
   separate **train / validation / test time blocks** (gaps between them).
2. **Label people** (Research section of the app): the app proposes who is who
   per one-minute window, a person corrects it; a lookalike check joins people
   across windows and removes anyone who appears in both training and test.
3. *Export training set* writes a Market-1501-style dataset (`datasets/reid/`).
4. `tools/score_run.py --analyse` scores the app against the labelled test
   windows (cross-camera precision / recall / F1): the answer key.
5. `tools/pack_for_colab.py` + `training/colab_train.ipynb` fine-tune OSNet-AIN
   on a free GPU (`training/train_osnet.py`: classifier warm-up, cross-entropy +
   triplet loss, validation every epoch, checkpoints on Google Drive with
   automatic resume, test scored once at the end, ONNX export).
6. `tools/eval_reid_dataset.py` compares the off-the-shelf and our model on the
   same test people with the same metric code.

## Datasets

- **Your own footage** (main source from now on): `tools/make_tracklets.py`
  cuts clean single-person tracklets; you link tracklets of the same person
  across cameras to make a training set. It is footage of real people: keep it
  local (git-ignored), get the footage owner's permission, and respect the
  Uganda Data Protection and Privacy Act 2019.
- **Market-1501 / MSMT17** (public person Re-ID): obtain from their authors and
  read their terms. The public OSNet weights we use were trained on MSMT17.

Training needs an NVIDIA GPU (free: Google Colab or Kaggle). The trained
weights are exported to ONNX and run here on the iGPU/CPU like any other model.

## Running modes

- `benchmark` (default): no window, buffered logs, system sampler; use these
  numbers for reports.
- `inspection`: live OpenCV window with boxes/IDs and a trails toggle (key T).
  Timings include display overhead; detailed graphs live in the web Replay tab.

### Performance on an ordinary laptop

The pipeline is built for an ordinary computer such as a ThinkPad T14 (Intel
Core Ultra: a few performance cores, several efficient cores, an integrated
GPU with a hardware video decoder, an NPU). No discrete GPU or CUDA is used.

Stages and where they run:

| Stage | Runs on | Notes |
|---|---|---|
| Video decode | iGPU hardware decoder (`hw_decode: auto`), one reader thread per camera | Software H.264 1080p costs ~22 ms CPU per *source* frame; hardware ~2.7 ms. Every source frame must be decoded even when only 5/s are analysed. |
| Detector resize/blob + motion score | camera reader threads, in parallel | 16:9 frames go in as 480x288 (`rect_inference`), not a 480x480 square. |
| Detector | iGPU via OpenVINO (`device: auto`), else CPU ONNX Runtime | 2 calls in flight on the iGPU; OpenVINO `LATENCY` mode (the `THROUGHPUT` hint was ~100x slower on this driver). |
| Motion gate | analysis thread decision | Skips the detector for a camera with nobody tracked and an unchanging picture; keep-alive detection every 2 s. |
| Tracking, crop keeping | one analysis thread, global timestamp order | Light work only. People stop collecting crops once identified. |
| Re-ID (and swap checks) | one background worker | Crops of all ready tracks are embedded in one call; OSNet's fixed batch of 16 is re-declared flexible (3 crops cost 3, not 16). |
| CSV, embeddings, thumbnails, progress.json | one background writer | `system.csv` and `progress.json` are written during the run. |

Measured on 7 cameras x 30 s of 1080p60 footage, `first try` settings (5 fps,
imgsz 480, people + cars, plates on), Intel Core Ultra 5 125U, while another
analysis was using the CPU: old pipeline **246.9 s** (4.3 frames/s); new
pipeline on CPU only **76.0 s**; new pipeline with iGPU **30.0 s** (35 frames/s,
1.01x real time for all seven cameras together).

#### Automatic device placement (CPU, iGPU and, only if present, NPU)

Nothing has to be chosen. At the start of a run the app looks at what the
computer has. The CPU is always there. Most laptops have an Intel iGPU. Only
some (Intel Core Ultra and newer) have an NPU, so the NPU is used **only if
OpenVINO reports one and a test compile of the actual model succeeds on it**.
Each selected model is timed once on every usable device (cached per
computer in `models/.ov_cache/placement.json`). Models are then assigned so
that the busiest device is as little loaded as possible. The CPU keeps the
branching work it is best at: tracking, matching, crop scoring, motion checks,
colour conversion and logging. Video decoding uses the iGPU's media engine.
`summary.json` records the placement and the measured times. Measured on an
Intel Core Ultra 5 125U (ms per call):

| Model | CPU | iGPU | NPU |
|---|---|---|---|
| YOLO11n 480x288 | 37 | 7.2 | 6.6 |
| YOLO11s 480x288 | 195 | 50 | 15 |
| person Re-ID, 8 crops | 49 | 17 | 20 |
| plate detector 640 | 209 | 85 | 21 |

`device: cpu` (and `gpu`/`npu`) still exist **for experiments only**, so Compare
can measure how much the accelerators help on a given machine.

#### Keyframe-only decoding

`decode_strategy: auto` scans each video's packet headers (no decoding). If
keyframes come at least 0.75x as often as the requested frames per second,
only keyframes are decoded, with PyAV on the iGPU. Keyframes decode
independently, so the frames in between are never touched. 30 s of 1080p60
took 0.9 s instead of 13.5 s. Keyframes are also the sharpest frames. The
real sampling rate used per camera (for example 4 fps when 5 were requested
and keyframes come every 0.25 s) is recorded in `summary.json` and used for
the tracker's timing. Many NVR recordings only store a keyframe every 1-2 s.
For those, the app automatically decodes every frame (iGPU) as before.
`keyframes` and `frames` force one strategy.

#### Reproducible results

Re-ID runs on a background worker. Each result is applied at
a fixed analysis step (`reid_apply_lag_frames`, default 30), waiting if it is
not ready. The same video and settings therefore give the same identities on
every run, whatever the device speed. That is essential when runs are compared.
`person_id_timing` is `early` (decide after `min_track_frames`) or `at_end`
(decide when the person leaves, from their best crops over the whole track).

Other settings: `motion_gate`, `motion_threshold`, `motion_keepalive_seconds`,
`camera_workers` (detector calls in flight), `gpu_precision` (f16 | f32),
`hw_decode`, `opencv_threads`, `decoder_threads`, `prefetch_frames`. Without
OpenVINO everything runs on the CPU, and without PyAV every frame is decoded
with OpenCV. Only one analysis or comparison runs at a time; later ones wait in
a `queued` state.

#### Finding the fastest settings that are still accurate

1. Run a careful reference analysis on a short stretch of footage.
2. In Results, use **Check & correct IDs**. Choose a window (e.g. 2 minutes).
   Every track starts with the ID the app gave it; only fix the mistakes (same
   label = same real person, `-` = not a person). Saving writes
   `ground_truth/<name>/`.
3. In Compare, choose that set under *Score accuracy against*. Every option
   gets IDF1, detection recall and the wrong-link rate next to its speed, and
   the best speed/accuracy trade-offs are marked. Runs at other frame rates are
   lined up with the reference frames by timestamp.

Compare can vary: detector, person Re-ID, tracker, frames per second, detector
picture size, compute device, frame sampling, ID timing and the motion gate.

**Matching thresholds are model-specific.** With `osnet_x0_25`, two unrelated
crops scored a cosine distance of about 0.29, which is below the default
`match_threshold` of 0.4. That explains heavy merging of different people.
Intel's person Re-ID models separated the same pair at 0.69-0.78. Tune the
threshold per model with a ground-truth set (`evaluate.py` includes a threshold
sweep).

#### Model catalogue

The analysis menus list only models that can run. The Models page groups the
rest: *can be downloaded*, *needs exporting on a PyTorch machine*, *needs
training first*. Ladders available on an ordinary laptop without PyTorch:

- Detectors: `yolo11n`, `yolo11s`, `yolo11m` (download), `yolo11l/x`
  (download, heavy), plus `yolo11n_int8` and `yolo11s_int8`.
- Person Re-ID: `osnet_x0_25` and Intel's `person_reid_retail_0288` (smallest)
  to `_0277` (largest); OpenVINO IR, Apache-2.0.
- INT8 versions are made on your machine with `python tools/quantize_models.py`
  (needs `pip install -r requirements-openvino.txt`). It calibrates on frames
  from your own videos, checks the INT8 output against the original
  (`models/int8_report.json`), and registers the result.
- INT8 is not used for the detector any more: on our footage it lowered
  precision from 0.94 to 0.83 and was not faster on the iGPU
  (`comparisons/detectors.json`).

## Logs and metrics

Each run writes `runs/<name>/`: `manifest.json`, `frames.csv`, `system.csv`,
`tracks.csv`, `identities.csv` (with link level and reason), `track_embeddings.csv`,
`jobs.csv` (one row per background Re-ID job, swap check or split), `progress.json` (live
state, updated every second), `crops/` (if `save_crops`), `summary.json`.
`summary.json` carries wall time, process CPU time, frames
read/processed/skipped/motion-gated, throughput, `timeline_speed` (media
seconds per wall second; 1.0 = real time), per-stage times, the serial
analysis-thread latency, Re-ID worker totals, CPU/RAM over time, peak RAM,
the device each model ran on, whether hardware decoding was active, plus model
provenance (sha256 + weight source).

Stage columns in `frames.csv`: `decode` and `preprocess` run in the camera
reader threads, `detect` in detector workers, and `person_reid` on the background worker (logged on the
frame where their results were applied). These run in parallel, so do not add
them up. The serial path is `queue_wait + track + crop_score + matching +
logging`. `decode` includes the skipped-frame grabs.

## Investigation (post-incident analysis)

Results open on the **Investigation** tab, written for security staff:

- **Live view while the analysis runs:** progress per camera, speed vs real
  time, a picture from every camera with its boxes (refreshed every ~2 s),
  people as they are identified, and the latest sightings of whoever you
  selected.
- **Who you selected:** the full frame where you clicked (box drawn) and the
  crop, next to the best match found in every camera with its confidence. A
  clear warning appears if the selection was never matched.
- **Everyone found:** filter by camera, time window, number of cameras,
  approximate top / trousers colour, uncertain matches only, or your
  selections only.
- **Case view for one person:** presence timeline per camera (hatched =
  uncertain), route with time in each camera, every sighting with how it was
  matched, **Confirm / Not this person** (if chosen before the analysis:
  *Let me confirm or reject matches*), **More like this** (search every
  sighting by appearance, then *Add to #ID*), **Seen together with**, a
  **follow player** that plays only the moments they are visible and shows
  side-by-side cameras when they are in two at once, **Export video** (MP4
  with boxes and captions, iGPU encoder) and a printable **case report**
  (images, timeline, route, every sighting with review status, settings,
  SHA-256 fingerprints of exported clips and, on request, of the source
  videos).
- **Clock time:** taken from the video's metadata when present. Otherwise
  type the recording start per camera in step 1. Without it, times are shown
  as time into the clip.

Reviews (`reviews.json`) override the automatic identities everywhere: lists,
timelines, the follow player, exports and reports.

How it stays light: when a run finishes, a small SQLite index
(`index.sqlite`) and binary appearance vectors (`embeddings.f32`) are written.
Every screen asks only for what it shows: one page of people, one person's
boxes, or one time window. On a 4-hour, 7-camera run (13,787 tracks) the people
list loads in ~0.2 s, a case in ~35 ms and an appearance search in ~10 ms.
Older runs get their index built once, on first open (about a minute for a
4-hour run). Clip export processes only the moments the person is visible.
The large frame-by-frame replay and performance charts moved to the
**Research & performance** tab and load only when opened.

## Replay viewer

In the web app (Research & performance tab) or `python view.py`. Reads logs only, runs no
models. Shared timeline with play/pause/speed/seek; boxes coloured by global ID
(same colour across cameras = same identity); labels show only the global ID;
trails tick box + length; "only IDs" filter; identity table;
FPS/latency/CPU/RAM/active-tracks/gallery graphs sharing the timeline; stacked
stage-time bar; summary table. Frames are decoded server-side so **any codec**
works, not just browser-playable H.264.

## Understanding & comparing results

The Results step is written for non-specialists:

- **Story cards**: one card per person with a photo crop and a plain sentence
  ("Person #3 was seen in Front door and Car park from 4.2s to 18.0s, matched by
  how they look. This is one of the people you clicked.").
- **Worth a human check**: uncertain cross-camera matches are listed so a
  person can verify them.
- **Recipe card**: exactly which models and settings produced the run.
- **Charts**: CPU, memory, per-frame time, objects on screen and "where the time
  went", each downloadable as PNG; plus report CSV and summary JSON downloads.

The **Compare** step answers "which model is better for my footage?": pick one
component (detector / person recognition / tracker / frame rate),
tick 2+ options, and the app re-analyses the same videos once per option, then
shows a side-by-side table and a plain-words recommendation. You can also compare
any two finished analyses directly. Quick presets (Fast preview / Balanced /
Most accurate) set sensible combinations in one click.

## Ground truth and evaluation

Optional. Formats (examples in `ground_truth/`):

- `objects.csv`: `camera_id,frame_index,global_id,class,x,y,w,h` (original frame
  indices, pixel boxes; same global_id across cameras for the same object).

Label by watching each video and recording boxes on the processed frames.
`evaluate.py` reports detection precision/recall @IoU0.5, per-camera
MOTA/IDF1/ID-switches, cross-camera IDF1 and correct/false link rates, and a
match-threshold sweep with link precision, recall and F1 (re-runs linking
offline from `track_embeddings.csv`). Without ground truth it reports descriptive
identity statistics only.

## Comparing

`python compare.py config/experiments/<name>.yaml` runs every combination one
at a time in benchmark mode and writes `comparisons/<name>/results.csv`,
`summary.md` (mean +/- std over repeats) and bar charts. Twelve experiment files
ship in `config/experiments/`. Runs whose weights are missing are recorded as
failed rows rather than crashing; untrained weights are flagged in every table.

## Known difficulties

- Crowds: people overlap, so in-camera trackers can swap them. Mitigated by
  clean-crop rules and the swap check, not eliminated.
- Similar clothing (uniforms, school wear) and lighting differences between
  cameras make people look alike or unlike. Public Re-ID models were trained on
  other countries' cameras; fine-tuning on our own footage is the planned fix.
- Small, distant, blurred or low-light people cannot be recognised reliably;
  they are never given a confident cross-camera link.

## Decisions

- **ONNX Runtime backend, no PyTorch at runtime.** This machine enforces Smart
  App Control, which blocks PyTorch's unsigned DLL. The user chose to keep that
  security setting, so all inference runs on ONNX Runtime (Microsoft-signed,
  trusted). Training/export scripts still use PyTorch and are meant for another
  machine or Colab.
- **Click-to-track replaces reference-image upload**, per the project change:
  targets are seeded gallery entries created from a paused-frame click.
- **Browser UI via FastAPI** replaces CLI-only/Streamlit/PySide6 surfaces; the
  CLI mirrors it. The replay viewer decodes frames server-side for codec
  independence.
- **People only** (2026-11-12): car and plate tracking were removed so all
  effort goes into following a person reliably.
- **Accuracy over speed**: models are chosen by measured accuracy on real
  footage among those that run comfortably on the laptop; there is no model menu.
- Trackers (ByteTrack, OC-SORT-style) are pure NumPy/SciPy re-implementations
  because BoxMOT requires PyTorch.
- YOLOv8 COCO ONNX weights were not obtainable offline here; YOLO11n/s are the
  ready detectors and YOLOv8 variants are `weights_missing` with export steps.

## Verified results (from actual runs on this machine)

See [docs/ACCURACY_LOG.md](docs/ACCURACY_LOG.md) for the accuracy measurements
on real footage. Test suite: `pytest` (47 tests), `run.py --self-test`
(synthetic two-camera scene: the person in both cameras keeps one ID, the two
others never share it).

## Licences

See THIRD_PARTY.md. Note Ultralytics YOLO is AGPL-3.0; OSNet is MIT; ONNX
Runtime is MIT; OpenCV is Apache-2.0; Intel Open Model Zoo models are Apache-2.0.
