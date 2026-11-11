# multicam_tracker

A local, offline research toolkit that detects, tracks and re-identifies people
and cars across several camera videos, and reads licence plates. You select
targets by **clicking them in a paused video** (no reference images needed);
the clicked person or car keeps one global ID across all cameras. Cars are
linked by plate text when readable and by vehicle appearance otherwise.

Everything runs on your machine through a browser UI served by a FastAPI app.
Inference uses **ONNX Runtime + OpenCV + NumPy only — no PyTorch is required to
run the app** (see Decisions). Nothing is uploaded anywhere.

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

Optional extras (not needed to run): `requirements-paddle.txt` (native
PaddleOCR), `requirements-openvino.txt` (vehicle-reid-0001), and
`requirements-training.txt` (PyTorch/Ultralytics, only for the training and
export scripts).

## Quick start

```
python app.py
```

Open http://127.0.0.1:8000 (use `--port` to change). Then in the browser:

1. **Cameras** — upload one video per camera.
2. **Select Targets** — pick a camera, play, **pause** on a clear frame, choose
   Person or Car mode, and click the object. Repeat for every person/car you
   care about. Each click creates a target with a global ID (and a plate read
   for cars).
3. **Tune & Run** — adjust models/thresholds, press *Start tracking run*.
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

## How click-to-track works

A click is mapped to the detector box under the cursor on that frame. The crop
is embedded with the person (or vehicle) Re-ID model and stored as a *seeded*
gallery entry with a new global ID. During a run the galleries start from your
clicks, so matching assigns your selected objects the same ID in every camera;
other objects get new IDs. For cars the click also attempts a plate read (the
clicked crop plus a few nearby frames); a confident plate becomes the primary
cross-camera evidence.

## Model management

`models/registry.yaml` records every model with weight source, trained-on
dataset, licence and an honest status: `ready`, `needs_training`,
`bootstrap_synthetic`, `weights_missing`, `not_installed`.

```
python manage_models.py list
python manage_models.py download --all
python manage_models.py download --model osnet_x0_25
python manage_models.py add --type detector --name my_yolo --weights best.onnx
python manage_models.py add --type reid --domain vehicle --name my_reid --arch osnet_x0_5 --weights m.onnx --trained-on veri776
python manage_models.py verify
```

Added models appear automatically in the web UI, the interactive menu and
`compare.py`. `verify` loads each ready model and runs one dummy inference.

### Current weight status (verified with `manage_models.py verify`: 11 OK, 0 FAIL)

| Model | Type | Status | Trained on | Params |
|---|---|---|---|---|
| yolo11n | detector | ready | COCO | 2,616,274 |
| yolo11s | detector | ready | COCO | 9,443,787 |
| bytetrack / ocsort | tracker | ready | motion only | 0 |
| osnet_x0_25 | person Re-ID | ready | MSMT17 | 208,393 |
| osnet_x0_25_vehicle | vehicle Re-ID | ready (cross-domain) | MSMT17 (person) | 208,393 |
| histogram_person / histogram_vehicle | Re-ID baseline | ready | none (classical) | 0 |
| plate_yolov8n | plate detector | ready | plates | 3,005,843 |
| paddleocr (PP-OCR via RapidOCR) | OCR | ready | PP-OCR general | - |
| seg_cnn | OCR baseline | ready | none (classical) | 0 |
| yolov8n/s/m/l/x, yolo11m/l/x | detector | weights_missing | COCO | - |
| other OSNet / LightMBN / mobilenetv2 / shufflenetv2 / resnet18 | Re-ID | weights_missing / needs_training | see registry | - |
| vehicle_reid_0001, clip_vehicleid | vehicle Re-ID | weights_missing | see registry | - |
| plate_yolo11n/s, crnn | plate / OCR | weights_missing | train yourself | - |

The vehicle appearance model is a **person-trained** OSNet reused cross-domain;
it is flagged as such in every table and is only a fallback — plate text is the
primary car evidence. `histogram_*` and `seg_cnn` are classical no-weights
baselines for exercising the pipeline, not accuracy references.

## Datasets

- **Market-1501** (person Re-ID training): standard academic dataset; obtain
  from its authors and read its terms. Used by `train_reid.py --domain person`.
- **VeRi-776** (vehicle Re-ID): released by its authors on request for
  non-commercial use. Request it yourself at vehiclereid.github.io/VeRi and read
  the terms before sharing. Do not redistribute. `train_reid.py --domain vehicle`
  implements its query/gallery protocol (same-camera gallery ignored).
- **Plate detection**: Open Images V7 "Vehicle registration plate" class,
  Roboflow Universe, Kaggle. Check each licence; plates from your own country
  work better. Fine-tune with `train_plate_detector.py`.
- **OCR training**: your real labelled plate crops, or
  `python make_synthetic_plates.py --out data/synthetic_plates --count 2000`
  then `train_crnn.py` / `train_char_cnn.py`. Synthetic-only weights must be
  marked `bootstrap_synthetic` and never used for accuracy claims.

Training is slow on CPU: use a free GPU (Colab / Kaggle), export to ONNX, and
bring weights back with `manage_models.py add`. Training scripts were **not**
run on this machine (PyTorch blocked); only their `--help`/guard paths were
checked here.

## Running modes

- `benchmark` (default): no window, buffered logs, system sampler; use these
  numbers for reports.
- `inspection`: live OpenCV window with boxes/IDs and a trails toggle (key T).
  Timings include display overhead; detailed graphs live in the web Replay tab.

### CPU analysis speed controls

Video analysis always uses ONNX Runtime's CPU provider. The `Fast preview`
preset samples 5 frames/second at 480px. `People only · fast CPU` uses those
settings and detects only people; it skips vehicle Re-ID, plate detection, and
OCR. Use `Balanced` or `Most accurate` to restore people-and-car analysis.

For multiple cameras, `camera_workers: 0` selects a conservative worker limit
from the physical core count. Detection calls can overlap, while per-camera
tracking and cross-camera identity matching still follow the shared timestamp
order. Set `camera_workers: 1` to disable concurrent detection. The detector's
thread budget shrinks as worker count rises to limit CPU oversubscription.
RapidOCR's three ONNX sessions also receive explicit small CPU thread limits;
they no longer leave their thread counts at the runtime's all-core default.
The default `rec_only` mode now skips RapidOCR's text-detection and angle
classification models because a plate crop has already been detected and
cropped by the plate stage.

Splitting a video into small chunks can cap memory and make interrupted work
easier to resume, but it does not reduce the detection or OCR work per frame.
It also needs overlap or track hand-off at chunk boundaries to avoid splitting
identities, so the current speed controls target the measured inference work.

## Logs and metrics

Each run writes `runs/<name>/`: `manifest.json`, `frames.csv`, `system.csv`,
`tracks.csv`, `identities.csv`, `plates.csv`, `track_embeddings.csv`, `crops/`
(if `save_crops`), `summary.json`. `summary.json` carries wall time, process CPU
time, frames read/processed/skipped, throughput, real-time factor, latency
mean/median/p95/max, per-stage times, CPU/RAM over time, peak RAM, active tracks
and gallery size, plus model provenance (sha256 + weight source).

## Replay viewer

In the web app (Replay tab) or `python view.py`. Reads logs only, runs no
models. Shared timeline with play/pause/speed/seek; boxes coloured by global ID
(same colour across cameras = same identity); labels show only the global ID
plus plate text; trails tick box + length; "only IDs" filter; identity table;
FPS/latency/CPU/RAM/active-tracks/gallery graphs sharing the timeline; stacked
stage-time bar; summary table. Frames are decoded server-side so **any codec**
works, not just browser-playable H.264.

## Understanding & comparing results

The Results step is written for non-specialists:

- **Story cards**: one card per person/car with a photo crop and a plain sentence
  ("Person #3 was seen in Front door and Car park from 4.2s to 18.0s, matched by
  how they look. This is one of the people you clicked.").
- **Worth a human check**: uncertain cross-camera matches and low-confidence
  plate reads are listed so a person can verify them.
- **Recipe card**: exactly which models and settings produced the run.
- **Charts**: CPU, memory, per-frame time, objects on screen and "where the time
  went", each downloadable as PNG; plus report CSV and summary JSON downloads.

The **Compare** step answers "which model is better for my footage?": pick one
component (detector / person recognition / tracker / plate reader / frame rate),
tick 2+ options, and the app re-analyses the same videos once per option, then
shows a side-by-side table and a plain-words recommendation. You can also compare
any two finished analyses directly. Quick presets (Fast preview / Balanced /
Most accurate) set sensible combinations in one click.

## Ground truth and evaluation

Optional. Formats (examples in `ground_truth/`):

- `objects.csv`: `camera_id,frame_index,global_id,class,x,y,w,h` (original frame
  indices, pixel boxes; same global_id across cameras for the same object).
- `plates.csv`: `global_id,plate_text` (omit cars whose plate is never legible).

Label by watching each video and recording boxes on the processed frames.
`evaluate.py` reports detection precision/recall @IoU0.5, per-camera
MOTA/IDF1/ID-switches, cross-camera IDF1 and correct/false link rates (people
and cars, cars split by matched_by), plate exact-match/CER/unreadable rate and a
look-alike confusion table, and a match-threshold sweep (re-runs linking offline
from `track_embeddings.csv`). Without ground truth it reports descriptive
identity statistics only.

## Comparing

`python compare.py config/experiments/<name>.yaml` runs every combination one
at a time in benchmark mode and writes `comparisons/<name>/results.csv`,
`summary.md` (mean +/- std over repeats) and bar charts. Twelve experiment files
ship in `config/experiments/`. Runs whose weights are missing are recorded as
failed rows rather than crashing; untrained weights are flagged in every table.

## Known difficulties

- Look-alike characters S/5, 0/O, I/1, 8/B, 2/Z (measured by the confusion table).
- Blur/motion at speed, low light, headlights, glare, angled/dirty plates, small
  or distant objects, similar clothing, and colour/lighting differences between
  cameras.
- Same make/model/colour cars look nearly identical to a Re-ID model, and one
  car looks different front/side/rear — hence plate-first, appearance-fallback.
- The default PP-OCR is general text OCR, not plate-specialised; plate accuracy
  on real footage is limited. Train a plate-specific CRNN for better results.
- The cross-domain vehicle appearance baseline is weaker than a true
  vehicle-Re-ID model.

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
- **Global ID ranges**: people start at 1, cars at 1,000,000, so the two
  galleries never collide.
- Trackers (ByteTrack, OC-SORT-style) are pure NumPy/SciPy re-implementations
  because BoxMOT requires PyTorch.
- YOLOv8 COCO ONNX weights were not obtainable offline here; YOLO11n/s are the
  ready detectors and YOLOv8 variants are `weights_missing` with export steps.

## Verified results (from actual runs on this machine)

- `manage_models.py verify`: 11 OK, 0 FAIL (parameter counts in the table above).
- `pytest`: 37 passed.
- `run.py --self-test`: 80 frames processed, 4 global IDs; person cross-camera
  link, car linked by plate, and plate-less car linked by appearance all PASS.
- `evaluate.py` on synthetic ground truth: detection precision/recall > 0.9,
  cross-camera correct-link rate 1.0 for people and cars.
- `compare.py tracker_comparison` on a 3 s clip: bytetrack 7.32 fps / 69.4 ms
  mean latency; ocsort 5.25 fps / 95.6 ms.
- Real-image smoke test: YOLO11n on the Ultralytics sample bus image detected
  4 persons + 1 bus; a click-seeded run kept the clicked person at ID 1
  (match distance 0.0037).

Not verified here: full Re-ID/OCR/plate training (PyTorch blocked), real-world
plate accuracy, and multi-camera footage from actual separate cameras (the
smoke tests use one clip and synthetic two-camera video).

## Licences

See THIRD_PARTY.md. Note Ultralytics YOLO is AGPL-3.0; OSNet is MIT; ONNX
Runtime is MIT; OpenCV is Apache-2.0; PP-OCR/RapidOCR are Apache-2.0.
