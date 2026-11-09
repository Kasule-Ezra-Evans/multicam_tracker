# Build status

Phases follow the master prompt Section 15. "Verified" lists what was actually
run on this machine (Windows, Python 3.11, CPU, ONNX Runtime backend).

1. Skeleton, config, registry, manage_models, manifest, sampler — DONE.
   Verified: `manage_models.py list/verify` (11 OK, 0 FAIL), registry loads,
   manifest + sampler unit tests.
2. Video reading, timestamp skipping, detectors, trackers, logging, first
   benchmark run — DONE. Verified: frame-skip tests; real-image YOLO11n
   detection; `api_smoke` run on a real photo-derived clip; compare runs.
   Note: YOLO11n/s ONNX ready; YOLOv8 COCO ONNX not obtainable -> weights_missing.
3. Crop selection, person/vehicle Re-ID, gallery, matching, global IDs,
   train_reid — DONE for the pipeline (self-test + unit tests). train_reid.py
   shipped but NOT run here (PyTorch blocked by Smart App Control) -> training
   partly done (script + --smoke guard only).
4. Plates & cars: detector, OCR engines, training scripts, synthetic generator,
   scoring, straightness, car linking — DONE for the pipeline (self-test proves
   plate-first and plate-less appearance linking). paddleocr + seg_cnn ready;
   plate_yolov8n ready. crnn + train_* scripts NOT run here -> partly done.
5. Preprocessing options + inspection mode — DONE (implemented; ablation
   experiment ships). Inspection window not visually verified (headless).
6. Replay viewer — DONE. Verified in a real browser: server-decoded frames,
   ID-coloured boxes, identity table, summary, graphs, trails/ID-filter controls.
7. Evaluation, comparison runner, 12 experiments — DONE. Verified: evaluate on
   synthetic ground truth (precision/recall >0.9, link rates 1.0); compare
   tracker_comparison (2 runs, results.csv + summary.md + charts); 12 YAMLs ship.
8. Tests, README, THIRD_PARTY, zip — DONE. Tests 37 passed; README +
   THIRD_PARTY written; zip built (53.5 MB) and proven from a clean folder +
   fresh venv: `manage_models.py verify` 11 OK / 0 FAIL, `pytest` 37 passed,
   `run.py --self-test` ALL PASSED.

## Environment constraint

Smart App Control is enforced and blocks PyTorch's unsigned DLL. The user chose
to keep it on, so the runtime is ONNX-only. Training/export scripts require a
torch machine (Colab/Kaggle) and were not executed here.

## Branch: ui-redesign (coffee-shop Tailwind UI)

Wizard flow (Upload / Select / Models / Analyse / Results), Tailwind compiled
offline, Inconsolata vendored, hover tooltips, friendly model statuses with
one-click download, hybrid smooth playback (native video when decodable,
frame-stepping otherwise), post-analysis charts with PNG/CSV/JSON download.
Verified in browser on real 5-camera footage.

## Branch: analysis-ux (comprehension + comparison)

- Identity thumbnails + plain-language "story" sentence per person/car, with
  camera names and a "your click" badge for seeded targets.
- "Worth a human check" panel listing uncertain matches and low-confidence plates.
- "Recipe" card stating exactly which models/settings produced a run.
- Compare step: wizard varies ONE component over the same footage, runs each,
  and shows a side-by-side table plus a plain-words recommendation; plus
  run-vs-run comparison of any two finished analyses.
- Quick presets (Fast preview / Balanced / Most accurate).
- Hover preview in Select step shows the box a click would choose.
- Fuzzy look-alike-aware plate linking; downscaled preview frames for faster replay.
- Verified: 37 tests pass; story cards/thumbs/needs-review/recipe render; compare
  wizard starts and reports progress; run-vs-run renders.