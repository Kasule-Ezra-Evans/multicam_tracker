"""Create INT8 versions of the detectors and Re-ID models with NNCF (no PyTorch).

INT8 models are smaller and usually faster on the iGPU/NPU/CPU of a laptop,
at a small accuracy cost. This tool calibrates them on frames from YOUR camera
videos (nothing leaves the machine), checks the INT8 output against the
original, and registers the result so it appears in the model menus.

    python tools/quantize_models.py                       # yolo11n, yolo11s, osnet_x0_25
    python tools/quantize_models.py --models yolo11n --frames 200
    python tools/quantize_models.py --videos a.mp4 b.mp4

Requires: pip install nncf openvino
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from multicam.registry import load_registry, save_registry, get_model, weights_path, refresh_status  # noqa: E402
from multicam.onnx_backend import letterbox, to_blob, rect_shape  # noqa: E402

REPORT = ROOT / "models" / "int8_report.json"


def workspace_videos():
    path = ROOT / "data" / "workspace.json"
    if not path.exists():
        return []
    cameras = json.loads(path.read_text(encoding="utf-8")).get("cameras", [])
    return [c["path"] for c in cameras if Path(c["path"]).exists()]


def sample_frames(videos, count, seed=0):
    """Evenly spread frames across all videos (BGR, original size)."""
    rng = random.Random(seed)
    per_video = max(1, count // max(1, len(videos)))
    frames = []
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        positions = sorted(rng.sample(range(total), min(per_video, total)))
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if ok:
                frames.append(frame)
        capture.release()
    rng.shuffle(frames)
    return frames


def detector_blob(frame, imgsz):
    padded, _, _ = letterbox(frame, rect_shape(*frame.shape[:2], imgsz))
    return to_blob(padded)


def quantize(model_path, calibration, ignored=None):
    import nncf
    import openvino as ov
    core = ov.Core()
    if str(model_path).lower().endswith(".onnx"):
        from multicam.inference import _dynamic_batch_bytes
        data = _dynamic_batch_bytes(model_path)  # fixed-batch exports (OSNet: 16) -> any batch
        model = core.read_model(data) if data else core.read_model(str(model_path))
    else:
        model = core.read_model(str(model_path))
    dataset = nncf.Dataset(calibration)
    kwargs = {"subset_size": len(calibration), "preset": nncf.QuantizationPreset.MIXED}
    if ignored is not None:
        kwargs["ignored_scope"] = ignored
    return nncf.quantize(model, dataset, **kwargs)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare_detectors(fp_path, int8_path, frames, imgsz):
    """Recall of the original model's boxes by the INT8 model (IoU >= 0.5)."""
    from multicam.detectors import YoloOnnxDetector
    original = YoloOnnxDetector(fp_path, classes=(0, 2), imgsz=imgsz, device="cpu")
    quantized = YoloOnnxDetector(int8_path, classes=(0, 2), imgsz=imgsz, device="cpu")
    found, total, ious = 0, 0, []
    for frame in frames:
        reference = original.detect(frame)
        candidate = quantized.detect(frame)
        for box in reference:
            total += 1
            scores = [iou(box["box"], c["box"]) for c in candidate if c["cls"] == box["cls"]]
            if scores and max(scores) >= 0.5:
                found += 1
                ious.append(max(scores))
    return {"reference_boxes": total, "recall_vs_original": round(found / total, 4) if total else None,
            "mean_iou": round(float(np.mean(ious)), 4) if ious else None}


def person_crops(frames, detector_path, imgsz, limit):
    from multicam.detectors import YoloOnnxDetector
    from multicam.selection import crop_box
    detector = YoloOnnxDetector(detector_path, classes=(0,), imgsz=imgsz, device="auto")
    crops = []
    for frame in frames:
        for det in detector.detect(frame):
            crop = crop_box(frame, det["box"])
            if crop.shape[0] >= 48 and crop.shape[1] >= 20:
                crops.append(crop)
        if len(crops) >= limit:
            break
    return crops[:limit]


def register(registry, base_name, new_name, path, note, extra=None):
    base = get_model(registry, base_name)
    entry = dict(base)
    for key in ("sha256", "size_mb", "params", "download_url", "url"):
        entry.pop(key, None)
    entry.update({"name": new_name, "backend": "openvino_ir",
                  "weights": str(Path(path).relative_to(ROOT)).replace("\\", "/"),
                  "status": "ready", "category": "generated", "quantized_from": base_name,
                  "notes": note})
    entry.update(extra or {})
    registry["models"][new_name] = entry
    refresh_status(entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s", "osnet_x0_25"])
    parser.add_argument("--videos", nargs="+")
    parser.add_argument("--frames", type=int, default=300, help="calibration frames")
    parser.add_argument("--imgsz", type=int, default=480)
    args = parser.parse_args()

    import openvino as ov
    videos = args.videos or workspace_videos()
    if not videos:
        raise SystemExit("No videos: add cameras in the app or pass --videos.")
    print(f"Sampling {args.frames + 60} frames from {len(videos)} video(s)...")
    frames = sample_frames(videos, args.frames + 60)
    calibration_frames, check_frames = frames[:args.frames], frames[args.frames:]
    registry = load_registry()
    report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}

    for name in args.models:
        entry = get_model(registry, name)
        if entry is None or refresh_status(entry) != "ready":
            print(f"skip {name}: not ready")
            continue
        source = weights_path(entry)
        target = source.with_name(f"{name}_int8.xml")
        start = time.perf_counter()
        if entry["type"] == "detector":
            import nncf
            head = r".*/model\.(22|23)/"
            ignored = nncf.IgnoredScope(
                patterns=[head + r".*/(Add|Sub|Mul|Div)[^/]*$", head + r"dfl.*"],
                types=["Sigmoid"], validate=False)
            data = [detector_blob(f, args.imgsz) for f in calibration_frames]
            quantized = quantize(source, data, ignored)
            ov.save_model(quantized, str(target))
            check = compare_detectors(source, target, check_frames, args.imgsz)
            note = (f"INT8 version of {name}, quantized on this machine with NNCF using "
                    f"{len(data)} frames from your videos. Recall of the original's boxes: "
                    f"{check['recall_vs_original']}.")
        else:
            from multicam.reid import build_reid
            detector = weights_path(get_model(registry, "yolo11n"))
            crops = person_crops(calibration_frames, detector, args.imgsz, 600)
            fp = build_reid(entry, {"device": "cpu"}, entry.get("domain", "person"))
            data = [fp._preprocess([c]) for c in crops]
            quantized = quantize(source, data)
            ov.save_model(quantized, str(target))
            int8_entry = dict(entry, weights=str(target), backend="openvino_ir")
            q = build_reid(int8_entry, {"device": "cpu"}, entry.get("domain", "person"))
            held = crops[-60:] if len(crops) > 60 else crops
            a, b = fp.embed(held), q.embed(held)
            cos = (a * b).sum(axis=1)
            check = {"crops": len(held), "mean_cosine_to_original": round(float(cos.mean()), 4),
                     "min_cosine_to_original": round(float(cos.min()), 4)}
            note = (f"INT8 version of {name}, quantized on this machine with NNCF using "
                    f"{len(data)} person crops from your videos. Mean cosine to the original "
                    f"embedding: {check['mean_cosine_to_original']}.")
        seconds = round(time.perf_counter() - start, 1)
        register(registry, name, f"{name}_int8", target, note)
        report[f"{name}_int8"] = {"source": name, "seconds": seconds, **check}
        print(f"{name}_int8: {check} ({seconds}s)")
        save_registry(registry)  # after each model, so one failure loses nothing
        REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()
