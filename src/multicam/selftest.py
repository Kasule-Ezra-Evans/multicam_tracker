"""End-to-end self-test on generated synthetic multi-camera video.

Uses stub components (no weights) to prove that decoding, detection, tracking,
crop selection, Re-ID matching, plate reading, car linking, logging, metrics
and the replay data all work. Stubs are for testing only and never appear in
the selection menu.
"""

import csv
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .pipeline import Pipeline
from .detectors import StubDetector
from .reid import StubReID
from .plate_detector import StubPlateDetector
from .ocr import StubOCR

FPS = 10
SECONDS = 4
WIDTH, HEIGHT = 640, 360

# Object colours (BGR) and classes.
RED = (0, 0, 255)      # person A
BLUE = (255, 0, 0)     # person B
GREEN = (0, 200, 0)    # car C, readable plate ABC1234
MAGENTA = (255, 0, 255)  # car D, unreadable plate (distinct colour from car C)
PERSON_COLORS = [RED, BLUE]
CAR_COLORS = [GREEN, MAGENTA]


def _draw_person(frame, color, x, y):
    """Draw a tall rectangle standing in for a person."""
    cv2.rectangle(frame, (int(x), int(y)), (int(x) + 40, int(y) + 110), color, -1)


def _draw_car(frame, color, x, y, readable):
    """Draw a wide rectangle; readable cars get a white text plate, others a
    blank gray patch (so the stub OCR can tell them apart by contrast)."""
    cv2.rectangle(frame, (int(x), int(y)), (int(x) + 130, int(y) + 60), color, -1)
    px, py = int(x) + 30, int(y) + 38
    if readable:
        cv2.rectangle(frame, (px, py), (px + 70, py + 18), (255, 255, 255), -1)
        cv2.putText(frame, "ABC1234", (px + 3, py + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    else:
        cv2.rectangle(frame, (px, py), (px + 70, py + 18), (110, 110, 110), -1)


def scene_objects(frame_index, camera):
    """The scripted objects (global ID, class, box) for one synthetic frame.

    Shared by the video generator and the ground-truth writer so evaluation
    can be checked against exactly what was drawn.
    """
    t = frame_index / FPS
    objects = [
        {"global_id": 1, "class": "person", "box": [40 + t * 60, 120, 80 + t * 60, 230]},
        {"global_id": 3, "class": "car", "box": [450 - t * 70, 250, 580 - t * 70, 310]},
        {"global_id": 4, "class": "car", "box": [100 + t * 50, 280, 230 + t * 50, 340]},
    ]
    if camera == "cam1":
        objects.append({"global_id": 2, "class": "person", "box": [400 - t * 30, 130, 440 - t * 30, 240]})
    return objects


def write_ground_truth(folder, cameras):
    """Write objects.csv and plates.csv matching the synthetic videos."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "objects.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["camera_id", "frame_index", "global_id", "class", "x", "y", "w", "h"])
        for camera in cameras:
            for frame_index in range(FPS * SECONDS):
                for obj in scene_objects(frame_index, camera["id"]):
                    x1, y1, x2, y2 = obj["box"]
                    writer.writerow([camera["id"], frame_index, obj["global_id"], obj["class"],
                                     round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)])
    with open(folder / "plates.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["global_id", "plate_text"])
        writer.writerow([3, "ABC1234"])  # car C readable; car D has no legible plate
    return folder


def generate_videos(folder):
    """Write two synthetic camera videos with moving people and cars."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for camera in ("cam1", "cam2"):
        path = folder / f"{camera}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        for frame_index in range(FPS * SECONDS):
            t = frame_index / FPS
            frame = np.full((HEIGHT, WIDTH, 3), 40 if camera == "cam1" else 55, dtype=np.uint8)
            # Person A (red) appears in both cameras -> should link cross-camera.
            _draw_person(frame, RED, 40 + t * 60, 120)
            # Person B (blue) only in cam1.
            if camera == "cam1":
                _draw_person(frame, BLUE, 400 - t * 30, 130)
            # Car C (green, readable plate) in both cameras -> link by plate.
            _draw_car(frame, GREEN, 450 - t * 70, 250, True)
            # Car D (magenta, unreadable plate) in both cameras -> link by appearance.
            _draw_car(frame, MAGENTA, 100 + t * 50, 280, False)
            writer.write(frame)
        writer.release()
        paths.append(path)
    cameras = [
        {"id": "cam1", "name": "Camera 1", "path": str(paths[0]), "start_offset_seconds": 0.0},
        {"id": "cam2", "name": "Camera 2", "path": str(paths[1]), "start_offset_seconds": 0.0},
    ]
    return cameras


class ColorStubDetector(StubDetector):
    """Detect the synthetic coloured rectangles by colour (no weights)."""

    def detect(self, frame):
        """Return boxes for person-coloured and car-coloured blobs."""
        detections = []
        for color, cls in [(c, 0) for c in PERSON_COLORS] + [(c, 2) for c in CAR_COLORS]:
            target = np.array(color, dtype=np.int16)
            distance = np.abs(frame.astype(np.int16) - target).sum(axis=2)
            mask = (distance < 30).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < 400:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                detections.append({"box": [x, y, x + w, y + h], "conf": 0.99,
                                   "cls": cls, "class_name": "person" if cls == 0 else "car"})
        return detections


def _marker_resolver(plate_crop):
    """Stub OCR: a high-contrast (white text) plate reads ABC1234; a blank gray
    plate is unreadable. Contrast survives video compression, unlike a marker
    pixel."""
    if plate_crop is None or plate_crop.size == 0:
        return "", 0.0
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) > 30.0 and float(gray.mean()) > 150.0:
        return "ABC1234", 0.95
    return "", 0.0


def run_self_test(verbose=True):
    """Run the full pipeline on synthetic video and check the results.

    Returns a dict of checks -> bool plus measured numbers. Raises nothing;
    the caller decides pass/fail from the returned checks.
    """
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        cameras = generate_videos(temp / "videos")
        run_dir = temp / "run"
        config = {
            "mode": "benchmark", "device": "cpu", "threads": 1, "process_fps": FPS,
            "imgsz": 640, "warmup_frames": 2, "conf": 0.25, "classes": [0, 2],
            "detector": "stub", "tracker": "bytetrack", "track_buffer_seconds": 1.0,
            "reid": "stub", "vehicle_reid": "stub", "car_linking": "plate_then_appearance",
            "top_k_crops": 3, "top_n_car_crops": 3, "min_track_frames": 3,
            "match_threshold": 0.4, "vehicle_match_threshold": 0.3, "margin_threshold": 0.05,
            "embeddings_per_id": 5, "gallery_ttl_seconds": 1800,
            "crop_selection": "sharpness_size", "save_crops": True,
            "plate_detector": "stub", "ocr": "stub", "plate_conf_threshold": 0.5,
            "preprocessing": {"scope": "crop"},
        }
        components = {
            "detector": ColorStubDetector(),
            "tracker_factory": lambda: __import__("multicam.trackers", fromlist=["ByteTrack"]).ByteTrack(track_buffer=10),
            "person_reid": StubReID(dim=32),
            "vehicle_reid": StubReID(dim=32),
            "plate_detector": StubPlateDetector(),
            "ocr": StubOCR(resolver=_marker_resolver),
        }
        pipeline = Pipeline(config, cameras, targets=[], run_dir=run_dir, components=components)
        summary = pipeline.run()

        identities = list(csv.DictReader(open(run_dir / "identities.csv", encoding="utf-8")))
        plates = list(csv.DictReader(open(run_dir / "plates.csv", encoding="utf-8")))
        tracks = list(csv.DictReader(open(run_dir / "tracks.csv", encoding="utf-8")))

        # Group global IDs by class and the cameras they appeared in.
        person_ids = {}
        car_ids = {}
        for row in identities:
            cameras_seen = set(row["cameras"].split(","))
            target = person_ids if row["class"] == "person" else car_ids
            target.setdefault(row["global_id"], {"cameras": set(), "matched_by": set(), "plate": row["plate_text"]})
            target[row["global_id"]]["cameras"] |= cameras_seen
            target[row["global_id"]]["matched_by"].add(row["matched_by"])

        person_cross = any(len(v["cameras"]) >= 2 for v in person_ids.values())
        car_plate_link = any("plate" in v["matched_by"] and len(v["cameras"]) >= 2 for v in car_ids.values())
        car_appearance_link = any("appearance" in v["matched_by"] and len(v["cameras"]) >= 2 for v in car_ids.values())
        unreadable = any(row["raw_text"] == "" for row in plates)

        checks = {
            "frames_processed": summary["frames_processed"] > 0,
            "tracks_logged": len(tracks) > 0,
            "identities_logged": len(identities) > 0,
            "person_cross_camera_link": person_cross,
            "car_linked_by_plate": car_plate_link,
            "car_without_plate_linked_by_appearance": car_appearance_link,
            "unreadable_plate_flagged": unreadable,
            "summary_has_latency": "latency_ms" in summary,
            "summary_has_stage_timing": "stage_ms" in summary,
            "logs_present": all((run_dir / f).exists() for f in
                                ["manifest.json", "frames.csv", "tracks.csv", "identities.csv",
                                 "plates.csv", "system.csv", "summary.json"]),
        }
        result = {
            "checks": checks,
            "all_passed": all(checks.values()),
            "numbers": {
                "frames_processed": summary["frames_processed"],
                "tracks": len(tracks),
                "identities": len(identities),
                "global_ids": summary["global_ids"],
                "person_global_ids": len(person_ids),
                "car_global_ids": len(car_ids),
                "throughput_fps": summary["throughput_fps"],
            },
            "run_dir": str(run_dir),
        }
        if verbose:
            print("Self-test numbers:", result["numbers"])
            for name, passed in checks.items():
                print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
            print("ALL PASSED" if result["all_passed"] else "SOME CHECKS FAILED")
        return result


if __name__ == "__main__":
    outcome = run_self_test()
    raise SystemExit(0 if outcome["all_passed"] else 1)