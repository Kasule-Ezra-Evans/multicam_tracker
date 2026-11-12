"""End-to-end self-test on generated synthetic multi-camera video.

Uses stub components (no weights) to prove that decoding, detection, tracking,
clean-crop selection, Re-ID matching, logging, metrics and the replay data all
work. Stubs are for testing only and never appear in the app.

Scene: person A (red) walks through both cameras and must keep ONE ID;
person B (blue) is only in camera 1 and person C (green) only in camera 2:
neither may ever share A's ID.
"""

import csv
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .pipeline import Pipeline
from .detectors import StubDetector
from .reid import StubReID

FPS = 10
SECONDS = 4
WIDTH, HEIGHT = 640, 360

# Person colours (BGR).
RED = (0, 0, 255)      # person A, both cameras
BLUE = (255, 0, 0)     # person B, camera 1 only
GREEN = (0, 200, 0)    # person C, camera 2 only
PERSON_COLORS = [RED, BLUE, GREEN]
COLOR_OF = {1: RED, 2: BLUE, 3: GREEN}


def _draw_person(frame, color, x, y):
    """Draw a tall rectangle standing in for a person."""
    cv2.rectangle(frame, (int(x), int(y)), (int(x) + 40, int(y) + 110), color, -1)


def scene_objects(frame_index, camera):
    """The scripted people (global ID, class, box) for one synthetic frame.

    Shared by the video generator and the ground-truth writer so evaluation
    can be checked against exactly what was drawn.
    """
    t = frame_index / FPS
    objects = [{"global_id": 1, "class": "person", "box": [40 + t * 60, 120, 80 + t * 60, 230]}]
    if camera == "cam1":
        objects.append({"global_id": 2, "class": "person", "box": [560 - t * 30, 130, 600 - t * 30, 240]})
    else:
        objects.append({"global_id": 3, "class": "person", "box": [520 - t * 20, 200, 560 - t * 20, 310]})
    return objects


def write_ground_truth(folder, cameras):
    """Write objects.csv matching the synthetic videos."""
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
    return folder


def generate_videos(folder):
    """Write two synthetic camera videos with moving people."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for camera in ("cam1", "cam2"):
        path = folder / f"{camera}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        for frame_index in range(FPS * SECONDS):
            frame = np.full((HEIGHT, WIDTH, 3), 40 if camera == "cam1" else 55, dtype=np.uint8)
            for obj in scene_objects(frame_index, camera):
                x1, y1 = obj["box"][:2]
                _draw_person(frame, COLOR_OF[obj["global_id"]], x1, y1)
            writer.write(frame)
        writer.release()
        paths.append(path)
    return [
        {"id": "cam1", "name": "Camera 1", "path": str(paths[0]), "start_offset_seconds": 0.0},
        {"id": "cam2", "name": "Camera 2", "path": str(paths[1]), "start_offset_seconds": 0.0},
    ]


class ColorStubDetector(StubDetector):
    """Detect the synthetic coloured rectangles by colour (no weights)."""

    def detect(self, frame):
        """Return boxes for person-coloured blobs."""
        detections = []
        for color in PERSON_COLORS:
            target = np.array(color, dtype=np.int16)
            distance = np.abs(frame.astype(np.int16) - target).sum(axis=2)
            mask = (distance < 30).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < 400:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                detections.append({"box": [x, y, x + w, y + h], "conf": 0.99, "cls": 0,
                                   "class_name": "person"})
        return detections


def stub_config(**extra):
    """Settings for stub runs (tests and the self-test)."""
    config = {
        "mode": "benchmark", "device": "cpu", "threads": 1, "process_fps": FPS,
        "imgsz": 640, "warmup_frames": 2, "conf": 0.25, "classes": [0],
        "detector": "stub", "tracker": "bytetrack", "track_buffer_seconds": 1.0,
        "reid": "stub", "top_k_crops": 3, "min_track_frames": 3, "min_clean_crops": 3,
        "match_threshold": 0.3, "possible_threshold": 0.4, "switch_threshold": 0.5,
        "margin_threshold": 0.05, "embeddings_per_id": 5, "gallery_ttl_seconds": 1800,
        "crop_selection": "sharpness_size", "save_crops": True, "reid_min_height": 100,
        "preprocessing": {"scope": "crop"},
    }
    config.update(extra)
    return config


def stub_components():
    """Weight-free detector, tracker and Re-ID for tests."""
    from .trackers import ByteTrack
    return {
        "detector": ColorStubDetector(),
        "tracker_factory": lambda: ByteTrack(track_buffer=10),
        "person_reid": StubReID(dim=32),
    }


def run_self_test(verbose=True):
    """Run the full pipeline on synthetic video and check the results.

    Returns a dict of checks -> bool plus measured numbers. Raises nothing;
    the caller decides pass/fail from the returned checks.
    """
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        cameras = generate_videos(temp / "videos")
        run_dir = temp / "run"
        pipeline = Pipeline(stub_config(), cameras, targets=[], run_dir=run_dir, components=stub_components())
        summary = pipeline.run()

        identities = list(csv.DictReader(open(run_dir / "identities.csv", encoding="utf-8")))
        tracks = list(csv.DictReader(open(run_dir / "tracks.csv", encoding="utf-8")))

        people = {}
        for row in identities:
            entry = people.setdefault(row["global_id"], {"cameras": set(), "colors": set()})
            entry["cameras"] |= set(row["cameras"].split(","))
            entry["colors"].add(row["upper_color"])
        cross = [gid for gid, v in people.items() if len(v["cameras"]) >= 2]
        mixed = [gid for gid, v in people.items() if len(v["colors"] - {""}) > 1]

        checks = {
            "frames_processed": summary["frames_processed"] > 0,
            "tracks_logged": len(tracks) > 0,
            "identities_logged": len(identities) > 0,
            "person_cross_camera_link": len(cross) == 1,
            "different_people_never_share_an_id": not mixed,
            "summary_has_latency": "latency_ms" in summary,
            "summary_has_stage_timing": "stage_ms" in summary,
            "logs_present": all((run_dir / f).exists() for f in
                                ["manifest.json", "frames.csv", "tracks.csv", "identities.csv",
                                 "system.csv", "summary.json"]),
        }
        result = {
            "checks": checks,
            "all_passed": all(checks.values()),
            "numbers": {
                "frames_processed": summary["frames_processed"],
                "tracks": len(tracks),
                "identities": len(identities),
                "global_ids": summary["global_ids"],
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
