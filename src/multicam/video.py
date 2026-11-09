"""Video reading helpers.

Frames are selected by timestamp, not by "every Nth frame", so cameras with
different source frame rates are processed at the same real-world rate.
Skipped frames are advanced with grab() only (no colour conversion).
"""

import cv2


def probe_video(path):
    """Return basic video info: fps, width, height, frame count, duration."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(
            f"Cannot open video: {path}. Check the path and that the file is a valid video."
        )
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    duration = frames / fps if fps > 0 else 0.0
    return {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "frame_count": frames,
        "duration_seconds": round(duration, 3),
    }


def frame_at(path, seconds):
    """Decode and return the frame at (or just after) a time in seconds.

    Returns (frame_bgr, actual_seconds, frame_index) or (None, None, None).
    Used by the web UI when the user clicks an object in a paused video.
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    index = max(0, int(round(seconds * fps)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:  # requested time is past the end: fall back to the last frame
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
        ok, frame = capture.read()
        index = max(0, total - 1)
    capture.release()
    if not ok:
        return None, None, None
    return frame, index / fps, index


class CameraReader:
    """Iterate one camera's frames at a target processed-frames-per-second.

    Yields dicts: camera_id, frame_index (original), timestamp (video seconds),
    global_timestamp (video seconds + start offset), frame (BGR), skipped
    (number of frames grab-skipped since the previous yielded frame),
    decode_ms (time spent decoding this frame).
    """

    def __init__(self, camera_id, path, process_fps, start_offset_seconds=0.0):
        self.camera_id = camera_id
        self.path = str(path)
        self.process_fps = float(process_fps)
        self.start_offset = float(start_offset_seconds)
        info = probe_video(path)
        self.fps = info["fps"] or 25.0
        self.duration = info["duration_seconds"]
        self.width = info["width"]
        self.height = info["height"]

    def __iter__(self):
        import time

        capture = cv2.VideoCapture(self.path)
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")
        interval = 1.0 / self.process_fps
        next_time = 0.0
        index = 0
        skipped = 0
        try:
            while True:
                position = index / self.fps
                if position + 1e-9 < next_time:
                    # Too early: skip this frame without decoding pixels.
                    if not capture.grab():
                        break
                    index += 1
                    skipped += 1
                    continue
                start = time.perf_counter()
                ok, frame = capture.read()
                decode_ms = (time.perf_counter() - start) * 1000.0
                if not ok:
                    break
                yield {
                    "camera_id": self.camera_id,
                    "frame_index": index,
                    "timestamp": position,
                    "global_timestamp": position + self.start_offset,
                    "frame": frame,
                    "skipped": skipped,
                    "decode_ms": decode_ms,
                }
                skipped = 0
                index += 1
                next_time += interval
        finally:
            capture.release()


def merge_cameras(readers):
    """Merge several CameraReaders into one global-timestamp-ordered stream.

    Cameras are processed as if live: whichever camera has the earliest
    next frame is read first.
    """
    import heapq

    heap = []
    iterators = []
    for order, reader in enumerate(readers):
        iterator = iter(reader)
        first = next(iterator, None)
        if first is not None:
            # order breaks ties so heapq never compares frames
            heapq.heappush(heap, (first["global_timestamp"], order, first, iterator))
            iterators.append(iterator)
    while heap:
        _, order, item, iterator = heapq.heappop(heap)
        yield item
        following = next(iterator, None)
        if following is not None:
            heapq.heappush(heap, (following["global_timestamp"], order, following, iterator))