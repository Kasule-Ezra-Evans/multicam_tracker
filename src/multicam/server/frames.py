"""Fast frame access for the replay viewer.

The naive approach re-opens the video and seeks for EVERY requested frame,
which costs ~0.5s per frame on 1080p (decode from the previous keyframe). This
module keeps one open decoder per video and reads forward sequentially, and
caches encoded JPEGs, so forward playback and repeats are cheap.
"""

import threading
from collections import OrderedDict

import cv2

from ..video import probe_video, open_capture

_LOCK = threading.RLock()
_SOURCES = {}
_JPEG_CACHE = OrderedDict()
_CACHE_MAX = 512
_FPS = {}


class _Source:
    """One persistent decoder that reads forward sequentially."""

    def __init__(self, path):
        self.path = path
        self.cap = None
        self.next_index = 0

    def frame(self, index):
        if self.cap is None or index < self.next_index or index > self.next_index + 60:
            if self.cap is not None:
                self.cap.release()
            # iGPU hardware decoder when available: replay of several 1080p
            # cameras otherwise keeps CPU cores busy just unpacking video.
            self.cap, _ = open_capture(self.path, "auto")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.next_index = index
        while self.next_index < index:
            self.cap.grab()
            self.next_index += 1
        ok, frame = self.cap.read()
        self.next_index = index + 1
        return frame if ok else None


def get_jpeg(path, seconds, width=0):
    """Return encoded JPEG bytes for a time, using sequential reads + a cache."""
    path = str(path)
    with _LOCK:
        if path not in _FPS:
            _FPS[path] = probe_video(path)["fps"] or 25.0
        index = max(0, int(round(seconds * _FPS[path])))
        key = (path, index, width)
        if key in _JPEG_CACHE:
            _JPEG_CACHE.move_to_end(key)
            return _JPEG_CACHE[key]
        if path not in _SOURCES:
            _SOURCES[path] = _Source(path)
        frame = _SOURCES[path].frame(index)
        if frame is None:
            return None
        if width and frame.shape[1] > width:
            scale = width / frame.shape[1]
            frame = cv2.resize(frame, (width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", frame)
        data = buffer.tobytes() if ok else None
        if data is not None:
            _JPEG_CACHE[key] = data
            if len(_JPEG_CACHE) > _CACHE_MAX:
                _JPEG_CACHE.popitem(last=False)
        return data