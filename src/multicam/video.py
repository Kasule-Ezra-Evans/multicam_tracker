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


def _frame_at_exact(path, seconds):
    """Exact frame with PyAV: seek to the keyframe before, decode forward to it.

    OpenCV's CAP_PROP_POS_FRAMES seek on H.264 with B-frames can land a few
    frames off, so a click on a moving person was checked against a slightly
    different picture than the one on screen.
    """
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate or stream.guessed_rate or 25.0)
        base = stream.start_time or 0
        index = max(0, int(round(seconds * fps)))
        target = base + int(round(index / fps / stream.time_base))
        half = int(round(0.5 / fps / stream.time_base))
        container.seek(target, stream=stream, backward=True, any_frame=False)
        chosen = None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            chosen = frame
            if frame.pts >= target - half:
                break
        if chosen is None:
            return None, None, None
        actual = float((chosen.pts - base) * stream.time_base)
        return _to_bgr(chosen), actual, int(round(actual * fps))


def frame_at(path, seconds):
    """Decode and return the frame at (or just after) a time in seconds.

    Returns (frame_bgr, actual_seconds, frame_index) or (None, None, None).
    Used by the web UI when the user clicks an object in a paused video, so
    it must be the exact frame on screen (PyAV when available).
    """
    try:
        result = _frame_at_exact(path, seconds)
        if result[0] is not None:
            return result
    except Exception:
        pass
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


def open_capture(path, hw_decode="auto", threads=0):
    """Open a video, preferring the integrated GPU's hardware decoder.

    Software H.264 decoding of 1080p costs ~20 ms of CPU per source frame, and
    every source frame must be decoded even when only a few are analysed. The
    iGPU's fixed-function decoder (D3D11/VAAPI through FFmpeg) costs ~8x less
    CPU. Returns (capture, hw_active).
    """
    mode = str(hw_decode).lower() if hw_decode is not None else "auto"
    params = []
    if threads and int(threads) > 0 and hasattr(cv2, "CAP_PROP_N_THREADS"):
        params += [cv2.CAP_PROP_N_THREADS, int(threads)]
    if mode not in ("false", "off", "0", "none") and hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
        hw_params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY] + params
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, hw_params)
        if capture.isOpened():
            active = capture.get(cv2.CAP_PROP_HW_ACCELERATION) not in (0, cv2.VIDEO_ACCELERATION_NONE)
            if active:
                return capture, True
        capture.release()
    if params:
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
        if capture.isOpened():
            return capture, False
        capture.release()
    return cv2.VideoCapture(str(path)), False


def recording_start(path):
    """Wall-clock start of a recording from file metadata, as ISO 8601, or None.

    Reads the container/stream ``creation_time`` tag (written by many NVRs
    and phones). Files without it return None and results show time into the
    clip instead; the user can type the start time per camera.
    """
    try:
        import av
        with av.open(str(path)) as container:
            tags = dict(container.metadata)
            if container.streams.video:
                tags.update({k: v for k, v in container.streams.video[0].metadata.items() if k not in tags})
    except Exception:
        return None
    value = tags.get("creation_time") or tags.get("date") or tags.get("com.apple.quicktime.creationdate")
    if not value:
        return None
    from datetime import datetime
    text = str(value).strip().replace("Z", "+00:00")
    for parse in (datetime.fromisoformat,):
        try:
            stamp = parse(text)
            if stamp.year < 2000:  # placeholder dates (1904/1970) are not real
                return None
            return stamp.isoformat()
        except ValueError:
            continue
    return None


def pyav_available():
    try:
        import av  # noqa: F401
        return True
    except Exception:
        return False


def probe_keyframes(path, max_packets=1200):
    """Median seconds between keyframes, read from packet headers (no decoding).

    Returns None when PyAV is missing or too few keyframes are found.
    """
    try:
        import av
    except Exception:
        return None
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            times = []
            for count, packet in enumerate(container.demux(stream)):
                if packet.is_keyframe and packet.pts is not None:
                    times.append(float(packet.pts * stream.time_base))
                if count >= max_packets:
                    break
    except Exception:
        return None
    if len(times) < 3:
        return None
    gaps = [b - a for a, b in zip(sorted(times), sorted(times)[1:]) if b > a]
    return sorted(gaps)[len(gaps) // 2] if gaps else None


def _hw_device_type():
    import sys
    return {"win32": "d3d11va", "darwin": "videotoolbox"}.get(sys.platform, "vaapi")


class CameraReader:
    """Iterate one camera's frames at a target processed-frames-per-second.

    Two decoding strategies:
      keyframes - decode ONLY keyframes (I-frames) with PyAV, on the iGPU when
                  possible. Each keyframe decodes on its own, so the 10-60
                  frames between samples are never decoded (~14x less work on
                  1080p60 with a keyframe every 0.25 s). Used when the file's
                  keyframes are frequent enough for the requested rate.
      frames    - decode every frame (OpenCV, iGPU hardware decoder when
                  available) and keep the ones at the requested times.
    decode_strategy: auto (keyframes when keyframe rate >= 0.75 x process_fps),
    keyframes, or frames. ``effective_fps`` is the sampling rate really used.

    Yields dicts: camera_id, frame_index (original), timestamp (video seconds),
    global_timestamp (video seconds + start offset), frame (BGR), skipped
    (source frames not delivered since the previous sample), decode_ms (ALL
    reader time for this sample).
    """

    def __init__(self, camera_id, path, process_fps, start_offset_seconds=0.0,
                 hw_decode="auto", decoder_threads=0, decode_strategy="auto", time_windows=None):
        self.camera_id = camera_id
        self.path = str(path)
        self.process_fps = float(process_fps)
        self.start_offset = float(start_offset_seconds)
        self.hw_decode = hw_decode
        self.decoder_threads = decoder_threads
        self.hw_active = None
        info = probe_video(path)
        self.fps = info["fps"] or 25.0
        self.duration = info["duration_seconds"]
        self.width = info["width"]
        self.height = info["height"]
        # Only these [start, end] global-time windows are read (focused re-analysis).
        self.windows = sorted([max(0.0, float(a) - self.start_offset), float(b) - self.start_offset]
                              for a, b in (time_windows or []) if float(b) - self.start_offset > 0)
        strategy = str(decode_strategy or "auto").lower()
        if self.windows:
            strategy = "frames"
        self.keyframe_interval = None
        self.strategy = "frames"
        if strategy in ("auto", "keyframes") and pyav_available():
            self.keyframe_interval = probe_keyframes(self.path)
            if self.keyframe_interval:
                keyframe_rate = 1.0 / self.keyframe_interval
                if strategy == "keyframes" or keyframe_rate >= 0.75 * self.process_fps:
                    self.strategy = "keyframes"
        if self.strategy == "keyframes":
            self.effective_fps = min(self.process_fps, 1.0 / self.keyframe_interval)
        else:
            self.effective_fps = self.process_fps

    def __iter__(self):
        if self.strategy == "keyframes":
            yield from self._iter_keyframes()
            return
        yield from self._iter_frames()

    def _iter_keyframes(self):
        import time
        import av
        hwaccel = None
        if str(self.hw_decode).lower() not in ("false", "off", "0", "none"):
            try:
                from av.codec.hwaccel import HWAccel
                hwaccel = HWAccel(device_type=_hw_device_type(), allow_software_fallback=True)
            except Exception:
                hwaccel = None
        try:
            container = av.open(self.path, hwaccel=hwaccel) if hwaccel else av.open(self.path)
        except Exception:
            hwaccel = None
            container = av.open(self.path)
        self.hw_active = hwaccel is not None
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.skip_frame = "NONKEY"
        base = stream.start_time or 0
        interval = 1.0 / self.effective_fps
        tolerance = 0.25 * interval
        next_time = 0.0
        last_index = -1
        start = time.perf_counter()
        try:
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                position = float((frame.pts - base) * stream.time_base)
                if position + tolerance < next_time:
                    continue  # keyframes denser than requested: keep only some
                image = _to_bgr(frame)
                index = int(round(position * self.fps))
                decode_ms = (time.perf_counter() - start) * 1000.0
                yield {
                    "camera_id": self.camera_id,
                    "frame_index": index,
                    "timestamp": position,
                    "global_timestamp": position + self.start_offset,
                    "frame": image,
                    "skipped": max(0, index - last_index - 1),
                    "decode_ms": decode_ms,
                }
                last_index = index
                next_time = position + interval
                start = time.perf_counter()
        finally:
            container.close()

    def _iter_frames(self):
        import time

        capture, self.hw_active = open_capture(self.path, self.hw_decode, self.decoder_threads)
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")
        interval = 1.0 / self.process_fps
        next_time = 0.0
        index = 0
        skipped = 0
        start = time.perf_counter()
        windows = list(self.windows)
        try:
            while True:
                position = index / self.fps
                if windows:
                    while windows and position > windows[0][1]:
                        windows.pop(0)
                    if not windows:
                        break
                    if position + 1.0 / self.fps < windows[0][0]:
                        # jump to the next window instead of decoding the gap
                        index = int(windows[0][0] * self.fps)
                        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                        next_time = index / self.fps
                        continue
                if position + 1e-9 < next_time:
                    # Too early: advance without colour conversion.
                    if not capture.grab():
                        break
                    index += 1
                    skipped += 1
                    continue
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
                start = time.perf_counter()
        finally:
            capture.release()


def _full_range(frame):
    """True for full-range (JPEG, 0-255) YUV, common in CCTV/phone H.264."""
    if frame.format.name.startswith("yuvj"):
        return True
    try:
        return int(frame.color_range) == 2  # AVCOL_RANGE_JPEG
    except Exception:
        return False


def _to_bgr(frame):
    """PyAV frame -> BGR array with OpenCV (about 3x faster than swscale).

    OpenCV's YUV->BGR assumes limited range (16-235). Full-range sources are
    first squeezed into limited range (two cheap linear ops), otherwise
    pictures come out with stretched contrast - different from what the
    browser shows and from the crops used when the user clicked.
    """
    name = frame.format.name
    if name in ("nv12", "yuv420p", "yuvj420p"):
        data = frame.to_ndarray(format="nv12" if name == "nv12" else "yuv420p")
        if _full_range(frame):
            height = frame.height
            data = data.copy()
            data[:height] = cv2.convertScaleAbs(data[:height], alpha=219.0 / 255.0, beta=16.0)
            data[height:] = cv2.convertScaleAbs(data[height:], alpha=224.0 / 255.0, beta=128.0 * (1 - 224.0 / 255.0))
        code = cv2.COLOR_YUV2BGR_NV12 if name == "nv12" else cv2.COLOR_YUV2BGR_I420
        return cv2.cvtColor(data, code)
    return frame.to_ndarray(format="bgr24")


_END = object()


class FrameFeed:
    """Read one camera in its own thread, a few frames ahead (bounded queue).

    ``prepare(item)`` runs in this thread too (detector resize/blob, motion
    score), so cameras decode and pre-process in parallel instead of one after
    another on the analysis thread. Reader exceptions are re-raised on ``get``.
    """

    def __init__(self, reader, prepare=None, depth=4):
        import queue
        import threading
        self.reader = reader
        self.prepare = prepare
        self.queue = queue.Queue(maxsize=max(1, int(depth)))
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name=f"feed-{reader.camera_id}",
                                       daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _put(self, value):
        import queue
        while not self.stop_event.is_set():
            try:
                self.queue.put(value, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        try:
            for item in self.reader:
                if self.stop_event.is_set():
                    break
                if self.prepare is not None:
                    self.prepare(item)
                if not self._put(item):
                    break
        except BaseException as error:  # surfaced on the consumer side
            self.error = error
        finally:
            self._put(_END)

    def get(self):
        """Next item, or None at the end of the video."""
        item = self.queue.get()
        if item is _END:
            if self.error is not None:
                raise self.error
            return None
        return item

    def depth(self):
        return self.queue.qsize()

    def stop(self):
        """Ask the reader thread to finish and release its queue slots."""
        import queue
        self.stop_event.set()
        try:
            while True:
                self.queue.get_nowait()
        except queue.Empty:
            pass


def merge_feeds(feeds):
    """Merge FrameFeeds into one global-timestamp-ordered stream."""
    import heapq

    heap = []
    for order, feed in enumerate(feeds):
        first = feed.get()
        if first is not None:
            heapq.heappush(heap, (first["global_timestamp"], order, first, feed))
    while heap:
        _, order, item, feed = heapq.heappop(heap)
        yield item
        following = feed.get()
        if following is not None:
            heapq.heappush(heap, (following["global_timestamp"], order, following, feed))


class MotionGate:
    """Cheap per-camera activity score so idle CCTV frames can skip detection.

    Works on a 96x54 grey thumbnail: the fraction of pixels that changed versus
    a slowly-updated background. A fixed camera watching an empty scene scores
    about 0; anyone walking in pushes it well above the threshold.
    """

    def __init__(self, threshold=0.002, pixel_delta=18, learning_rate=0.05, size=(96, 54)):
        self.threshold = float(threshold)
        self.pixel_delta = float(pixel_delta)
        self.learning_rate = float(learning_rate)
        self.size = tuple(size)
        self.background = None

    def score(self, frame):
        """Fraction of thumbnail pixels that differ from the background."""
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype("float32")
        if self.background is None:
            self.background = gray
            return 1.0  # first frame: always analyse
        changed = float((cv2.absdiff(gray, self.background) > self.pixel_delta).mean())
        cv2.accumulateWeighted(gray, self.background, self.learning_rate)
        return changed

    def active(self, score):
        return score >= self.threshold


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