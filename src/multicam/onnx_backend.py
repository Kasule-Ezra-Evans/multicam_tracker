"""Shared ONNX Runtime helpers: sessions, letterbox resizing and NMS.

All learned models in this toolkit run through ONNX Runtime so the app works
on machines where PyTorch's native DLL is blocked (e.g. Smart App Control).
"""

import os

import cv2
import numpy as np
import onnxruntime as ort


def physical_cpu_cores():
    """Return the physical-core count (all core classes) for thread budgeting."""
    from .accel import physical_cpu_cores as _cores
    return _cores()


def make_session(path, threads=0):
    """Create a CPU ONNX Runtime session with a sensible thread count.

    ``path`` may be a file path or serialized model bytes. Several sessions
    (detector, Re-ID, plate, OCR) can be alive at once; if each grabs every core
    they oversubscribe the CPU, so by default each gets a small share.
    """
    from .accel import compute_core_budget
    options = ort.SessionOptions()
    if threads and threads > 0:
        options.intra_op_num_threads = int(threads)
    else:
        options.intra_op_num_threads = max(1, min(4, compute_core_budget() // 3))
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Worker threads should not spin-wait between calls; on a laptop CPU spinning
    # steals cycles from decode/tracking threads.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    source = path if isinstance(path, (bytes, bytearray)) else str(path)
    return ort.InferenceSession(source, sess_options=options,
                                providers=["CPUExecutionProvider"])


def input_size(session, default=640):
    """Return the (height, width) a model expects.

    Dynamic models report string dimensions; we fall back to ``default``.
    """
    shape = session.get_inputs()[0].shape
    height = shape[2] if len(shape) > 2 and isinstance(shape[2], int) else default
    width = shape[3] if len(shape) > 3 and isinstance(shape[3], int) else default
    return int(height), int(width)


def rect_shape(height, width, imgsz, stride=32):
    """Smallest stride-aligned (h, w) holding the frame scaled to ``imgsz``.

    A 1920x1080 frame at imgsz=480 gives (288, 480) instead of a 480x480 square:
    40% fewer pixels for the detector to process, same objects visible.
    """
    scale = imgsz / float(max(height, width))
    new_h = int(np.ceil(height * scale / stride) * stride)
    new_w = int(np.ceil(width * scale / stride) * stride)
    return max(stride, new_h), max(stride, new_w)


def letterbox(image, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize with unchanged aspect ratio and grey padding.

    Returns (padded_image, scale, (pad_w, pad_h)) so detections can be mapped
    back to original-frame coordinates.
    """
    height, width = image.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / width, target_h / height)
    new_w, new_h = int(round(width * scale)), int(round(height * scale))
    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
    return padded, scale, (left, top)


def to_blob(image_bgr):
    """BGR uint8 image -> float32 NCHW RGB blob scaled to [0, 1] (one pass)."""
    return cv2.dnn.blobFromImage(image_bgr, scalefactor=1.0 / 255.0, swapRB=True)


def nms(boxes, scores, conf_threshold, iou_threshold):
    """Non-maximum suppression; returns kept indices.

    boxes is a list of [x1, y1, x2, y2]; scores a list of confidences.
    """
    if not boxes:
        return []
    indices = cv2.dnn.NMSBoxes(
        bboxes=[[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
        scores=[float(s) for s in scores],
        score_threshold=float(conf_threshold),
        nms_threshold=float(iou_threshold),
    )
    if len(indices) == 0:
        return []
    return np.array(indices).flatten().tolist()
