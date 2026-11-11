"""Shared ONNX Runtime helpers: sessions, letterbox resizing and NMS.

All learned models in this toolkit run through ONNX Runtime so the app works
on machines where PyTorch's native DLL is blocked (e.g. Smart App Control).
"""

import os

import cv2
import numpy as np
import onnxruntime as ort


def physical_cpu_cores():
    """Return a conservative physical-core count for CPU thread budgeting."""
    try:
        import psutil
        return max(1, int(psutil.cpu_count(logical=False) or 4))
    except Exception:
        return max(1, (os.cpu_count() or 4) // 2)


def make_session(path, threads=0):
    """Create a CPU ONNX Runtime session with a sensible thread count.

    Several sessions (detector, Re-ID, plate, OCR) can be alive at once. If each
    grabs every core they oversubscribe the CPU and everything slows down, so
    by default each session gets a share of the physical cores.
    """
    options = ort.SessionOptions()
    if threads and threads > 0:
        options.intra_op_num_threads = int(threads)
    else:
        cores = physical_cpu_cores()
        options.intra_op_num_threads = max(2, cores // 4)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=["CPUExecutionProvider"])


def input_size(session, default=640):
    """Return the (height, width) a model expects.

    Dynamic models report string dimensions; we fall back to ``default``.
    """
    shape = session.get_inputs()[0].shape
    height = shape[2] if len(shape) > 2 and isinstance(shape[2], int) else default
    width = shape[3] if len(shape) > 3 and isinstance(shape[3], int) else default
    return int(height), int(width)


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
    """BGR uint8 image -> float32 NCHW RGB blob scaled to [0, 1]."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) / 255.0
    return np.transpose(blob, (2, 0, 1))[None, ...]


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
