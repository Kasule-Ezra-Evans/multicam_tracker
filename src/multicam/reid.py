"""Appearance embeddings for people and vehicles (no face recognition).

Backends:
  onnx      - a Re-ID model (e.g. OSNet) running on ONNX Runtime.
  histogram - a classical colour/texture descriptor, always available, used as
              a no-weights baseline. Clearly NOT a learned Re-ID model.
  stub      - self-test only.

Embeddings are L2-normalised. The OSNet ONNX export expects ImageNet
normalisation; crops of many tracks are embedded together in one call.
"""

import cv2
import numpy as np

from .matching import l2_normalize
from .inference import ModelRunner

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class OsnetOnnxReID:
    """OSNet-family Re-ID embedder (iGPU via OpenVINO, or CPU ONNX Runtime).

    The public OSNet exports declare a fixed batch of 16. The runner re-declares
    the batch as flexible, so a track with 3 crops costs 3 crops instead of 16,
    and crops of many tracks are embedded together in one call.
    """

    def __init__(self, weights, input_hw=(256, 128), threads=0, device="cpu", precision="f16",
                 input_format="imagenet_rgb", adapter=None):
        self.runner = ModelRunner(weights, device=device, threads=threads,
                                  flexible_batch=True, precision=precision)
        # Optional layer trained on OUR people on top of the frozen model
        # (training/train_adapter.py): y = normalize((x - mean) @ M + bias).
        self.adapter = None
        if adapter:
            saved = np.load(adapter)
            self.adapter = (saved["mean"].astype(np.float32), saved["M"].astype(np.float32),
                            saved["bias"].astype(np.float32))
        # imagenet_rgb: RGB, /255, ImageNet mean/std (OSNet exports).
        # bgr255: raw BGR 0-255, normalisation built into the model (Intel OMZ).
        self.input_format = input_format
        declared = self.runner.declared or [None, 3, None, None]
        self.height = declared[2] if len(declared) > 2 and declared[2] else input_hw[0]
        self.width = declared[3] if len(declared) > 3 and declared[3] else input_hw[1]
        self.batch = self.runner.preferred_batch
        self.dim = None
        self.name = "osnet_onnx"

    @property
    def device(self):
        return self.runner.description

    def _preprocess(self, crops):
        """Crops -> one NCHW float32 tensor (resize, BGR->RGB, ImageNet norm)."""
        if self.input_format == "bgr255":
            return cv2.dnn.blobFromImages(crops, scalefactor=1.0, size=(self.width, self.height),
                                          swapRB=False)
        blob = cv2.dnn.blobFromImages(crops, scalefactor=1.0 / 255.0,
                                      size=(self.width, self.height), swapRB=True)
        blob -= IMAGENET_MEAN.reshape(1, 3, 1, 1)
        blob /= IMAGENET_STD.reshape(1, 3, 1, 1)
        return blob

    def embed(self, crops):
        """Return an [N, dim] array of L2-normalised embeddings for N crops."""
        crops = [c for c in crops if c is not None and c.size > 0]
        if not crops:
            return np.zeros((0, self.dim or 512), dtype=np.float32)
        out = self.runner.run_batched(self._preprocess(crops)).astype(np.float32)
        self.dim = out.shape[1]
        out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        if self.adapter is not None:
            mean, matrix, bias = self.adapter
            out = (out - mean) @ matrix + bias
            out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out

    def embed_track(self, crops):
        """Average a track's crop embeddings into one L2-normalised vector."""
        embeddings = self.embed(crops)
        if len(embeddings) == 0:
            return None
        return l2_normalize(embeddings.mean(axis=0))


def embed_tracks(embedder, crop_groups):
    """Embed several tracks' crops in ONE model call; one vector per group.

    crop_groups: list of lists of BGR crops. Returns a list of L2-normalised
    mean embeddings (None for a group without usable crops).
    """
    if embedder is None:
        return [None] * len(crop_groups)
    flat, owners = [], []
    for index, crops in enumerate(crop_groups):
        for crop in crops:
            if crop is not None and crop.size > 0:
                flat.append(crop)
                owners.append(index)
    results = [None] * len(crop_groups)
    if not flat:
        return results
    embeddings = embedder.embed(flat)
    owners = np.asarray(owners)
    for index in range(len(crop_groups)):
        rows = embeddings[owners == index]
        if len(rows):
            results[index] = l2_normalize(rows.mean(axis=0))
    return results


class HistogramReID:
    """Classical appearance baseline: HSV colour histogram + edge density.

    Needs no weights and runs anywhere. It is NOT a learned Re-ID model and is
    labelled as such in the registry; use it to exercise the pipeline, not to
    claim Re-ID accuracy.
    """

    def __init__(self, bins=(8, 8, 8), **kwargs):
        self.bins = bins
        self.dim = int(np.prod(bins)) + 16
        self.name = "histogram"

    def _descriptor(self, crop):
        """One fixed-length descriptor for a crop."""
        resized = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, list(self.bins),
                            [0, 180, 0, 256, 0, 256]).flatten()
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        # 16 regional edge-density features add a little texture information.
        edges = cv2.Canny(gray, 50, 150)
        blocks = [edges[r:r + 32, c:c + 16].mean()
                  for r in range(0, 128, 32) for c in range(0, 64, 16)]
        vector = np.concatenate([hist, np.array(blocks, dtype=np.float32)])
        return l2_normalize(vector)

    def embed(self, crops):
        """Return [N, dim] descriptors."""
        if not crops:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._descriptor(c) for c in crops])

    def embed_track(self, crops):
        """Average descriptor for a track."""
        embeddings = self.embed(crops)
        if len(embeddings) == 0:
            return None
        return l2_normalize(embeddings.mean(axis=0))


class StubReID:
    """Self-test embedder: vector from the crop's mean colour (no weights)."""

    def __init__(self, dim=32, **kwargs):
        self.dim = dim
        self.name = "stub"

    def embed(self, crops):
        """Deterministic vector per crop colour."""
        out = []
        for crop in crops:
            mean = cv2.resize(crop, (4, 4)).reshape(-1, 3).mean(axis=0)
            base = np.zeros(self.dim, dtype=np.float32)
            base[:3] = mean / 255.0
            out.append(l2_normalize(base))
        return np.stack(out) if out else np.zeros((0, self.dim), dtype=np.float32)

    def embed_track(self, crops):
        """Average stub embedding."""
        embeddings = self.embed(crops)
        return l2_normalize(embeddings.mean(axis=0)) if len(embeddings) else None


def adapter_path(entry):
    """Path of the entry's trained layer (registry key 'adapter'), or None."""
    if not entry.get("adapter"):
        return None
    from .config import PROJECT_ROOT
    return str(PROJECT_ROOT / entry["adapter"])


def build_reid(entry, config, domain="person"):
    """Create an embedder from a registry entry."""
    from .registry import weights_path
    backend = entry.get("backend", "onnx")
    if backend == "histogram":
        return HistogramReID()
    if backend == "stub":
        return StubReID()
    path = weights_path(entry)
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"Re-ID weights missing for '{entry['name']}'. "
            f"Run: python manage_models.py download --model {entry['name']} --domain {domain}"
        )
    key = "reid_input_size" if domain == "person" else "vehicle_reid_input_size"
    size = config.get(key) or (256, 128)
    return OsnetOnnxReID(path, input_hw=tuple(size),
                         threads=config.get("reid_threads", config.get("threads", 0)),
                         device=config.get("device", "cpu"),
                         precision=config.get("gpu_precision", "f16"),
                         input_format=entry.get("input_format", "imagenet_rgb"),
                         adapter=adapter_path(entry))