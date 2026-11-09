"""Appearance embeddings for people and vehicles (no face recognition).

Backends:
  onnx      - a Re-ID model (e.g. OSNet) running on ONNX Runtime.
  histogram - a classical colour/texture descriptor, always available, used as
              a no-weights baseline. Clearly NOT a learned Re-ID model.
  stub      - self-test only.

Embeddings are L2-normalised. The OSNet ONNX export expects ImageNet
normalisation and a fixed batch size, so crops are batched and padded.
"""

import cv2
import numpy as np

from .matching import l2_normalize
from .onnx_backend import make_session

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class OsnetOnnxReID:
    """OSNet-family Re-ID embedder on ONNX Runtime (fixed batch size)."""

    def __init__(self, weights, input_hw=(256, 128), threads=0):
        self.session = make_session(weights, threads)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.batch = shape[0] if isinstance(shape[0], int) and shape[0] > 0 else 16
        self.height = shape[2] if isinstance(shape[2], int) else input_hw[0]
        self.width = shape[3] if isinstance(shape[3], int) else input_hw[1]
        self.dim = self.session.get_outputs()[0].shape[-1]
        self.name = "osnet_onnx"

    def _preprocess(self, crop):
        """Resize, BGR->RGB, scale and ImageNet-normalise one crop to CHW."""
        resized = cv2.resize(crop, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(rgb, (2, 0, 1))

    def embed(self, crops):
        """Return an [N, dim] array of L2-normalised embeddings for N crops."""
        if not crops:
            return np.zeros((0, self.dim), dtype=np.float32)
        tensors = [self._preprocess(c) for c in crops]
        outputs = []
        for start in range(0, len(tensors), self.batch):
            chunk = tensors[start:start + self.batch]
            real = len(chunk)
            while len(chunk) < self.batch:  # pad to the fixed batch size
                chunk.append(chunk[-1])
            batch = np.stack(chunk).astype(np.float32)
            out = self.session.run(None, {self.input_name: batch})[0]
            outputs.append(out[:real])
        embeddings = np.concatenate(outputs, axis=0)
        return np.stack([l2_normalize(row) for row in embeddings])

    def embed_track(self, crops):
        """Average a track's crop embeddings into one L2-normalised vector."""
        embeddings = self.embed(crops)
        if len(embeddings) == 0:
            return None
        return l2_normalize(embeddings.mean(axis=0))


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
    return OsnetOnnxReID(path, input_hw=tuple(size), threads=config.get("threads", 0))