"""Where and when: camera geometry as evidence for cross-camera links.

Appearance alone cannot link a person whose look changes between camera
angles. These cameras watch overlapping parts of one plaza, so position on the
ground is a second, independent kind of evidence:

  same moment     a person seen in two cameras at once stands on the SAME spot
                  of ground. A homography (a 3x3 plane-to-plane mapping) moves a
                  foot point from one camera's picture to another's; the
                  mismatch, in body heights, is near 0 for the same person.
  one after       a person who leaves one camera and appears in another must
  the other       have walked there: distance / time gap, in body heights per
                  second, must be a walking speed.

The homographies and the worth of each piece of evidence are learned from the
human labels (tools/fit_camera_geometry.py) and stored in one JSON file per
site. Evidence is turned into a shift of the appearance distance:

    effective distance = appearance distance - evidence

where evidence = log likelihood ratio / k (naive Bayes: the log odds of
"same person" add up; k converts log odds into appearance-distance units, from
a logistic fit of same/different on appearance distance). Positive evidence
(same spot) lowers the distance; contradicting evidence (somewhere else at the
same moment, impossible speed) raises it. The existing thresholds, margin and
rules then apply to the effective distance unchanged.

The file is only used when every camera in it matches a video of the run (name,
size and frame count), so it can never be applied to other footage.
"""

import json
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT

GEOMETRY_DIR = PROJECT_ROOT / "models" / "geometry"


def foot(box):
    """Foot point (bottom centre) and height of a box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, y2, max(y2 - y1, 1.0)


def apply_h(matrix, x, y):
    v = matrix @ np.array([x, y, 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return v[0] / v[2], v[1] / v[2]


def as_array(path):
    """A foot path [(t, x, y, h), ...] as an (N, 4) float array sorted by time."""
    a = np.asarray(path, dtype=np.float64).reshape(-1, 4)
    return a[np.argsort(a[:, 0], kind="stable")] if len(a) > 1 else a


def interpolate_many(path, times, max_gap=1.6):
    """Foot points of ``path`` (N, 4) at ``times``: (x, y, h, valid) arrays.

    Valid only inside the path's time span and where the two neighbouring
    samples are at most ``max_gap`` seconds apart.
    """
    times = np.asarray(times, dtype=np.float64)
    if len(path) == 0:
        return np.zeros(len(times)), np.zeros(len(times)), np.ones(len(times)), np.zeros(len(times), bool)
    t = path[:, 0]
    valid = (times >= t[0] - 0.05) & (times <= t[-1] + 0.05)
    i = np.clip(np.searchsorted(t, times), 1, max(len(t) - 1, 1))
    if len(t) > 1:
        valid &= (t[i] - t[i - 1]) <= max_gap
    x = np.interp(times, t, path[:, 1])
    y = np.interp(times, t, path[:, 2])
    h = np.interp(times, t, path[:, 3])
    return x, y, h, valid


def apply_h_many(matrix, x, y):
    v = matrix @ np.vstack([x, y, np.ones_like(x)])
    w = np.where(np.abs(v[2]) < 1e-9, np.nan, v[2])
    return v[0] / w, v[1] / w


class CameraGeometry:
    """Homographies between camera pictures + the learned worth of the evidence."""

    def __init__(self, data, model=None):
        self.data = data
        self.cameras = data["cameras"]
        self.h = {}
        for key, matrix in data["homographies"].items():
            a, b = key.split(">")
            m = np.array(matrix, dtype=np.float64)
            self.h[(a, b)] = m
            self.h.setdefault((b, a), np.linalg.inv(m))
        ev = data["evidence"]
        # k (and a, prior) convert evidence into the Re-ID model's own distance units
        own = (ev.get("appearance") or {}).get(model) or {}
        self.model = model if own else None
        self.k = float(own.get("k", ev["k"]))
        self.sim_edges = np.array(ev["same_moment"]["edges"], dtype=np.float64)
        self.sim_llr = np.array(ev["same_moment"]["llr"], dtype=np.float64)
        self.seq_edges = np.array(ev["one_after"]["edges"], dtype=np.float64)
        self.seq_llr = np.array(ev["one_after"]["llr"], dtype=np.float64)
        self.max_gap = float(ev["one_after"].get("max_gap", 20.0))
        self.min_shared = int(ev["same_moment"].get("min_samples", 3))
        self.cap = (float(ev.get("min_shift", -0.6)), float(ev.get("max_shift", 0.4)))
        # Appearance distance that says nothing (P(same) = the prior), used when
        # a track has no usable picture: then only where and when can decide.
        prior = float(own.get("prior_same", ev.get("prior_same", 0.043)))
        a = float(own.get("a", ev.get("a", 13.75)))
        self.neutral_distance = float((a - np.log(prior / (1.0 - prior))) / self.k)

    # ------------------------------------------------------------ loading
    @classmethod
    def for_videos(cls, videos, folder=GEOMETRY_DIR, model=None):
        """The geometry file whose cameras all match these videos, or None.

        videos: [{"name", "width", "height", "frame_count"}, ...]. Returns
        (geometry, {camera name -> run camera id}) or (None, None).
        """
        by_name = {v.get("name"): v for v in videos}
        for path in sorted(Path(folder).glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            cams = data.get("cameras") or {}
            ok = bool(cams)
            for name, info in cams.items():
                v = by_name.get(name)
                if v is None or any(int(v.get(k) or 0) != int(info.get(k) or 0)
                                    for k in ("width", "height", "frame_count")):
                    ok = False
                    break
            if ok:
                geometry = cls(data, model=model)
                geometry.path = path
                return geometry, {name: by_name[name].get("camera_id", name) for name in cams}
        return None, None

    # ------------------------------------------------------------ evidence
    def mapped(self, cam_from, cam_to, x, y):
        m = self.h.get((cam_from, cam_to))
        return None if m is None else apply_h(m, x, y)

    def same_moment_error(self, cam_a, path_a, cam_b, path_b):
        """Median foot-point mismatch in body heights (camera b's scale), or None.

        Paths are (N, 4) arrays (see as_array). Compared at path_b's own times
        where path_a is known.
        """
        m = self.h.get((cam_a, cam_b))
        if m is None or len(path_a) == 0 or len(path_b) == 0:
            return None
        if path_a[0, 0] > path_b[-1, 0] or path_b[0, 0] > path_a[-1, 0]:
            return None
        x, y, _, valid = interpolate_many(path_a, path_b[:, 0])
        if valid.sum() < self.min_shared:
            return None
        qx, qy = apply_h_many(m, x[valid], y[valid])
        b = path_b[valid]
        errors = np.hypot(qx - b[:, 1], qy - b[:, 2]) / np.maximum(b[:, 3], 1.0)
        errors = errors[np.isfinite(errors)]
        return float(np.median(errors)) if len(errors) >= self.min_shared else None

    def walking_speed(self, cam_a, last_a, cam_b, first_b):
        """Body heights per second from a's last foot point to b's first, or None."""
        gap = first_b[0] - last_a[0]
        if not (0.0 < gap <= self.max_gap) or (cam_a, cam_b) not in self.h:
            return None
        q = self.mapped(cam_a, cam_b, float(last_a[1]), float(last_a[2]))
        if q is None:
            return None
        return float(np.hypot(q[0] - first_b[1], q[1] - first_b[2]) / max(float(first_b[3]), 1.0) / max(gap, 0.5))

    @staticmethod
    def _lookup(edges, llr, value):
        return float(llr[min(int(np.searchsorted(edges, value, side="right")) - 1, len(llr) - 1)])

    def evidence(self, cam, path, others):
        """Evidence (in appearance-distance units) that a track is this identity.

        cam, path: the new track's camera and foot path, an (N, 4) array.
        others: the identity's paths in OTHER cameras: [(camera, (N, 4) array), ...].
        Returns (shift, details): shift > 0 supports "same person".
        Same-moment evidence wins over one-after-the-other evidence: if the
        identity is visible elsewhere at the same time, where it stands decides.
        """
        if len(path) == 0:
            return 0.0, None
        best_sim, best_seq = None, None
        for other_cam, other in others:
            if other_cam == cam or len(other) == 0:
                continue
            error = self.same_moment_error(other_cam, other, cam, path)
            if error is not None:
                best_sim = error if best_sim is None else min(best_sim, error)
                continue
            if other[-1, 0] < path[0, 0]:
                speed = self.walking_speed(other_cam, other[-1], cam, path[0])
                if speed is not None:
                    best_seq = speed if best_seq is None else min(best_seq, speed)
        if best_sim is not None:
            llr, kind, value = self._lookup(self.sim_edges, self.sim_llr, best_sim), "same moment", best_sim
        elif best_seq is not None:
            llr, kind, value = self._lookup(self.seq_edges, self.seq_llr, best_seq), "one after the other", best_seq
        else:
            return 0.0, None
        shift = float(np.clip(llr / self.k, self.cap[0], self.cap[1]))
        return shift, {"kind": kind, "value": round(value, 3), "shift": round(shift, 3)}
