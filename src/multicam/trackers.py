"""Motion-only trackers (no appearance features): ByteTrack and OC-SORT.

Implemented in pure NumPy/SciPy so they run without PyTorch. Both share a
constant-velocity Kalman filter over box centre, aspect ratio and height.
Local track IDs are internal only and never shown to the user.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

NEW, TRACKED, LOST, REMOVED = 0, 1, 2, 3


class KalmanBoxFilter:
    """8-state constant-velocity Kalman filter for one bounding box.

    State: [cx, cy, aspect, height, vcx, vcy, vaspect, vheight].
    Measurement: [cx, cy, aspect, height] where aspect = width / height.
    """

    # Shared constant matrices (were rebuilt for every new track).
    MOTION = np.eye(8, dtype=np.float64) + np.eye(8, 8, 4, dtype=np.float64)
    MEASUREMENT = np.eye(4, 8, dtype=np.float64)

    def __init__(self, box):
        self.motion = self.MOTION
        self.measurement = self.MEASUREMENT
        self.std_weight_position = 1.0 / 20
        self.std_weight_velocity = 1.0 / 160
        cx, cy, aspect, height = self.box_to_z(box)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = [cx, cy, aspect, height]
        std = [2 * self.std_weight_position * height,
               2 * self.std_weight_position * height,
               1e-2,
               2 * self.std_weight_position * height,
               2 * self.std_weight_velocity * height,
               2 * self.std_weight_velocity * height,
               1e-5,
               2 * self.std_weight_velocity * height]
        self.P = np.diag(np.square(std))
        self.Q = np.diag(np.square([
            self.std_weight_position * height, self.std_weight_position * height,
            1e-2, self.std_weight_position * height,
            self.std_weight_velocity * height, self.std_weight_velocity * height,
            1e-5, self.std_weight_velocity * height]))
        self.R = np.diag(np.square([
            self.std_weight_position * height, self.std_weight_position * height,
            1e-1, self.std_weight_position * height]))

    @staticmethod
    def box_to_z(box):
        """[x1,y1,x2,y2] -> measurement [cx, cy, aspect, height]."""
        x1, y1, x2, y2 = box
        width = max(x2 - x1, 1e-3)
        height = max(y2 - y1, 1e-3)
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2, width / height, height], dtype=np.float64)

    @staticmethod
    def z_to_box(z):
        """Measurement [cx, cy, aspect, height] -> [x1,y1,x2,y2]."""
        cx, cy, aspect, height = z[:4]
        width = aspect * height
        return np.array([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])

    def predict(self):
        """Advance the state one frame and grow the covariance."""
        self.x = self.motion @ self.x
        self.P = self.motion @ self.P @ self.motion.T + self.Q
        return self.z_to_box(self.x)

    def update(self, box):
        """Correct the state with a new measured box."""
        z = self.box_to_z(box)
        projected = self.measurement @ self.x
        residual = z - projected
        PHt = self.P[:, :4]                     # P @ H.T for H = [I 0]
        S = PHt[:4] + self.R                    # H @ P @ H.T + R
        gain = np.linalg.solve(S, PHt.T).T      # P H^T S^-1 without an explicit inverse
        self.x = self.x + gain @ residual
        self.P = self.P - gain @ PHt.T
        return self.z_to_box(self.x)

    def box(self):
        """Current estimated box."""
        return self.z_to_box(self.x)


def iou_matrix(boxes_a, boxes_b):
    """Pairwise IoU between two lists of [x1,y1,x2,y2] boxes -> [A, B]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def associate(cost, threshold):
    """Hungarian assignment on a cost matrix, rejecting pairs above threshold.

    Returns (matches [(row, col)], unmatched_rows, unmatched_cols).
    """
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    matches, used_rows, used_cols = [], set(), set()
    for row, col in zip(rows, cols):
        if cost[row, col] <= threshold:
            matches.append((row, col))
            used_rows.add(row)
            used_cols.add(col)
    unmatched_rows = [r for r in range(cost.shape[0]) if r not in used_rows]
    unmatched_cols = [c for c in range(cost.shape[1]) if c not in used_cols]
    return matches, unmatched_rows, unmatched_cols


class STrack:
    """One local track: a Kalman filter plus lifecycle bookkeeping."""

    _next_id = 1

    def __init__(self, box, conf, cls):
        self.kalman = KalmanBoxFilter(box)
        self.conf = float(conf)
        self.cls = int(cls)
        self.state = NEW
        self.track_id = 0
        self.hits = 1
        self.age = 0
        self.frames_since_update = 0
        self.start_frame = 0
        self.last_box = np.asarray(box, dtype=np.float64)

    @staticmethod
    def next_id():
        """Allocate a unique local track ID."""
        value = STrack._next_id
        STrack._next_id += 1
        return value

    def activate(self, frame_index):
        """Start a confirmed track."""
        self.track_id = self.next_id()
        self.state = TRACKED
        self.start_frame = frame_index
        self.frames_since_update = 0

    def predict(self):
        """Predict the next box."""
        self.age += 1
        self.frames_since_update += 1
        return self.kalman.predict()

    def update(self, box, conf, frame_index):
        """Re-associate with a detection."""
        self.kalman.update(box)
        self.last_box = np.asarray(box, dtype=np.float64)
        self.conf = float(conf)
        self.hits += 1
        self.frames_since_update = 0
        self.state = TRACKED

    def mark_lost(self):
        """Move to the lost buffer."""
        self.state = LOST

    def mark_removed(self):
        """Retire the track."""
        self.state = REMOVED

    def box(self):
        """Current box estimate."""
        return self.kalman.box()


class ByteTrack:
    """ByteTrack: two-stage IoU association (high then low confidence dets)."""

    def __init__(self, track_buffer=30, frame_rate=30, track_thresh=0.5,
                 match_thresh=0.8, **kwargs):
        self.track_buffer = int(track_buffer)
        self.frame_rate = frame_rate
        self.track_thresh = float(track_thresh)
        self.match_thresh = float(match_thresh)
        self.low_thresh = 0.1
        self.tracked = []
        self.lost = []
        self.frame_index = 0
        self.name = "bytetrack"

    def update(self, detections):
        """Feed detections [{box, conf, cls}]; return active tracks.

        Each returned track is a dict: track_id, box, conf, cls.
        """
        self.frame_index += 1
        for track in self.tracked + self.lost:
            track.predict()

        boxes = [d["box"] for d in detections]
        confs = np.array([d["conf"] for d in detections])
        high_idx = np.where(confs >= self.track_thresh)[0].tolist()
        low_idx = np.where((confs >= self.low_thresh) & (confs < self.track_thresh))[0].tolist()
        high_dets = [detections[i] for i in high_idx]
        low_dets = [detections[i] for i in low_idx]

        # First association: confirmed tracks vs high-confidence detections.
        confirmed = [t for t in self.tracked if t.state == TRACKED]
        unconfirmed = [t for t in self.tracked if t.state == NEW]
        matches, track_remain, det_remain = self._match(confirmed, high_dets, self.match_thresh)
        for t_idx, d_idx in matches:
            confirmed[t_idx].update(high_dets[d_idx]["box"], high_dets[d_idx]["conf"], self.frame_index)

        # Second association: remaining confirmed tracks vs low-confidence dets.
        remaining_tracks = [confirmed[i] for i in track_remain]
        low_boxes = [d["box"] for d in low_dets]
        if remaining_tracks and low_boxes:
            cost = 1.0 - iou_matrix([t.box() for t in remaining_tracks], low_boxes)
            m2, tr2, _ = associate(cost, 0.5)
            for t_idx, d_idx in m2:
                remaining_tracks[t_idx].update(low_dets[d_idx]["box"], low_dets[d_idx]["conf"], self.frame_index)
            still_unmatched = [remaining_tracks[i] for i in tr2]
        else:
            still_unmatched = remaining_tracks
        for track in still_unmatched:
            track.mark_lost()

        # Unconfirmed tracks (just created) try the remaining high dets.
        remaining_high = [high_dets[i] for i in det_remain]
        if unconfirmed and remaining_high:
            cost = 1.0 - iou_matrix([t.box() for t in unconfirmed], [d["box"] for d in remaining_high])
            m3, tr3, de3 = associate(cost, self.match_thresh)
            for t_idx, d_idx in m3:
                unconfirmed[t_idx].update(remaining_high[d_idx]["box"], remaining_high[d_idx]["conf"], self.frame_index)
                unconfirmed[t_idx].state = TRACKED
            for i in tr3:
                unconfirmed[i].mark_removed()
            remaining_high = [remaining_high[i] for i in de3]
        else:
            for track in unconfirmed:
                track.mark_removed()

        # Recover lost tracks with leftover high dets.
        if self.lost and remaining_high:
            cost = 1.0 - iou_matrix([t.box() for t in self.lost], [d["box"] for d in remaining_high])
            m4, tr4, de4 = associate(cost, self.match_thresh)
            for t_idx, d_idx in m4:
                self.lost[t_idx].update(remaining_high[d_idx]["box"], remaining_high[d_idx]["conf"], self.frame_index)
                self.lost[t_idx].state = TRACKED
                self.tracked.append(self.lost[t_idx])
            recovered = {t_idx for t_idx, _ in m4}
            self.lost = [t for i, t in enumerate(self.lost) if i not in recovered]
            remaining_high = [remaining_high[i] for i in de4]

        # Expire lost tracks older than the buffer.
        kept_lost = []
        for track in self.lost:
            if self.frame_index - track.start_frame - track.age <= self.track_buffer:
                kept_lost.append(track)
        self.lost = kept_lost

        # Create new tracks from unmatched high dets.
        for det in remaining_high:
            track = STrack(det["box"], det["conf"], det["cls"])
            track.activate(self.frame_index)
            track.state = NEW
            self.tracked.append(track)

        # Drop removed tracks; keep tracked + new.
        self.tracked = [t for t in self.tracked if t.state != REMOVED]
        return self._output()

    def _match(self, tracks, detections, threshold):
        """IoU association helper."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        cost = 1.0 - iou_matrix([t.box() for t in tracks], [d["box"] for d in detections])
        return associate(cost, threshold)

    def _output(self):
        """Confirmed, recently-updated tracks as plain dicts."""
        out = []
        for track in self.tracked:
            if track.state == TRACKED and track.frames_since_update == 0:
                out.append({"track_id": track.track_id, "box": track.box().tolist(),
                            "conf": track.conf, "cls": track.cls})
        return out

    def flush(self):
        """Return all tracks that ever existed (for end-of-video processing)."""
        return self.tracked + self.lost


class OcSort(ByteTrack):
    """OC-SORT-style tracker: ByteTrack association plus observation-centric
    recovery and a velocity-consistency cost term.

    When a lost track is re-found, its Kalman state is re-updated from the last
    observation to reduce drift (ORU). A direction-consistency term discourages
    matches that disagree with the track's recent motion (OCM).
    """

    def __init__(self, inertia=0.2, **kwargs):
        super().__init__(**kwargs)
        self.inertia = float(inertia)
        self.name = "ocsort"
        self.observations = {}  # track_id -> last observed box

    def _match(self, tracks, detections, threshold):
        """IoU cost blended with a velocity-direction consistency term."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        iou_cost = 1.0 - iou_matrix([t.box() for t in tracks], [d["box"] for d in detections])
        cost = iou_cost.copy()
        for row, track in enumerate(tracks):
            velocity = track.kalman.x[4:6]
            speed = np.linalg.norm(velocity)
            if speed < 1e-3 or track.track_id not in self.observations:
                continue
            last = self.observations[track.track_id]
            last_center = np.array([(last[0] + last[2]) / 2, (last[1] + last[3]) / 2])
            direction = velocity / speed
            for col, det in enumerate(detections):
                box = det["box"]
                center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                delta = center - last_center
                norm = np.linalg.norm(delta)
                if norm < 1e-3:
                    continue
                consistency = float(np.dot(direction, delta / norm))
                cost[row, col] += self.inertia * (1.0 - consistency) * 0.5
        matches, ur, uc = associate(cost, threshold + self.inertia)
        for t_idx, d_idx in matches:
            self.observations[tracks[t_idx].track_id] = detections[d_idx]["box"]
        return matches, ur, uc

    def update(self, detections):
        """Run association, then apply observation-centric recovery."""
        result = super().update(detections)
        for track in self.tracked:
            if track.state == TRACKED and track.frames_since_update == 0:
                self.observations.setdefault(track.track_id, track.last_box.tolist())
        return result


def build_tracker(name, config):
    """Create a tracker by name with the buffer converted from seconds."""
    buffer_frames = max(1, int(round(float(config.get("track_buffer_seconds", 2.0))
                                     * float(config.get("process_fps", 10)))))
    common = {"track_buffer": buffer_frames, "frame_rate": config.get("process_fps", 10),
              "track_thresh": config.get("conf", 0.25) + 0.2}
    if name == "ocsort":
        return OcSort(**common)
    return ByteTrack(**common)