"""Cross-camera identity matching.

People: whole-body Re-ID embeddings only (no face recognition anywhere).
Cars: confident plate text first, vehicle appearance second, new ID otherwise.

Tracks that become ready in the same processing step are matched to the
gallery together with the Hungarian algorithm. A global ID that already has
an active track in a camera cannot be given to a second track in that camera.
"""

import time

import numpy as np
from scipy.optimize import linear_sum_assignment


def l2_normalize(vector):
    """Return a unit-length copy of a vector (zero vectors stay zero)."""
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else vector


def cosine_distance(a, b):
    """Cosine distance between two L2-normalised embeddings, in [0, 2]."""
    return float(1.0 - np.dot(a, b))


class Identity:
    """One global identity: a few recent embeddings, cameras seen, activity."""

    def __init__(self, global_id, object_class, now, seeded=False):
        self.global_id = global_id
        self.object_class = object_class
        self.embeddings = []          # most recent last
        self.plate = None             # confident plate text (cars only, never expires)
        self.first_seen = now
        self.last_seen = now
        self.cameras = {}             # camera_id -> {"first": t, "last": t}
        self.active_cameras = set()   # cameras with a live track right now
        self.seeded = seeded          # created from a user click
        self.tracks = []              # track keys linked to this ID

    def add_embedding(self, embedding, limit):
        """Store an embedding, keeping only the most recent ``limit``."""
        self.embeddings.append(np.asarray(embedding, dtype=np.float32))
        if len(self.embeddings) > limit:
            self.embeddings = self.embeddings[-limit:]
        self._matrix = None

    def matrix(self):
        """Stored embeddings as one [K, dim] array (cached until changed)."""
        cached = getattr(self, "_matrix", None)
        if cached is None and self.embeddings:
            cached = self._matrix = np.stack(self.embeddings).astype(np.float32)
        return cached

    def touch(self, camera_id, now):
        """Record that this identity was seen in a camera at a time."""
        self.last_seen = now
        if camera_id not in self.cameras:
            self.cameras[camera_id] = {"first": now, "last": now}
        else:
            self.cameras[camera_id]["last"] = now

    def distance_to(self, embedding):
        """Minimum cosine distance over stored embeddings (inf when empty)."""
        if not self.embeddings:
            return float("inf")
        return min(cosine_distance(embedding, stored) for stored in self.embeddings)


class Gallery:
    """The set of global identities, with matching and expiry rules."""

    def __init__(self, match_threshold, margin_threshold, embeddings_per_id,
                 ttl_seconds, object_class="person", id_start=1):
        self.match_threshold = float(match_threshold)
        self.margin_threshold = float(margin_threshold)
        self.embeddings_per_id = int(embeddings_per_id)
        self.ttl_seconds = float(ttl_seconds)
        self.object_class = object_class
        self.identities = {}
        self._next_id = int(id_start)

    def new_id(self):
        """Allocate the next free integer global ID."""
        while self._next_id in self.identities:
            self._next_id += 1
        value = self._next_id
        self._next_id += 1
        return value

    def seed(self, embedding, now, global_id=None, plate=None, camera_id=None):
        """Create an identity from a user click (or other prior evidence)."""
        if global_id is None:
            global_id = self.new_id()
        identity = Identity(global_id, self.object_class, now, seeded=True)
        if embedding is not None:
            identity.add_embedding(embedding, self.embeddings_per_id)
        if plate:
            identity.plate = plate
        if camera_id:
            identity.touch(camera_id, now)
        self.identities[global_id] = identity
        if global_id >= self._next_id:
            self._next_id = global_id + 1
        return identity

    def expire(self, now):
        """Remove identities not seen for ttl_seconds (seeded ones stay)."""
        expired = [gid for gid, ident in self.identities.items()
                   if not ident.seeded and now - ident.last_seen > self.ttl_seconds]
        for gid in expired:
            del self.identities[gid]
        return expired

    def set_active(self, global_id, camera_id, active):
        """Mark whether an identity currently has a live track in a camera."""
        identity = self.identities.get(global_id)
        if identity is None:
            return
        if active:
            identity.active_cameras.add(camera_id)
        else:
            identity.active_cameras.discard(camera_id)

    def _eligible(self, camera_id, extra_filter=None):
        """IDs that may take a track from this camera and have embeddings."""
        return [gid for gid, ident in self.identities.items()
                if camera_id not in ident.active_cameras
                and ident.embeddings
                and (extra_filter is None or extra_filter(ident))]

    def distance_matrix(self, embeddings, gids):
        """[tracks x identities] min cosine distance, in one matrix product."""
        if not gids or len(embeddings) == 0:
            return np.zeros((len(embeddings), 0), dtype=np.float64)
        blocks = [self.identities[gid].matrix() for gid in gids]
        stacked = np.concatenate(blocks, axis=0)                       # [E, dim]
        starts = np.cumsum([0] + [len(b) for b in blocks[:-1]])
        queries = np.stack([np.asarray(e, dtype=np.float32) for e in embeddings])
        distances = 1.0 - queries @ stacked.T                         # [T, E]
        return np.minimum.reduceat(distances, starts, axis=1).astype(np.float64)

    @staticmethod
    def _margins(row):
        """Distance gap to the next-best identity for every column of one row."""
        order = np.argsort(row, kind="stable")
        margins = np.full(len(row), float("inf"))
        sorted_row = row[order]
        margins[order[:-1]] = sorted_row[1:] - sorted_row[:-1]
        return margins

    def candidates(self, embedding, camera_id, extra_filter=None):
        """Score every eligible identity against one track embedding.

        Returns a list of (distance, global_id, margin) sorted by distance.
        The same-camera sanity rule excludes IDs already active in this camera.
        """
        gids = self._eligible(camera_id, extra_filter)
        if not gids:
            return []
        row = self.distance_matrix([embedding], gids)[0]
        margins = self._margins(row)
        order = np.argsort(row, kind="stable")
        return [(float(row[i]), gids[i], float(margins[i])) for i in order]

    def match_tracks(self, tracks, camera_id, now, extra_filter=None):
        """Match a batch of ready tracks to the gallery with the Hungarian method.

        tracks: list of dicts with at least {"track_key", "embedding"}.
        Returns a list of result dicts in the same order:
          global_id, matched_by ('appearance' or 'new'), distance, margin, uncertain.
        """
        self.expire(now)
        results = [None] * len(tracks)
        if not tracks:
            return results

        eligible = self._eligible(camera_id, extra_filter)
        # Cost matrix: rows = tracks, cols = identities; unmatched tracks fall
        # through to "new". One matrix product instead of nested Python loops.
        big = 1e6
        cost = np.full((len(tracks), max(len(eligible), 1)), big, dtype=np.float64)
        if eligible:
            cost[:, :len(eligible)] = self.distance_matrix([t["embedding"] for t in tracks], eligible)
        rows, cols = linear_sum_assignment(cost)
        assigned_ids = set()
        for row, col in zip(rows, cols):
            if col >= len(eligible):
                continue
            distance = float(cost[row, col])
            if distance > self.match_threshold:
                continue
            gid = eligible[col]
            if gid in assigned_ids:
                continue
            assigned_ids.add(gid)
            margin = float(self._margins(cost[row, :len(eligible)])[col])
            results[row] = {
                "global_id": gid, "matched_by": "appearance", "distance": distance,
                "margin": margin, "uncertain": margin < self.margin_threshold,
            }

        for row, track in enumerate(tracks):
            if results[row] is None:
                gid = self.new_id()
                identity = Identity(gid, self.object_class, now)
                self.identities[gid] = identity
                results[row] = {"global_id": gid, "matched_by": "new",
                                "distance": None, "margin": None, "uncertain": False}
            gid = results[row]["global_id"]
            identity = self.identities[gid]
            identity.add_embedding(tracks[row]["embedding"], self.embeddings_per_id)
            identity.touch(camera_id, now)
            identity.tracks.append(track["track_key"])
        return results


def link_car(track, gallery, camera_id, now, mode="plate_then_appearance",
             vehicle_threshold=0.3, margin_threshold=0.05, plate_max_edits=1,
             look_alikes=None):
    """Link one finished car track: plate first, appearance second, else new.

    Plate comparison is fuzzy (look-alike aware) so S/5 or 0/O reads of the same
    plate still match. track: {"track_key", "plate", "embedding"}.
    Returns result dict with matched_by in ('plate', 'appearance', 'new').
    """
    from .plates import plates_match
    gallery.expire(now)
    plate = track.get("plate")
    embedding = track.get("embedding")

    def same_plate(a, b):
        return plates_match(a, b, max_edits=plate_max_edits, look_alikes=look_alikes)

    def finish(gid, matched_by, distance=None, margin=None):
        identity = gallery.identities[gid]
        if embedding is not None:
            identity.add_embedding(embedding, gallery.embeddings_per_id)
        if plate and not identity.plate:
            identity.plate = plate  # a plate-less ID takes the confident plate
        identity.touch(camera_id, now)
        identity.tracks.append(track["track_key"])
        return {"global_id": gid, "matched_by": matched_by, "distance": distance,
                "margin": margin,
                "uncertain": matched_by == "appearance" and margin is not None
                and margin < margin_threshold}

    # Step 1: confident plate matches a stored plate.
    if mode in ("plate", "plate_then_appearance") and plate:
        for gid, identity in gallery.identities.items():
            if identity.plate and same_plate(identity.plate, plate):
                return finish(gid, "plate")

    # Step 2: appearance, unless mode is 'plate' or there is no embedding.
    if mode != "plate" and embedding is not None:
        def plate_compatible(identity):
            # Two confidently-different plates mean two different cars.
            return not (plate and identity.plate and not same_plate(plate, identity.plate))

        scored = gallery.candidates(embedding, camera_id, extra_filter=plate_compatible)
        if scored:
            distance, gid, margin = scored[0]
            if distance <= vehicle_threshold:
                return finish(gid, "appearance", distance, margin)

    # Step 3: new identity.
    gid = gallery.new_id()
    gallery.identities[gid] = Identity(gid, "car", now)
    return finish(gid, "new")