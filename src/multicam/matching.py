"""Cross-camera identity matching for people (whole-body Re-ID, no faces).

Why it is built this way (the problems it fixes):

* Reference pictures never drift. Each identity keeps ANCHORS (the clicked
  picture of a selected person, pictures the reviewer confirmed, and a few
  confidently matched new views) that are never thrown away, plus a short list
  of RECENT views. Previously only the 5 most recent views were kept, so after
  five matches the clicked picture was gone, and one wrong merge put a
  stranger's look into the identity, which then attracted more strangers.

* Three confidence levels instead of one yes/no:
    strong    distance <= strict threshold, clearly better than the
              runner-up (margin), good-quality evidence, no clothing clash.
              Only strong links teach the identity new views.
    possible  distance <= possible threshold but not strong. The track gets
              the ID marked "uncertain": results show it separately for a
              human to Confirm / Reject, and the identity does NOT learn from it.
    new       otherwise: a new identity.
  Thresholds are calibrated per Re-ID model on real footage
  (tools/reid_benchmark.py); one fixed number for every model meant nothing.

* Common-sense rules:
    - an identity with a live track in a camera cannot take a second track
      there (one person is in one place);
    - an identity being seen RIGHT NOW in another camera only takes strong
      links (two people at once is the classic wrong merge);
    - clearly clashing upper-body colours (warm vs cool) never give a strong
      link, only a "possible" for review;
    - pictures the reviewer rejected for an identity act as "not this
      person" examples.

* Where and when (optional, src/multicam/geometry.py): when the camera
  geometry of the site is known, standing on the same spot as the identity in
  another camera at the same moment, or a believable walk from where it was
  last seen, lowers the distance; standing somewhere else at the same moment
  or an impossible speed raises it. All rules then use this effective
  distance. Being visible in another camera right now is no objection when
  the geometry shows the SAME spot (that is the same person seen twice).

Tracks that become ready in the same step are assigned together with the
Hungarian method, so two tracks never take the same identity.
"""

import time
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

WARM = {"red", "orange", "yellow", "pink", "brown"}
COOL = {"green", "blue", "purple"}


def l2_normalize(vector):
    """Return a unit-length copy of a vector (zero vectors stay zero)."""
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else vector


def cosine_distance(a, b):
    """Cosine distance between two L2-normalised embeddings, in [0, 2]."""
    return float(1.0 - np.dot(a, b))


def colors_clash(a, b):
    """True when two colour names are clearly different (warm vs cool).

    Black / white / grey are never called a clash: lighting and camera white
    balance move them around too much.
    """
    return (a in WARM and b in COOL) or (a in COOL and b in WARM)


class Identity:
    """One global identity: anchors, recent views, cameras seen, activity."""

    def __init__(self, global_id, object_class, now, seeded=False):
        self.global_id = global_id
        self.object_class = object_class
        self.anchors = []             # never evicted (clicked, confirmed, strong new views)
        self.recent = []              # last few strong views (most recent last)
        self.negatives = []           # "not this person" examples (rejected by a reviewer)
        self.first_seen = now
        self.last_seen = now
        self.cameras = {}             # camera_id -> {"first": t, "last": t}
        self.active_cameras = set()   # cameras with a live track right now
        self.seeded = seeded          # created from a user click
        self.tracks = []              # track keys linked to this ID
        self.colors = Counter()       # upper-body colour votes from strong views
        self._matrix = None

    @property
    def embeddings(self):
        """All reference views (anchors first)."""
        return self.anchors + self.recent

    def add_anchor(self, embedding):
        self.anchors.append(np.asarray(embedding, dtype=np.float32))
        self._matrix = None

    def add_recent(self, embedding, limit):
        self.recent.append(np.asarray(embedding, dtype=np.float32))
        if len(self.recent) > limit:
            self.recent = self.recent[-limit:]
        self._matrix = None

    def matrix(self):
        """Reference views as one [K, dim] array (cached until changed)."""
        if self._matrix is None and (self.anchors or self.recent):
            self._matrix = np.stack(self.embeddings).astype(np.float32)
        return self._matrix

    def main_color(self):
        if not self.colors:
            return ""
        color, votes = self.colors.most_common(1)[0]
        return color if votes >= 1 else ""

    def touch(self, camera_id, now):
        """Record that this identity was seen in a camera at a time."""
        self.last_seen = now
        if camera_id not in self.cameras:
            self.cameras[camera_id] = {"first": now, "last": now}
        else:
            self.cameras[camera_id]["last"] = now

    def distance_to(self, embedding):
        """Minimum cosine distance over reference views (inf when empty)."""
        matrix = self.matrix()
        if matrix is None:
            return float("inf")
        return float(np.min(1.0 - matrix @ np.asarray(embedding, dtype=np.float32)))

    def negative_distance(self, embedding):
        if not self.negatives:
            return float("inf")
        return float(np.min(1.0 - np.stack(self.negatives) @ np.asarray(embedding, dtype=np.float32)))


class Gallery:
    """The set of person identities, with matching and expiry rules.

    strict_threshold    strong links (calibrated: ~1% false-match rate)
    possible_threshold  "possible" links shown for review (calibrated)
    margin_threshold    a strong link must beat the runner-up identity by this
    """

    def __init__(self, strict_threshold, possible_threshold=None, margin_threshold=0.05,
                 recent_per_id=5, ttl_seconds=1800, object_class="person", id_start=1,
                 max_anchors=8, anchor_diversity=None):
        self.strict = float(strict_threshold)
        self.possible = float(possible_threshold if possible_threshold is not None else strict_threshold)
        self.possible = max(self.possible, self.strict)
        self.margin_threshold = float(margin_threshold)
        self.recent_per_id = int(recent_per_id)
        self.ttl_seconds = float(ttl_seconds)
        self.object_class = object_class
        self.max_anchors = int(max_anchors)
        # A strong view becomes an extra anchor only if it adds a NEW angle.
        self.anchor_diversity = float(anchor_diversity if anchor_diversity is not None else self.strict * 0.5)
        self.identities = {}
        self._next_id = int(id_start)

    # kept for older callers / tests
    @property
    def match_threshold(self):
        return self.strict

    def new_id(self):
        """Allocate the next free integer global ID."""
        while self._next_id in self.identities:
            self._next_id += 1
        value = self._next_id
        self._next_id += 1
        return value

    def seed(self, embedding, now, global_id=None, camera_id=None, extra=None, negatives=None,
             color=""):
        """Create an identity from a user click (plus confirmed / rejected examples)."""
        if global_id is None:
            global_id = self.new_id()
        identity = Identity(global_id, self.object_class, now, seeded=True)
        for vector in ([embedding] if embedding is not None else []) + list(extra or []):
            identity.add_anchor(l2_normalize(vector))
        for vector in negatives or []:
            identity.negatives.append(l2_normalize(vector))
        if color:
            identity.colors[color] += 3  # the clicked picture counts more than one sighting
        if camera_id:
            identity.touch(camera_id, now)
        self.identities[global_id] = identity
        if global_id >= self._next_id:
            self._next_id = global_id + 1
        return identity

    def expire(self, now):
        """Remove identities not seen for ttl_seconds (seeded ones stay)."""
        expired = [gid for gid, ident in self.identities.items()
                   if not ident.seeded and not ident.active_cameras and now - ident.last_seen > self.ttl_seconds]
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

    def _eligible(self, camera_id):
        """IDs that may take a track from this camera and have reference views."""
        return [gid for gid, ident in self.identities.items()
                if camera_id not in ident.active_cameras and (ident.anchors or ident.recent)]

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

    def identity_distance(self, gid_a, gid_b):
        """How alike two identities' reference pictures are (min cosine distance)."""
        a, b = self.identities[gid_a].matrix(), self.identities[gid_b].matrix()
        if a is None or b is None:
            return float("inf")
        return float(np.min(1.0 - a @ b.T))

    def _rival_margin(self, row, col, gids):
        """Gap to the closest RIVAL: another identity that is clearly someone else.

        Two identities that look alike (the same person split in two, e.g.
        after a long occlusion) are not competing evidence; only a runner-up
        that is itself a different-looking person makes a link ambiguous.
        """
        best = row[col]
        for j in np.argsort(row, kind="stable"):
            if j == col:
                continue
            if row[j] - best >= self.margin_threshold:
                return float(row[j] - best)        # every later rival is further away
            if self.identity_distance(gids[col], gids[j]) > self.strict:
                return float(row[j] - best)
        return float("inf")

    def candidates(self, embedding, camera_id):
        """(distance, global_id, margin) for every eligible identity, closest first."""
        gids = self._eligible(camera_id)
        if not gids:
            return []
        row = self.distance_matrix([embedding], gids)[0]
        margins = self._margins(row)
        order = np.argsort(row, kind="stable")
        return [(float(row[i]), gids[i], float(margins[i])) for i in order]

    SAME_SPOT_SHIFT = 0.1  # geometry evidence this strong = the same spot of ground at the same moment

    def _level(self, track, identity, distance, margin, camera_id, geometry=None):
        """strong / possible / None for one proposed link, with the reason."""
        if distance > self.possible:
            return None, "too different"
        if identity.negative_distance(track["embedding"]) < distance:
            return None, "closer to a rejected picture"
        same_spot = bool(geometry and geometry["kind"] == "same moment" and geometry["shift"] >= self.SAME_SPOT_SHIFT)
        busy_elsewhere = bool(identity.active_cameras - {camera_id}) and not same_spot
        reasons = []
        if distance > self.strict:
            reasons.append("similar, not certain")
        if margin < self.margin_threshold:
            reasons.append("another person looks almost as close")
        if not track.get("quality_ok", True):
            reasons.append("few clear pictures" if not track.get("appearance_missing") else "no clear picture")
        color = track.get("color", "")
        if color and colors_clash(color, identity.main_color()):
            reasons.append(f"clothes {color} vs {identity.main_color()}")
        if not reasons:
            return "strong", ""
        if busy_elsewhere:
            return None, "already seen in another camera now"
        return "possible", "; ".join(reasons)

    def _learn(self, identity, embedding, color):
        """A strong link teaches the identity: recent view, maybe a new anchor."""
        embedding = np.asarray(embedding, dtype=np.float32)
        if len(identity.anchors) < self.max_anchors:
            nearest = identity.distance_to(embedding) if identity.anchors else float("inf")
            if nearest > self.anchor_diversity:
                identity.add_anchor(embedding)
                if color:
                    identity.colors[color] += 1
                return
        identity.add_recent(embedding, self.recent_per_id)
        if color:
            identity.colors[color] += 1

    def match_tracks(self, tracks, camera_id, now, evidence=None, neutral_distance=None):
        """Match a batch of ready tracks to the gallery (Hungarian method).

        tracks: dicts with "track_key", "embedding" and optionally "quality_ok",
        "appearance_missing" and "color" (upper-body colour name).
        evidence: optional {(row, global id): (shift, details)} from the camera
        geometry; the distance used for every decision is appearance distance
        minus shift. A track with no usable picture then starts from
        ``neutral_distance`` (appearance says nothing) instead of "unlike anyone".
        Returns one result per track: global_id, matched_by ('appearance' |
        'new'), level ('strong' | 'possible' | 'new'), distance, margin,
        uncertain (= possible), reason.
        """
        self.expire(now)
        results = [None] * len(tracks)
        if not tracks:
            return results
        eligible = self._eligible(camera_id)
        big = 1e6
        cost = np.full((len(tracks), max(len(eligible), 1)), big, dtype=np.float64)
        if eligible:
            cost[:, :len(eligible)] = self.distance_matrix([t["embedding"] for t in tracks], eligible)
            if evidence is not None:
                column = {gid: i for i, gid in enumerate(eligible)}
                for row, track in enumerate(tracks):
                    if track.get("appearance_missing") and neutral_distance is not None:
                        cost[row, :len(eligible)] = neutral_distance
                for (row, gid), (shift, _) in evidence.items():
                    if gid in column:
                        cost[row, column[gid]] -= shift
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows, cols):
            if col >= len(eligible) or cost[row, col] > self.possible:
                continue
            gid = eligible[col]
            identity = self.identities[gid]
            distance = float(cost[row, col])
            margin = self._rival_margin(cost[row, :len(eligible)], col, eligible)
            geometry = (evidence or {}).get((row, gid), (0.0, None))[1]
            level, reason = self._level(tracks[row], identity, distance, margin, camera_id, geometry)
            if level is None:
                continue
            if geometry:
                note = f"where/when: {geometry['kind']} {geometry['value']} ({geometry['shift']:+.2f})"
                reason = f"{reason}; {note}" if reason else note
            results[row] = {"global_id": gid, "matched_by": "appearance+geometry" if geometry else "appearance",
                            "level": level, "distance": distance, "margin": margin,
                            "uncertain": level == "possible", "reason": reason, "geometry": geometry}

        for row, track in enumerate(tracks):
            if results[row] is None:
                gid = self.new_id()
                self.identities[gid] = Identity(gid, self.object_class, now)
                results[row] = {"global_id": gid, "matched_by": "new", "level": "new",
                                "distance": None, "margin": None, "uncertain": False, "reason": ""}
            result = results[row]
            identity = self.identities[result["global_id"]]
            if result["level"] in ("strong", "new"):
                self._learn(identity, track["embedding"], track.get("color", ""))
            identity.touch(camera_id, now)
            identity.tracks.append(track["track_key"])
        return results
