"""Per-run investigation index: fast questions about one person, without reloading logs.

Built once when a run finishes (or on first use for older runs):
  index.sqlite          tracks (every box), identities (one row per local track,
                        with box count, colours and link level)
  embeddings.f32 / embeddings_index.csv   appearance vectors for similarity search
Reviews (confirm / not this person) live in reviews.json and override the
automatic identities everywhere: lists, timelines, playlists, exports, reports.

Link levels (see matching.py): "strong" and "new" sightings are CONFIDENT and
make up a person's journey, player and exports. "possible" sightings are kept
apart as "check these" until a reviewer confirms them.

All queries read only what they need (one person's tracks, one time window),
so a 4-hour, 7-camera run with ~400k boxes stays responsive on a laptop.
"""

import csv
import json
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .appearance import clothing_colors

INDEX_NAME = "index.sqlite"
INDEX_VERSION = "4"
_CACHE = {}
_CACHE_LOCK = threading.Lock()


def _read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ------------------------------------------------------------------ build
def _ensure_embeddings(run_dir):
    """Binary embeddings for older runs that only have the CSV text version."""
    if (run_dir / "embeddings.f32").exists() or not (run_dir / "track_embeddings.csv").exists():
        return
    with open(run_dir / "track_embeddings.csv", newline="", encoding="utf-8") as source, \
            open(run_dir / "embeddings.f32", "wb") as binary, \
            open(run_dir / "embeddings_index.csv", "w", newline="", encoding="utf-8") as index:
        index.write("track_key,class,global_id,dim\n")
        for row in csv.DictReader(source):
            if not row.get("embedding"):
                continue
            vector = np.array(row["embedding"].split(";"), dtype=np.float32)
            binary.write(vector.tobytes())
            index.write(f"{row['track_key']},{row['class']},{row['global_id']},{vector.size}\n")


def build_index(run_dir):
    """(Re)build index.sqlite for a finished run; returns its path."""
    run_dir = Path(run_dir)
    target = run_dir / INDEX_NAME
    temp = run_dir / (INDEX_NAME + ".tmp")
    temp.unlink(missing_ok=True)
    started = time.perf_counter()
    db = sqlite3.connect(str(temp))
    db.executescript("""
        PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE tracks(camera TEXT, frame_index INTEGER, t REAL, cls TEXT, track_key TEXT,
                            x1 REAL, y1 REAL, x2 REAL, y2 REAL);
        CREATE TABLE identities(track_key TEXT PRIMARY KEY, global_id INTEGER, cls TEXT, camera TEXT,
                                first_time REAL, last_time REAL, matched_by TEXT, distance REAL, margin REAL,
                                uncertain INTEGER, low_evidence INTEGER, plate_text TEXT, seeded INTEGER,
                                n_boxes INTEGER, upper_color TEXT, lower_color TEXT, level TEXT,
                                reason TEXT);
        CREATE TABLE plates(track_key TEXT, camera TEXT, raw_text TEXT, corrected_text TEXT, confidence REAL);
    """)
    with open(run_dir / "tracks.csv", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header:
            col = {name: i for i, name in enumerate(header)}
            order = [col[k] for k in ("camera", "frame_index", "timestamp", "class", "track_key",
                                      "x1", "y1", "x2", "y2")]
            batch = []
            for row in reader:
                batch.append([row[i] for i in order])
                if len(batch) >= 20000:
                    db.executemany("INSERT INTO tracks VALUES (?,?,?,?,?,?,?,?,?)", batch)
                    batch = []
            if batch:
                db.executemany("INSERT INTO tracks VALUES (?,?,?,?,?,?,?,?,?)", batch)
    db.execute("CREATE INDEX tracks_key ON tracks(track_key, t)")
    db.execute("CREATE INDEX tracks_cam_t ON tracks(camera, t)")
    counts = dict(db.execute("SELECT track_key, COUNT(*) FROM tracks GROUP BY track_key"))

    def number(value, cast=float):
        try:
            return cast(value)
        except (TypeError, ValueError):
            return None

    thumbs = run_dir / "thumbs"
    rows = []
    for row in _read_csv(run_dir / "identities.csv"):
        key = row["track_key"]
        upper, lower = row.get("upper_color", ""), row.get("lower_color", "")
        if "upper_color" not in row:  # older runs: colours from the saved thumbnail
            image = cv2.imread(str(thumbs / f"{key.replace(':', '_')}.jpg"))
            upper, lower = clothing_colors(image, row["class"] != "person")
        uncertain = row.get("uncertain") == "True"
        level = row.get("level") or ("possible" if uncertain else
                                     "new" if row.get("matched_by") == "new" else "strong")
        rows.append((key, number(row["global_id"], int), row["class"], key.split(":")[0],
                     number(row["first_time"]), number(row["last_time"]), row["matched_by"],
                     number(row.get("match_distance")), number(row.get("margin")),
                     int(uncertain), int(row.get("low_evidence") == "True"),
                     row.get("plate_text", ""), int(row.get("seeded_target") == "True"),
                     counts.get(key, 0), upper, lower, level, row.get("reason", "")))
    db.executemany("INSERT OR REPLACE INTO identities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.execute("CREATE INDEX identities_gid ON identities(global_id)")
    db.executemany("INSERT INTO plates VALUES (?,?,?,?,?)",
                   [(p["track_key"], p["camera"], p["raw_text"], p["corrected_text"],
                     number(p.get("confidence")) or 0.0) for p in _read_csv(run_dir / "plates.csv")])
    db.executemany("INSERT INTO meta VALUES (?,?)", [("version", INDEX_VERSION),
                                                    ("built", time.strftime("%Y-%m-%d %H:%M:%S")),
                                                    ("seconds", f"{time.perf_counter() - started:.1f}")])
    db.commit()
    db.close()
    temp.replace(target)
    _ensure_embeddings(run_dir)
    return target


# ------------------------------------------------------------------ access
def get_index(run_dir):
    """Cached RunIndex for a finished run (built on first use)."""
    run_dir = Path(run_dir)
    with _CACHE_LOCK:
        path = run_dir / INDEX_NAME
        stale = not path.exists() or (run_dir / "tracks.csv").exists() and \
            path.stat().st_mtime < (run_dir / "tracks.csv").stat().st_mtime
        if not stale:
            try:
                with sqlite3.connect(str(path)) as check:
                    version = check.execute("SELECT value FROM meta WHERE key='version'").fetchone()
                stale = not version or version[0] != INDEX_VERSION
            except sqlite3.Error:
                stale = True
        if stale:
            if not (run_dir / "summary.json").exists():
                raise FileNotFoundError("The analysis has not finished yet.")
            build_index(run_dir)
            _CACHE.pop(str(run_dir), None)
        index = _CACHE.get(str(run_dir))
        if index is None:
            index = _CACHE[str(run_dir)] = RunIndex(run_dir)
            if len(_CACHE) > 4:
                _CACHE.pop(next(iter(_CACHE)))
        return index


class RunIndex:
    """Queries for the investigation views of one finished run."""

    GAP_SECONDS = 2.0  # sightings closer than this in one camera form one segment

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.db = sqlite3.connect(str(self.run_dir / INDEX_NAME), check_same_thread=False)
        self.lock = threading.Lock()
        manifest_path = self.run_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        self.cameras = {v["camera_id"]: {"id": v["camera_id"], "name": v.get("name", v["camera_id"]),
                                         "offset": float(v.get("start_offset_seconds") or 0.0),
                                         "recording_start": v.get("recording_start"),
                                         "fps": v.get("fps"), "duration": v.get("duration_seconds"),
                                         "width": v.get("width"), "height": v.get("height"),
                                         "path": v.get("path")}
                        for v in self.manifest.get("videos", [])}
        self.review_mode = bool((self.manifest.get("config") or {}).get("review_matches", True))
        self._identities = None
        self._membership = None
        self._embeddings = None

    # --------------------------------------------------------------- basics
    def query(self, sql, params=()):
        with self.lock:
            return self.db.execute(sql, params).fetchall()

    def identities(self):
        if self._identities is None:
            keys = ["track_key", "global_id", "cls", "camera", "first_time", "last_time", "matched_by",
                    "distance", "margin", "uncertain", "low_evidence", "plate_text", "seeded", "n_boxes",
                    "upper_color", "lower_color", "level", "reason"]
            self._identities = {r[0]: dict(zip(keys, r)) for r in self.query("SELECT * FROM identities")}
        return self._identities

    def thumb_url(self, track_key):
        return f"/api/runs/{self.run_dir.name}/thumb/{track_key}"

    # --------------------------------------------------------------- reviews
    def reviews(self):
        path = self.run_dir / "reviews.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def set_review(self, track_key, verdict, global_id):
        """verdict: confirmed | rejected | clear. global_id: the case it applies to."""
        if track_key not in self.identities():
            raise ValueError("Unknown track")
        reviews = self.reviews()
        if verdict == "clear":
            reviews.pop(track_key, None)
        elif verdict in ("confirmed", "rejected"):
            reviews[track_key] = {"verdict": verdict, "global_id": int(global_id),
                                  "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        else:
            raise ValueError("verdict must be confirmed, rejected or clear")
        path = self.run_dir / "reviews.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(reviews, indent=1), encoding="utf-8")
        temp.replace(path)
        self._membership = None
        return reviews.get(track_key)

    def membership(self):
        """(gid -> [track_keys], track_key -> gid) after applying reviews."""
        if self._membership is None:
            reviews = self.reviews()
            groups, owner = defaultdict(list), {}
            for key, row in self.identities().items():
                gid = row["global_id"]
                review = reviews.get(key)
                if review:
                    if review["verdict"] == "confirmed":
                        gid = review["global_id"]
                    elif review["verdict"] == "rejected" and review["global_id"] == gid:
                        gid = None
                if gid is not None:
                    groups[gid].append(key)
                    owner[key] = gid
            self._membership = (dict(groups), owner)
        return self._membership

    # --------------------------------------------------------------- people list
    def people(self, cls=None, camera=None, start=None, end=None, min_cameras=1, uncertain=False,
               upper=None, lower=None, plate=None, seeded=False, sort="first", limit=60, offset=0,
               look_alikes=None):
        """People matching the filters (``plate`` / ``look_alikes`` are ignored: people only)."""
        groups, _ = self.membership()
        identities = self.identities()
        reviews = self.reviews()
        out = []
        for gid, keys in groups.items():
            rows = [identities[k] for k in keys]
            kind = "person"
            if rows[0]["cls"] != "person" or (cls and cls != "person"):
                continue  # older runs may contain cars
            cams = sorted({r["camera"] for r in rows})
            first = min(r["first_time"] or 0 for r in rows)
            last = max(r["last_time"] or 0 for r in rows)
            if camera and camera not in cams:
                continue
            if start is not None and last < start or end is not None and first > end:
                continue
            if len(cams) < min_cameras:
                continue
            is_uncertain = any(r["uncertain"] for r in rows)
            if uncertain and not is_uncertain:
                continue
            weights = Counter()
            lowers = Counter()
            for r in rows:
                if r["upper_color"]:
                    weights[r["upper_color"]] += r["n_boxes"] or 1
                if r["lower_color"]:
                    lowers[r["lower_color"]] += r["n_boxes"] or 1
            top = weights.most_common(1)[0][0] if weights else ""
            bottom = lowers.most_common(1)[0][0] if lowers else ""
            if upper and top != upper or lower and bottom != lower:
                continue
            is_seeded = any(r["seeded"] for r in rows)
            if seeded and not is_seeded:
                continue
            best = max(rows, key=lambda r: r["n_boxes"] or 0)
            out.append({"global_id": gid, "class": kind, "cameras": cams, "first": first, "last": last,
                        "tracks": len(rows), "boxes": sum(r["n_boxes"] or 0 for r in rows),
                        "upper_color": top, "lower_color": bottom,
                        "uncertain": is_uncertain, "seeded": is_seeded,
                        "reviewed": sum(1 for k in keys if k in reviews),
                        "thumb": self.thumb_url(best["track_key"])})
        order = {"first": lambda p: (p["first"], p["global_id"]),
                 "cameras": lambda p: (-len(p["cameras"]), p["first"]),
                 "duration": lambda p: (-(p["last"] - p["first"]), p["first"]),
                 "id": lambda p: p["global_id"]}.get(sort, lambda p: p["first"])
        out.sort(key=order)
        return {"total": len(out), "people": out[offset:offset + limit]}

    # --------------------------------------------------------------- one case
    def _segments(self, keys):
        if not keys:
            return []
        rows = []
        for chunk in range(0, len(keys), 500):
            part = keys[chunk:chunk + 500]
            rows += self.query(f"SELECT camera, t, track_key FROM tracks WHERE track_key IN "
                               f"({','.join('?' * len(part))}) ORDER BY camera, t", part)
        segments = []
        for camera, t, key in sorted(rows):
            last = segments[-1] if segments else None
            if last and last["camera"] == camera and t - last["end"] <= self.GAP_SECONDS:
                last["end"] = t
                last["boxes"] += 1
                last["tracks"].add(key)
            else:
                segments.append({"camera": camera, "start": t, "end": t, "boxes": 1, "tracks": {key}})
        for segment in segments:
            segment["tracks"] = sorted(segment["tracks"])
        segments.sort(key=lambda s: (s["start"], s["camera"]))
        return segments

    def confident_keys(self, gid):
        """Tracks of a person that count as SEEN: confident links or reviewer-confirmed."""
        groups, _ = self.membership()
        identities = self.identities()
        reviews = self.reviews()
        out = []
        for key in groups.get(int(gid), []):
            review = reviews.get(key)
            if review and review["verdict"] == "confirmed":
                out.append(key)
            elif identities[key].get("level") != "possible":
                out.append(key)
        return out

    def case(self, gid):
        groups, _ = self.membership()
        keys = groups.get(int(gid), [])
        confident = set(self.confident_keys(gid))
        identities = self.identities()
        reviews = self.reviews()
        # Tracks rejected from this case stay visible (struck through) so the
        # decision can be undone.
        rejected = [k for k, r in reviews.items() if r["verdict"] == "rejected" and r["global_id"] == int(gid)]
        if not keys and not rejected:
            return None
        segments = self._segments([k for k in keys if k in confident])
        route = []
        for segment in segments:
            if not route or route[-1]["camera"] != segment["camera"]:
                route.append({"camera": segment["camera"], "start": segment["start"], "end": segment["end"]})
            else:
                route[-1]["end"] = segment["end"]
        dwell = defaultdict(float)
        for segment in segments:
            dwell[segment["camera"]] += max(0.0, segment["end"] - segment["start"])
        tracks = []
        for key in keys + rejected:
            row = identities[key]
            review = reviews.get(key)
            confidence = None
            if row["distance"] is not None:
                confidence = max(0.0, min(1.0, 1.0 - float(row["distance"])))
            tracks.append({"track_key": key, "camera": row["camera"], "first": row["first_time"],
                           "last": row["last_time"], "matched_by": row["matched_by"],
                           "confidence": confidence, "uncertain": bool(row["uncertain"]),
                           "boxes": row["n_boxes"], "upper_color": row["upper_color"],
                           "lower_color": row["lower_color"], "level": row.get("level") or "",
                           "reason": row.get("reason") or "", "confident": key in confident,
                           "seeded": bool(row["seeded"]), "original_global_id": row["global_id"],
                           "review": review["verdict"] if review else None, "thumb": self.thumb_url(key)})
        tracks.sort(key=lambda t: (t["first"] or 0))
        best_per_camera = {}
        for track in tracks:
            if track["review"] == "rejected" or not track["confident"]:
                continue
            current = best_per_camera.get(track["camera"])
            score = (track["review"] == "confirmed", track["boxes"] or 0)
            if current is None or score > current[0]:
                best_per_camera[track["camera"]] = (score, track)
        to_check = [t for t in tracks if not t["confident"] and t["review"] is None]
        return {"global_id": int(gid), "class": "person",
                "to_check": len(to_check),
                "cameras": self.cameras, "segments": segments, "route": route,
                "dwell_seconds": {k: round(v, 1) for k, v in dwell.items()},
                "first": min((s["start"] for s in segments), default=None),
                "last": max((s["end"] for s in segments), default=None),
                "tracks": tracks, "best_per_camera": {k: v[1] for k, v in best_per_camera.items()},
                "review_mode": self.review_mode}

    def boxes(self, gid):
        """Every CONFIDENT box of one person (for the player and clip export)."""
        keys = self.confident_keys(gid)
        rows = []
        for chunk in range(0, len(keys), 500):
            part = keys[chunk:chunk + 500]
            rows += self.query(f"SELECT camera, t, x1, y1, x2, y2, track_key FROM tracks WHERE track_key IN "
                               f"({','.join('?' * len(part))}) ORDER BY t", part)
        return rows

    def companions(self, gid, min_overlap=2.0, limit=12):
        """People seen in the same camera at the same time as this person."""
        groups, owner = self.membership()
        mine = set(groups.get(int(gid), []))
        together = defaultdict(float)
        for segment in self._segments(list(mine)):
            rows = self.query("SELECT track_key, MIN(t), MAX(t) FROM tracks WHERE camera=? AND t BETWEEN ? AND ? "
                              "GROUP BY track_key", (segment["camera"], segment["start"], segment["end"]))
            for key, first, last in rows:
                other = owner.get(key)
                if key in mine or other is None or other == int(gid):
                    continue
                together[other] += max(0.0, min(last, segment["end"]) - max(first, segment["start"]))
        ranked = sorted(((g, s) for g, s in together.items() if s >= min_overlap), key=lambda x: -x[1])[:limit]
        identities = self.identities()
        out = []
        for other, seconds in ranked:
            keys = groups[other]
            best = max(keys, key=lambda k: identities[k]["n_boxes"] or 0)
            out.append({"global_id": other, "seconds_together": round(seconds, 1),
                        "class": identities[best]["cls"], "thumb": self.thumb_url(best)})
        return out

    # --------------------------------------------------------------- similarity
    def _load_embeddings(self):
        if self._embeddings is None:
            index_rows = _read_csv(self.run_dir / "embeddings_index.csv")
            data = np.fromfile(self.run_dir / "embeddings.f32", dtype=np.float32) \
                if (self.run_dir / "embeddings.f32").exists() else np.zeros(0, np.float32)
            by_dim = defaultdict(lambda: ([], []))
            position = 0
            for row in index_rows:
                dim = int(row["dim"])
                vector = data[position:position + dim]
                position += dim
                if vector.size == dim:
                    keys, vectors = by_dim[(row["class"] == "person", dim)]
                    keys.append(row["track_key"])
                    vectors.append(vector)
            self._embeddings = {k: (keys, np.stack(vectors)) for k, (keys, vectors) in by_dim.items() if vectors}
        return self._embeddings

    def vector_for(self, track_key):
        for (is_person, dim), (keys, matrix) in self._load_embeddings().items():
            if track_key in keys:
                return is_person, matrix[keys.index(track_key)]
        return None, None

    def similar(self, vector, is_person=True, limit=40, exclude_gid=None):
        """Tracks ranked by appearance similarity to a vector (cosine)."""
        if vector is None:
            return []
        vector = np.asarray(vector, dtype=np.float32)
        vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        entry = self._load_embeddings().get((bool(is_person), vector.size))
        if entry is None:
            return []
        keys, matrix = entry
        scores = matrix @ vector
        _, owner = self.membership()
        identities = self.identities()
        out = []
        for index in np.argsort(-scores):
            key = keys[index]
            gid = owner.get(key)
            if exclude_gid is not None and gid == int(exclude_gid):
                continue
            row = identities.get(key)
            if row is None:
                continue
            out.append({"track_key": key, "similarity": round(float(scores[index]), 4), "global_id": gid,
                        "camera": row["camera"], "first": row["first_time"], "last": row["last_time"],
                        "thumb": self.thumb_url(key)})
            if len(out) >= limit:
                break
        return out

    # --------------------------------------------------------------- targets
    def targets(self):
        path = self.run_dir / "targets" / "targets.json"
        if not path.exists():
            return []
        records = json.loads(path.read_text(encoding="utf-8"))
        groups, _ = self.membership()
        out = []
        for record in records:
            gid = record.get("global_id")
            out.append({**{k: v for k, v in record.items() if k != "embedding"},
                        "found": bool(groups.get(gid)), "tracks": len(groups.get(gid, [])),
                        "frame_url": f"/api/runs/{self.run_dir.name}/target-image/{record['id']}/frame",
                        "crop_url": f"/api/runs/{self.run_dir.name}/target-image/{record['id']}/crop",
                        "has_embedding": bool(record.get("embedding"))})
        return out

    def target_vector(self, target_id):
        path = self.run_dir / "targets" / "targets.json"
        if not path.exists():
            return None, None
        for record in json.loads(path.read_text(encoding="utf-8")):
            if record["id"] == target_id and record.get("embedding"):
                return record.get("kind") == "person", np.asarray(record["embedding"], np.float32)
        return None, None
