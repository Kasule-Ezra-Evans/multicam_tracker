"""Join identities that are the same person, once a run has finished.

During a run every new track must be decided quickly, from a few pictures. A
person that was not recognised with confidence gets a NEW identity, and the
app never joins two identities afterwards: the person stays split for the rest
of the run (in the journey, the video and the scores). At the end of the run
there is far more evidence: every identity has all its tracks. This pass joins
identities that are clearly one person:

  appearance   "mean nearest" distance: for each track of one identity the
               distance to its closest track of the other, averaged both ways,
               must be at most ``threshold`` (chosen on the development minutes:
               0.45 joined 27 split pairs with 2 wrong, validation 5 with 0)
  never        two identities seen at the same moment in the SAME camera
               (certainly two people)
  never        (camera geometry known) seen at the same moment in two cameras
               more than ``elsewhere`` body heights apart (two places at once)

Joining is greedy, closest pair first, and every join is checked again between
the WHOLE groups, so A~B and B~C cannot drag in a C that is unlike A (no
chaining). "Possible" sightings follow their identity; a clicked person
(seeded target) keeps its number. The result files are rewritten with the
final numbers and every join is listed in merges.csv.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .geometry import CameraGeometry, as_array, foot

FILES_WITH_IDS = ("identities.csv", "tracks.csv", "track_embeddings.csv", "embeddings_index.csv")


def _read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _mean_nearest(a, b):
    d = 1.0 - a @ b.T
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def plan_merges(run_dir, threshold=0.45, elsewhere=0.6, slack=0.5, prefilter=0.25, geometry=None):
    """Which identities to join: (mapping old id -> final id, merges list). Reads only."""
    run_dir = Path(run_dir)
    rows = _read(run_dir / "identities.csv")
    confident = defaultdict(list)                    # identity -> its confident tracks
    for r in rows:
        if r.get("class", "person") == "person" and r.get("level") != "possible" and r["global_id"]:
            confident[r["global_id"]].append(r)
    vectors = {}
    for r in _read(run_dir / "track_embeddings.csv"):
        if r.get("class") == "person" and r.get("embedding"):
            v = np.array([float(x) for x in r["embedding"].split(";")], np.float32)
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                vectors[r["track_key"]] = v / n
    ids = sorted((g for g, rs in confident.items() if any(r["track_key"] in vectors for r in rs)), key=int)
    if len(ids) < 2:
        return {}, []
    seeded = set()
    targets = run_dir / "targets" / "targets.json"
    if targets.exists():
        data = json.loads(targets.read_text(encoding="utf-8"))
        for t in (data if isinstance(data, list) else data.get("targets", [])):
            if t.get("global_id") is not None:
                seeded.add(str(t["global_id"]))

    members = {g: [g] for g in ids}                  # group root -> identities in it
    tracks = {g: [r for r in confident[g] if r["track_key"] in vectors] for g in ids}
    emb = {g: np.stack([vectors[r["track_key"]] for r in tracks[g]]) for g in ids}

    # where each identity was (for the "two places at once" rule), only if geometry is known
    paths = {}
    if geometry is not None:
        camera_names = geometry[0]
        owner = {r["track_key"]: g for g in ids for r in tracks[g]}
        raw = defaultdict(lambda: defaultdict(list))
        with open(run_dir / "tracks.csv", encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                g = owner.get(r["track_key"])
                name = camera_names.get(r["camera"])
                if g is None or name is None:
                    continue
                path = raw[g][name]
                t = float(r["timestamp"])
                if not path or t - path[-1][0] >= 0.2:
                    path.append((t, *foot([float(r[k]) for k in ("x1", "y1", "x2", "y2")])))
        paths = {g: {c: as_array(p) for c, p in by_cam.items()} for g, by_cam in raw.items()}
    geo = geometry[2] if geometry is not None else None

    def clash(group_a, group_b):
        for ga in members[group_a]:
            for gb in members[group_b]:
                for ra in tracks[ga]:
                    cam_a = ra["track_key"].split(":")[0]
                    for rb in tracks[gb]:
                        if (cam_a == rb["track_key"].split(":")[0]
                                and float(ra["first_time"]) <= float(rb["last_time"]) + slack
                                and float(rb["first_time"]) <= float(ra["last_time"]) + slack):
                            return "same camera, same moment"
                if geo is not None:
                    for ca, pa in paths.get(ga, {}).items():
                        for cb, pb in paths.get(gb, {}).items():
                            if ca != cb:
                                error = geo.same_moment_error(ca, pa, cb, pb)
                                if error is not None and error > elsewhere:
                                    return "two places at once"
        return None

    # candidate pairs: cheap centroid prefilter, then the real distance
    centroid = np.stack([emb[g].mean(axis=0) / max(np.linalg.norm(emb[g].mean(axis=0)), 1e-9) for g in ids])
    near = (1.0 - centroid @ centroid.T) <= threshold + prefilter
    candidates = []
    for i, j in zip(*np.where(np.triu(near, 1))):
        d = _mean_nearest(emb[ids[i]], emb[ids[j]])
        if d <= threshold:
            candidates.append((d, ids[i], ids[j]))
    candidates.sort()

    root = {g: g for g in ids}

    def find(g):
        while root[g] != g:
            root[g] = root[root[g]]
            g = root[g]
        return g

    merges = []
    for d, a, b in candidates:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        whole = _mean_nearest(np.concatenate([emb[g] for g in members[ra]]),
                              np.concatenate([emb[g] for g in members[rb]]))
        if whole > threshold:
            continue
        if clash(ra, rb):
            continue
        # the kept number: a clicked person's, else the older (smaller) one
        keep, gone = (ra, rb) if (ra in seeded or (rb not in seeded and int(ra) < int(rb))) else (rb, ra)
        root[gone] = keep
        members[keep] += members.pop(gone)
        merges.append({"from": gone, "into": keep, "distance": round(whole, 4)})
    mapping = {g: find(g) for g in ids if find(g) != g}
    return mapping, merges


def apply_merges(run_dir, mapping, merges):
    """Rewrite the result files with the final identity numbers (atomic per file)."""
    run_dir = Path(run_dir)
    if not mapping:
        return
    for name in FILES_WITH_IDS:
        path = run_dir / name
        if not path.exists():
            continue
        with open(path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            temp = path.with_suffix(".tmp")
            with open(temp, "w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=fields)
                writer.writeheader()
                for row in reader:
                    if row.get("global_id") in mapping:
                        row["global_id"] = mapping[row["global_id"]]
                    writer.writerow(row)
        temp.replace(path)
    live = run_dir / "live_boxes.csv"   # no header: global id first
    if live.exists():
        lines = live.read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines:
            first, _, rest = line.partition(",")
            out.append(f"{mapping.get(first, first)},{rest}" if rest else line)
        live.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    with open(run_dir / "merges.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["from", "into", "distance"])
        writer.writeheader()
        writer.writerows(merges)


def keep_last_descriptions(run_dir):
    """One description per track: the LAST one written (crop_refresh writes a whole-life description
    when a track ends, after the early one). Rewrites track_embeddings.csv, embeddings_index.csv and
    embeddings.f32 consistently; returns how many older rows were dropped."""
    run_dir = Path(run_dir)
    path = run_dir / "track_embeddings.csv"
    if not path.exists():
        return 0
    rows = _read(path)
    last = {}
    for i, r in enumerate(rows):
        last[(r["track_key"], r.get("class", ""))] = i
    keep = sorted(last.values())
    dropped = len(rows) - len(keep)
    if not dropped:
        return 0
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows[i] for i in keep)
    index_path, binary_path = run_dir / "embeddings_index.csv", run_dir / "embeddings.f32"
    if index_path.exists() and binary_path.exists():
        index = _read(index_path)
        data = np.fromfile(binary_path, dtype=np.float32)
        offsets, position = [], 0
        for r in index:
            offsets.append(position)
            position += int(r["dim"])
        last_index = {}
        for i, r in enumerate(index):
            last_index[(r["track_key"], r.get("class", ""))] = i
        chosen = sorted(last_index.values())
        with open(binary_path, "wb") as binary:
            for i in chosen:
                binary.write(data[offsets[i]:offsets[i] + int(index[i]["dim"])].tobytes())
        with open(index_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(index[0].keys()))
            writer.writeheader()
            writer.writerows(index[i] for i in chosen)
    return dropped


def consolidate(run_dir, threshold=0.45, use_geometry=True, model=None):
    """Plan and apply the joins for a finished run; returns a small summary."""
    run_dir = Path(run_dir)
    keep_last_descriptions(run_dir)
    geometry = None
    if use_geometry:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        geo, names = CameraGeometry.for_videos(manifest.get("videos", []), model=model)
        if geo is not None:
            geometry = ({camera_id: name for name, camera_id in names.items()}, None, geo)
    mapping, merges = plan_merges(run_dir, threshold=threshold, geometry=geometry)
    apply_merges(run_dir, mapping, merges)
    return {"identities_joined": len(merges), "threshold": threshold, "geometry": geometry is not None}
