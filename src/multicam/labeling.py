"""Labelling our own Re-ID dataset: who is who across cameras.

Input: tracklets cut by tools/make_tracklets.py (clean single-person pieces
inside one camera, grouped in one-minute windows of the train / val / test
time blocks).

How labelling works (the human is the source of truth, the model only helps):

1. For each window the app PROPOSES groups: tracklets that look alike (Re-ID
   distance below the model's strict threshold) are put together, never
   joining two tracklets seen at the same time in the same camera (that is
   certainly two people).
2. The person labelling CORRECTS the proposal: merge groups that are the same
   person, split out pictures that are someone else, mark junk (half a person,
   two people, not a person). A window is marked "done" when every group is
   right. Only done windows are exported.
3. LOOKALIKE CHECK between windows: the closest pairs of people from different
   windows are shown ("same person or not?").
     - same block (e.g. two train windows): "same" merges them into one
       identity, so the model is never told one person is two people;
     - different blocks (e.g. train vs test): "same" is a LEAK; the person is
       dropped from the validation / test set so the test only contains
       people the model never trained on.
   All answers together decide who is who by CORRELATION CLUSTERING: the
   grouping of people that disagrees with the fewest answers ("same" = keep
   together, "different" = keep apart). Answers that still disagree with it
   (e.g. A=B, B=C but A≠C) are asked again first ("re-check"); a re-checked
   answer counts five times. Pairs the grouping already settles (same group,
   or groups an answer keeps apart) are not asked; neither are training /
   training pairs the model rates very unlikely (distance >= 0.60: people
   said "same" there 4 times in 657). Every leak check is still asked.
4. EXPORT writes the standard Re-ID layout (Market-1501 style):
     train/                       all done train people
     val/query, val/gallery       validation people (choose epoch, thresholds)
     test/query, test/gallery     test people (score once, at the end)
   File names: <person>_c<camera>s1_<frame>_<k>.jpg, person numbers per split.
   One query picture per person per camera; persons seen in one camera only
   stay in the gallery as distractors.

Files (git-ignored dataset folder): labels.json (the labels and decisions),
embeddings_<model>.npz (cached appearance vectors).
"""

import csv
import json
import random
import shutil
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT

DATASETS = PROJECT_ROOT / "datasets" / "tracklets"
EXPORTS = PROJECT_ROOT / "datasets" / "reid"
JUNK = "junk"
_LOCK = threading.Lock()
_CACHE = {}


def _automatic(folder):
    """True for a dataset made only for automatic labels (never the page's default)."""
    try:
        return json.loads((folder / "plan.json").read_text(encoding="utf-8")).get("purpose") == "automatic labels"
    except (OSError, ValueError):
        return False


def list_datasets():
    """Labelling datasets, the newest train/val/test-planned one first; automatic-label sets last."""
    folders = [f for f in DATASETS.glob("*") if (f / "tracklets.csv").exists()]
    folders.sort(key=lambda f: (not (f / "plan.json").exists(), _automatic(f), -f.stat().st_mtime))
    return [f.name for f in folders]


def get_dataset(name, embedder=None, model_name="model", thresholds=None):
    """Cached Dataset (re-read when the tracklet files grew)."""
    folder = DATASETS / name
    if not (folder / "tracklets.csv").exists():
        raise FileNotFoundError(f"No dataset '{name}'")
    stamp = (folder / "tracklets.csv").stat().st_mtime
    with _LOCK:
        cached = _CACHE.get(name)
        if cached is None or cached.stamp != stamp:
            cached = _CACHE[name] = Dataset(folder, embedder, model_name, thresholds)
            cached.stamp = stamp
        return cached


def cached_dataset(name):
    """The already-loaded Dataset if its files have not changed, else None (cheap: one stat call)."""
    folder = DATASETS / name
    try:
        stamp = (folder / "tracklets.csv").stat().st_mtime
    except OSError:
        return None
    with _LOCK:
        cached = _CACHE.get(name)
        return cached if cached is not None and cached.stamp == stamp else None


def _overlap(a, b):
    return a["start"] <= b["end"] and b["start"] <= a["end"]


class Dataset:
    def __init__(self, folder, embedder=None, model_name="model", thresholds=None):
        self.folder = Path(folder)
        self.embedder = embedder
        self.model_name = model_name
        thresholds = thresholds or {}
        self.strict = float(thresholds.get("strict", 0.46))
        self.possible = float(thresholds.get("possible", 0.64))
        self.lock = threading.RLock()
        self.tracklets = {}
        for row in csv.DictReader(open(self.folder / "tracklets.csv", encoding="utf-8")):
            row = dict(row, start=float(row["start"]), end=float(row["end"]), crops=int(row["crops"]),
                       block=row.get("block") or "train", files=[])
            self.tracklets[row["tracklet"]] = row
        for row in csv.DictReader(open(self.folder / "crops.csv", encoding="utf-8")):
            if row["tracklet"] in self.tracklets:
                self.tracklets[row["tracklet"]]["files"].append((float(row["time"]), row["file"]))
        for t in self.tracklets.values():
            t["files"].sort()
        plan_path = self.folder / "plan.json"
        self.plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None
        self.cameras = (self.plan or {}).get("cameras") or sorted({t["camera"] for t in self.tracklets.values()})
        self.labels = self._load_labels()
        self.vectors = {}

    # ------------------------------------------------------------ storage
    def _load_labels(self):
        path = self.folder / "labels.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {"version": 1, "tracklets": {}, "windows": {}, "pairs": {}, "next": {}}

    def _save(self):
        path = self.folder / "labels.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.labels, indent=1), encoding="utf-8")
        temp.replace(path)

    # ------------------------------------------------------------ windows
    def windows(self):
        """Every window with its block, progress and counts."""
        present = defaultdict(list)
        for t in self.tracklets.values():
            present[t["window"]].append(t)
        planned = (self.plan or {}).get("windows") or [
            {"window": w, "block": rows[0]["block"], "done": True} for w, rows in sorted(present.items())]
        out = []
        for item in planned:
            name = item["window"]
            rows = present.get(name, [])
            state = self.labels["windows"].get(name, {})
            people = {self.labels["tracklets"].get(t["tracklet"]) for t in rows}
            people.discard(None)
            people.discard(JUNK)
            out.append({"window": name, "block": item["block"], "start": item.get("start"),
                        "ready": bool(item.get("done", True)) and bool(rows), "tracklets": len(rows),
                        "people": len(people), "status": state.get("status", "todo"),
                        "seconds_spent": state.get("seconds", 0)})
        return out

    def _window_rows(self, window):
        return sorted((t for t in self.tracklets.values() if t["window"] == window),
                      key=lambda t: (t["camera"], t["start"]))

    # ------------------------------------------------------------ vectors
    def _ensure_vectors(self, names):
        """Mean appearance vector per tracklet (5 evenly spaced pictures), cached on disk."""
        missing = [n for n in names if n not in self.vectors]
        if not missing:
            return
        cache = self.folder / f"embeddings_{self.model_name}.npz"
        if cache.exists() and not self.vectors:
            data = np.load(cache, allow_pickle=False)
            self.vectors.update(dict(zip(data["names"].tolist(), data["vectors"])))
            missing = [n for n in names if n not in self.vectors]
        if not missing or self.embedder is None:
            for n in missing:
                self.vectors.setdefault(n, None)
            return
        import cv2
        for start in range(0, len(missing), 24):
            chunk = missing[start:start + 24]
            images, owners = [], []
            for name in chunk:
                files = self.tracklets[name]["files"]
                picks = np.linspace(0, len(files) - 1, min(5, len(files))).round().astype(int) if files else []
                for i in sorted(set(picks.tolist() if len(files) else [])):
                    image = cv2.imread(str(self.folder / files[i][1]))
                    if image is not None:
                        images.append(image)
                        owners.append(name)
            if not images:
                continue
            vectors = self.embedder.embed(images)
            owners = np.asarray(owners)
            for name in chunk:
                rows = vectors[owners == name]
                if len(rows):
                    mean = rows.mean(axis=0)
                    self.vectors[name] = mean / max(float(np.linalg.norm(mean)), 1e-12)
        valid = {k: v for k, v in self.vectors.items() if v is not None}
        if valid:
            np.savez(cache, names=np.array(list(valid)), vectors=np.stack(list(valid.values())))

    def _distance(self, names_a, names_b):
        a = np.stack([self.vectors[n] for n in names_a])
        b = np.stack([self.vectors[n] for n in names_b])
        return 1.0 - a @ b.T

    # ------------------------------------------------------------ proposals
    def _new_person(self, window):
        number = int(self.labels["next"].get(window, 0)) + 1
        self.labels["next"][window] = number
        return f"{window}_p{number:03d}"

    def _conflicts(self, names):
        """[n x n] True where two tracklets are seen at the same moment in the same camera."""
        rows = [self.tracklets[n] for n in names]
        cam = np.array([r["camera"] for r in rows])
        start = np.array([r["start"] for r in rows])
        end = np.array([r["end"] for r in rows])
        return (cam[:, None] == cam[None, :]) & (start[:, None] <= end[None, :]) & (start[None, :] <= end[:, None])

    def _propose(self, window):
        """First guess for a window: constrained average-linkage grouping.

        Groups are joined while their average distance is below the model's
        strict threshold, and never when they contain two tracklets seen at
        the same moment in the same camera (certainly two people).
        """
        rows = self._window_rows(window)
        names = [t["tracklet"] for t in rows]
        self._ensure_vectors(names)
        usable = [n for n in names if self.vectors.get(n) is not None]
        groups = [[n] for n in usable]
        if len(usable) > 1:
            total = self._distance(usable, usable).astype(np.float64)   # sum of distances between groups
            blocked = self._conflicts(usable)
            np.fill_diagonal(blocked, True)
            count = np.ones(len(usable))
            alive = np.ones(len(usable), bool)
            while True:
                avg = total / np.outer(count, count)
                avg[blocked | ~alive[:, None] | ~alive[None, :]] = np.inf
                i, j = np.unravel_index(np.argmin(avg), avg.shape)
                if not avg[i, j] < self.strict:
                    break
                total[i, :] += total[j, :]
                total[:, i] += total[:, j]
                blocked[i, :] |= blocked[j, :]
                blocked[:, i] |= blocked[:, j]
                blocked[i, i] = True
                count[i] += count[j]
                alive[j] = False
                groups[i] += groups[j]
                groups[j] = []
        groups = [g for g in groups if g] + [[n] for n in names if n not in usable]
        for group in groups:
            person = self._new_person(window)
            for name in group:
                self.labels["tracklets"][name] = person

    def window_view(self, window):
        with self.lock:
            rows = self._window_rows(window)
            if not rows:
                raise KeyError(window)
            if any(t["tracklet"] not in self.labels["tracklets"] for t in rows):
                unlabeled = [t for t in rows if t["tracklet"] not in self.labels["tracklets"]]
                if len(unlabeled) == len(rows):
                    self._propose(window)
                else:
                    for t in unlabeled:
                        self.labels["tracklets"][t["tracklet"]] = self._new_person(window)
                state = self.labels["windows"].setdefault(window, {})
                state.setdefault("status", "todo")
                state.setdefault("opened", time.time())
                self._save()
            groups = defaultdict(list)
            for t in rows:
                groups[self.labels["tracklets"][t["tracklet"]]].append(t)
            people = []
            for person, members in groups.items():
                people.append({
                    "person": person, "junk": person == JUNK,
                    "cameras": sorted({m["camera"] for m in members}),
                    "tracklets": [self._public(m) for m in sorted(members, key=lambda m: (m["camera"], m["start"]))],
                })
            people.sort(key=lambda p: (p["junk"], -len(p["cameras"]), -len(p["tracklets"]), p["person"]))
            return {"window": window, "block": rows[0]["block"],
                    "status": self.labels["windows"].get(window, {}).get("status", "todo"),
                    "people": people, "suggestions": self._suggestions(groups)}

    def _public(self, t):
        files = t["files"]
        middle = files[len(files) // 2][1] if files else None
        return {"tracklet": t["tracklet"], "camera": t["camera"], "start": t["start"], "end": t["end"],
                "crops": t["crops"], "thumb": middle,
                "strip": [f for _, f in files[::max(1, len(files) // 4)]][:4]}

    def _suggestions(self, groups, limit=12):
        """Pairs of groups in this window that may be the same person."""
        persons = [p for p in groups if p != JUNK]
        names = [t["tracklet"] for p in persons for t in groups[p]]
        self._ensure_vectors(names)
        names = [n for n in names if self.vectors.get(n) is not None]
        if not names:
            return []
        owner = {t["tracklet"]: p for p in persons for t in groups[p]}
        persons = sorted({owner[n] for n in names})
        member = np.zeros((len(persons), len(names)))
        index = {p: i for i, p in enumerate(persons)}
        for k, n in enumerate(names):
            member[index[owner[n]], k] = 1.0
        sizes = member.sum(axis=1)
        avg = member @ self._distance(names, names) @ member.T / np.outer(sizes, sizes)
        clash = (member @ self._conflicts(names).astype(float) @ member.T) > 0
        out = []
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                if not clash[i, j] and avg[i, j] < self.possible:
                    out.append({"a": persons[i], "b": persons[j], "distance": round(float(avg[i, j]), 3)})
        return sorted(out, key=lambda s: s["distance"])[:limit]

    # ------------------------------------------------------------ edits
    def _conflict(self, names):
        rows = [self.tracklets[n] for n in names]
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if a["camera"] == b["camera"] and _overlap(a, b):
                    return f"{a['camera']} shows both at the same moment, so they are two different people"
        return None

    def merge(self, window, persons=None, tracklets=None, force=False):
        """Make one person from whole groups and/or single tracklets."""
        with self.lock:
            names = list(tracklets or [])
            for person in persons or []:
                names += [n for n, p in self.labels["tracklets"].items()
                          if p == person and self.tracklets.get(n, {}).get("window") == window]
            names = [n for n in dict.fromkeys(names) if n in self.tracklets and self.tracklets[n]["window"] == window]
            if len(names) < 2:
                raise ValueError("Pick at least two pictures or groups to merge.")
            problem = self._conflict(names)
            if problem and not force:
                raise ValueError(problem)
            target = next((p for p in (persons or []) if p != JUNK), None) or self._new_person(window)
            for name in names:
                self.labels["tracklets"][name] = target
            self._touch(window)
            return target

    def split(self, window, tracklets):
        """Move tracklets out into a new person of their own."""
        with self.lock:
            names = [n for n in tracklets if n in self.tracklets and self.tracklets[n]["window"] == window]
            if not names:
                raise ValueError("Pick the pictures to move out.")
            person = self._new_person(window)
            for name in names:
                self.labels["tracklets"][name] = person
            self._touch(window)
            return person

    def junk(self, window, tracklets):
        with self.lock:
            for name in tracklets:
                if name in self.tracklets and self.tracklets[name]["window"] == window:
                    self.labels["tracklets"][name] = JUNK
            self._touch(window)

    def set_status(self, window, status):
        with self.lock:
            if status not in ("todo", "done"):
                raise ValueError("status must be todo or done")
            state = self.labels["windows"].setdefault(window, {})
            state["status"] = status
            state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S") if status == "done" else None
            self._save()

    def _touch(self, window):
        state = self.labels["windows"].setdefault(window, {"status": "todo"})
        now = time.time()
        last = state.get("last_edit")
        if last and now - last < 300:
            state["seconds"] = round(state.get("seconds", 0) + (now - last), 1)
        state["last_edit"] = now
        self._save()

    # ------------------------------------------------------------ guided questions
    # One question at a time: "are these the same person?". Two kinds:
    #   member  does this piece belong with the rest of its group?
    #           (asked for every piece of every group; "different" or "can't
    #           tell" moves it out on its own)
    #   pair    are these two groups the same person? (closest pairs first;
    #           "same" joins them, anything else keeps them apart)
    # When no questions are left the window is marked done.

    def _state(self, window):
        state = self.labels["windows"].setdefault(window, {"status": "todo"})
        state.setdefault("checked", [])
        state.setdefault("apart", [])
        state.setdefault("history", [])
        return state

    def _groups(self, window):
        groups = defaultdict(list)
        for t in self._window_rows(window):
            groups[self.labels["tracklets"][t["tracklet"]]].append(t)
        return groups

    @staticmethod
    def _anchor(members):
        return max(members, key=lambda t: (t["crops"], -t["start"]))

    def _pictures(self, tracklets, count=4):
        """Up to ``count`` evenly spread pictures, one camera after another."""
        files = []
        for t in tracklets:
            picks = np.linspace(0, len(t["files"]) - 1, min(2, len(t["files"]))).round().astype(int)
            files += [(t["camera"], t["files"][i][1]) for i in sorted(set(picks.tolist()))]
        if len(files) > count:
            files = [files[i] for i in np.linspace(0, len(files) - 1, count).round().astype(int)]
        return [{"camera": c, "path": f} for c, f in files]

    def _side(self, tracklets):
        cams = sorted({t["camera"] for t in tracklets})
        return {"pictures": self._pictures(tracklets), "cameras": cams,
                "from": min(t["start"] for t in tracklets), "to": max(t["end"] for t in tracklets)}

    def next_question(self, window):
        with self.lock:
            self.window_view(window)  # makes sure the window has a first guess
            state = self._state(window)
            groups = self._groups(window)
            checked = set(state["checked"])
            remaining_members = 0
            question = None
            for person, members in sorted(groups.items()):
                if person == JUNK or len(members) < 2:
                    continue
                anchor = self._anchor(members)
                for t in sorted(members, key=lambda t: (t["camera"], t["start"])):
                    if t is anchor or t["tracklet"] in checked:
                        continue
                    remaining_members += 1
                    if question is None:
                        others = [m for m in members if m["tracklet"] in checked or m is anchor]
                        question = {"id": f"m:{t['tracklet']}", "kind": "member",
                                    "prompt": "Is the person on the right the same as the person on the left?",
                                    "left": self._side(others), "right": self._side([t])}
            apart = set(state["apart"])
            pairs = [s for s in self._suggestions(groups, limit=10_000)
                     if "|".join(sorted((s["a"], s["b"]))) not in apart]
            if question is None and pairs:
                s = pairs[0]
                question = {"id": f"p:{s['a']}|{s['b']}", "kind": "pair",
                            "prompt": "Are these two the same person?",
                            "left": self._side(groups[s["a"]]), "right": self._side(groups[s["b"]])}
            answered = len(state["history"])
            if question is None:
                if state.get("status") != "done":
                    state["status"] = "done"
                    state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    self._save()
                return {"done": True, "answered": answered,
                        "people": sum(1 for p in groups if p != JUNK)}
            return {"done": False, "question": question, "answered": answered,
                    "remaining": remaining_members + len(pairs)}

    def answer(self, window, qid, verdict):
        """verdict: same | different | unsure | unusable (the right-hand piece)."""
        if verdict not in ("same", "different", "unsure", "unusable"):
            raise ValueError("Unknown answer")
        with self.lock:
            state = self._state(window)
            kind, _, rest = qid.partition(":")
            snapshot = {}
            record = {"qid": qid, "verdict": verdict, "restore": snapshot, "checked": None, "apart": None}
            if kind == "m":
                name = rest
                if name not in self.tracklets or self.tracklets[name]["window"] != window:
                    raise ValueError("That piece is not in this window")
                snapshot[name] = self.labels["tracklets"][name]
                if verdict == "unusable":
                    self.labels["tracklets"][name] = JUNK
                elif verdict != "same":  # different or can't tell: keep them apart
                    self.labels["tracklets"][name] = self._new_person(window)
                state["checked"].append(name)
                record["checked"] = name
            elif kind == "p":
                a, _, b = rest.partition("|")
                if verdict == "same":
                    names = [n for n, p in self.labels["tracklets"].items()
                             if p in (a, b) and self.tracklets.get(n, {}).get("window") == window]
                    for n in names:
                        snapshot[n] = self.labels["tracklets"][n]
                    for n in names:
                        self.labels["tracklets"][n] = a
                else:
                    key = "|".join(sorted((a, b)))
                    state["apart"].append(key)
                    record["apart"] = key
            else:
                raise ValueError("Unknown question")
            if state.get("status") == "done":
                state["status"] = "todo"
            state["history"].append(record)
            self._touch(window)

    def undo(self, window):
        with self.lock:
            state = self._state(window)
            if not state["history"]:
                raise ValueError("Nothing to undo")
            record = state["history"].pop()
            for name, person in record["restore"].items():
                self.labels["tracklets"][name] = person
            if record["checked"] and record["checked"] in state["checked"]:
                state["checked"].remove(record["checked"])
            if record["apart"] and record["apart"] in state["apart"]:
                state["apart"].remove(record["apart"])
            state["status"] = "todo"
            self._save()

    # ------------------------------------------------------------ second look at joins
    # A wrong "same" on a join merges two people, so every join gets a second,
    # slower look. "Different" or "can't tell" separates the joined piece again.

    def _joins(self):
        order = {"test": 0, "val": 1, "train": 2}
        windows = sorted(self.windows(), key=lambda w: (order.get(w["block"], 3), w["window"]))
        for w in windows:
            state = self.labels["windows"].get(w["window"], {})
            for index, record in enumerate(state.get("history", [])):
                if record["qid"].startswith("p:") and record["verdict"] == "same" and record["restore"]:
                    yield w, index, record

    def next_join_review(self):
        with self.lock:
            pending = [(w, i, r) for w, i, r in self._joins() if not r.get("reviewed")]
            total = sum(1 for _ in self._joins())
            for w, index, record in pending:
                a, _, b = record["qid"][2:].partition("|")
                left = [n for n, old in record["restore"].items() if old == a]
                right = [n for n, old in record["restore"].items() if old == b]
                current = self.labels["tracklets"]
                together = [n for n in left + right if current.get(n) == current.get(right[0] if right else "")]
                if not left or not right or len(together) < len(left) + len(right):
                    record["reviewed"] = "changed later"  # already split or changed since: nothing to review
                    continue
                return {"done": False, "window": w["window"], "block": w["block"], "index": index,
                        "left": self._side([self.tracklets[n] for n in left]),
                        "right": self._side([self.tracklets[n] for n in right]),
                        "answered": total - len(pending), "remaining": len(pending)}
            self._save()
            return {"done": True, "answered": total, "remaining": 0}

    def review_join(self, window, index, verdict):
        if verdict not in ("same", "different", "unsure"):
            raise ValueError("Unknown answer")
        with self.lock:
            record = self._state(window)["history"][int(index)]
            if not record["qid"].startswith("p:"):
                raise ValueError("Not a join")
            if verdict != "same":
                a, _, b = record["qid"][2:].partition("|")
                right = [n for n, old in record["restore"].items() if old == b]
                person = self._new_person(window)
                for n in right:
                    self.labels["tracklets"][n] = person
                self._state(window)["apart"].append("|".join(sorted((a, person))))
            record["reviewed"] = verdict
            self._save()

    # ------------------------------------------------------------ one consistent answer key
    RECHECK_WEIGHT = 5.0      # a re-checked answer counts this many times
    SKIP_TRAIN_ABOVE = 0.60   # training/training pairs at least this far apart are not asked

    def _answer_edges(self, people):
        """Human answers between people: {(a, b): weight}, + for same, - for different."""
        edges = {}
        rechecked = self.labels.get("rechecked", {})
        for key, verdict in self.labels["pairs"].items():
            a, _, b = key.partition("|")
            if a in people and b in people and a != b:
                weight = self.RECHECK_WEIGHT if key in rechecked else 1.0
                edges[(a, b)] = weight if verdict == "same" else -weight
        for state in self.labels["windows"].values():  # inside a window: groups the labeller kept apart
            for key in state.get("apart", []):
                a, _, b = key.partition("|")
                if a in people and b in people and a != b and (a, b) not in edges and (b, a) not in edges:
                    edges[(a, b)] = -1.0
        return edges

    def _consistent(self):
        """Correlation clustering of the people in done windows.

        Returns (cluster id per person, disputed answers as sorted "a|b" keys,
        answer edges). Each group of people joined by "same" answers is split
        into the clusters that disagree with the smallest total answer weight
        (local search, 20 seeded starts); disputed = answers still disagreeing,
        not yet re-checked. Cached until an answer changes.
        """
        people = self._done_people()
        edges = self._answer_edges(people)
        signature = hash((frozenset(people), frozenset(edges.items())))
        cached = getattr(self, "_consistent_cache", None)
        if cached and cached[0] == signature:
            return cached[1]
        neighbours = defaultdict(dict)
        for (a, b), w in edges.items():
            neighbours[a][b] = neighbours[a].get(b, 0.0) + w
            neighbours[b][a] = neighbours[a][b]
        parent = {p: p for p in people}

        def find(p):
            while parent[p] != p:
                parent[p] = parent[parent[p]]
                p = parent[p]
            return p

        for (a, b), w in edges.items():
            if w > 0:
                parent[find(a)] = find(b)
        components = defaultdict(list)
        for p in sorted(people):
            components[find(p)].append(p)
        cluster, disputed = {}, []
        rechecked = self.labels.get("rechecked", {})
        for root, nodes in components.items():
            inside = set(nodes)
            links = [(a, b, w) for a in nodes for b, w in neighbours[a].items() if a < b and b in inside]
            if all(w > 0 for _, _, w in links):
                for p in nodes:
                    cluster[p] = root
                continue
            rng = random.Random(len(nodes))
            best = None
            for trial in range(20):
                label = {n: 0 for n in nodes} if trial == 0 else {n: rng.randrange(1 + len(nodes) // 3) for n in nodes}
                for _ in range(100):
                    moved = False
                    order = list(nodes)
                    rng.shuffle(order)
                    for n in order:
                        score = defaultdict(float)  # total answer weight from n to each cluster
                        for m, w in neighbours[n].items():
                            if m in inside and m != n:
                                score[label[m]] += w
                        here = score.get(label[n], 0.0)
                        target, value = max(score.items(), key=lambda kv: kv[1], default=(None, 0.0))
                        if value <= 0:
                            target, value = max(label.values()) + 1, 0.0  # better on its own
                        if target != label[n] and value > here + 1e-9:
                            label[n] = target
                            moved = True
                    if not moved:
                        break
                cost = sum(abs(w) for a, b, w in links if (w > 0) != (label[a] == label[b]))
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, dict(label))
            label = best[1]
            for p in nodes:
                cluster[p] = f"{root}#{label[p]}"
            for a, b, w in links:
                key = "|".join(sorted((a, b)))
                if (w > 0) != (label[a] == label[b]) and key not in rechecked:
                    disputed.append(key)
        result = (cluster, sorted(disputed), edges)
        self._consistent_cache = (signature, result)
        return result

    # ------------------------------------------------------------ lookalike check, one at a time
    def next_lookalike(self):
        data = self.lookalikes(limit=1)
        if not data["pairs"]:
            return {"done": True, "answered": data["decided"], "remaining": 0}
        pair = data["pairs"][0]
        people = self._done_people()
        return {"done": False, "a": pair["a"], "b": pair["b"], "kind": pair["kind"],
                "a_block": pair["a_block"], "b_block": pair["b_block"],
                "left": self._side([self.tracklets[n] for n in people[pair["a"]]["tracklets"]]),
                "right": self._side([self.tracklets[n] for n in people[pair["b"]]["tracklets"]]),
                "answered": data["decided"], "remaining": data["remaining"]}

    def next_window(self):
        """The first unfinished, ready window: test first, then validation, then training."""
        order = {"test": 0, "val": 1, "train": 2}
        candidates = [w for w in self.windows() if w["ready"] and w["status"] != "done"]
        candidates.sort(key=lambda w: (order.get(w["block"], 3), w["window"]))
        return candidates[0]["window"] if candidates else None

    # ------------------------------------------------------------ people across windows
    def _done_people(self):
        """person -> {block, window, tracklets} for windows marked done."""
        done = {w for w, s in self.labels["windows"].items() if s.get("status") == "done"}
        people = {}
        for name, person in self.labels["tracklets"].items():
            t = self.tracklets.get(name)
            if person == JUNK or t is None or t["window"] not in done:
                continue
            entry = people.setdefault(person, {"block": t["block"], "window": t["window"], "tracklets": []})
            entry["tracklets"].append(name)
        return people

    def lookalikes(self, limit=30):
        """Questions still worth asking about people from DIFFERENT windows.

        First the re-checks (answers that disagree with the consistent
        grouping), then one question per pair of groups that no answer settles
        yet: leak checks first, then the rest, closest first.
        """
        with self.lock:
            people = self._done_people()
            names = [n for p in people.values() for n in p["tracklets"]]
            self._ensure_vectors(names)
            means = {}
            for person, entry in people.items():
                vs = [self.vectors[n] for n in entry["tracklets"] if self.vectors.get(n) is not None]
                if vs:
                    m = np.mean(vs, axis=0)
                    means[person] = m / max(float(np.linalg.norm(m)), 1e-12)
            keys = list(means)
            if len(keys) < 2:
                return {"pairs": [], "remaining": 0, "decided": len(self.labels["pairs"])}
            index = {k: i for i, k in enumerate(keys)}
            matrix = np.stack([means[k] for k in keys])
            dist = 1.0 - matrix @ matrix.T
            cluster, disputed, edges = self._consistent()
            between = defaultdict(float)  # net answer weight between two groups
            for (a, b), w in edges.items():
                if cluster[a] != cluster[b]:
                    between[frozenset((cluster[a], cluster[b]))] += w

            def item(a, b, kind):
                d = dist[index[a], index[b]] if a in index and b in index else float("nan")
                return {"a": a, "b": b, "distance": round(float(d), 3), "kind": kind,
                        "a_block": people[a]["block"], "b_block": people[b]["block"],
                        "a_tracklets": [self._public(self.tracklets[n]) for n in people[a]["tracklets"][:4]],
                        "b_tracklets": [self._public(self.tracklets[n]) for n in people[b]["tracklets"][:4]]}

            rechecks = [item(*key.split("|"), "re-check") for key in disputed]
            closest, skipped = {}, defaultdict(int)
            for i, a in enumerate(keys):
                for j in range(i + 1, len(keys)):
                    b = keys[j]
                    d = float(dist[i, j])
                    if people[a]["window"] == people[b]["window"] or d >= self.possible:
                        continue
                    if "|".join(sorted((a, b))) in self.labels["pairs"]:
                        continue
                    ca, cb = cluster[a], cluster[b]
                    if ca == cb:
                        skipped["already the same person"] += 1
                        continue
                    if between.get(frozenset((ca, cb)), 0.0) < 0:
                        skipped["already kept apart"] += 1
                        continue
                    if people[a]["block"] == people[b]["block"] == "train" and d >= self.SKIP_TRAIN_ABOVE:
                        skipped["training pair, very unlikely"] += 1
                        continue
                    group = frozenset((ca, cb))
                    if group in closest and closest[group][0] <= d:
                        skipped["same two groups, asked once"] += 1
                        continue
                    if group in closest:
                        skipped["same two groups, asked once"] += 1
                    closest[group] = (d, a, b)
            pairs = [item(a, b, "same block" if people[a]["block"] == people[b]["block"] else "leak check")
                     for _, a, b in closest.values()]
            pairs.sort(key=lambda p: (p["kind"] != "leak check", p["distance"]))
            pairs = rechecks + pairs
            return {"pairs": pairs[:limit], "remaining": len(pairs), "decided": len(self.labels["pairs"]),
                    "rechecks": len(rechecks), "skipped": dict(skipped)}

    def decide_pair(self, a, b, verdict):
        if verdict not in ("same", "different", "clear"):
            raise ValueError("verdict must be same, different or clear")
        with self.lock:
            key = "|".join(sorted((a, b)))
            rechecked = self.labels.setdefault("rechecked", {})
            if verdict == "clear":
                self.labels["pairs"].pop(key, None)
                rechecked.pop(key, None)
            else:
                cached = getattr(self, "_consistent_cache", None)
                if key in self.labels["pairs"] or (cached and key in cached[1][1]):
                    rechecked[key] = verdict  # a second answer to the same question: it now counts more
                self.labels["pairs"][key] = verdict
            self._save()

    # ------------------------------------------------------------ split + export
    def identities(self):
        """Final identities after cross-window decisions, and leaked people.

        Returns (identity -> {block, tracklets}, dropped people with reasons).
        """
        people = self._done_people()
        cluster, _, _ = self._consistent()  # one person per cluster of the consistent grouping
        members = defaultdict(list)
        for person in sorted(people):
            members[cluster[person]].append(person)
        rank = {"train": 0, "val": 1, "test": 2}
        identities, dropped = {}, {}
        for persons in members.values():
            # a person found in two splits stays only in the earliest one (train before val before test)
            first = min({people[p]["block"] for p in persons}, key=lambda b: rank.get(b, 3))
            keep = [p for p in persons if people[p]["block"] == first]
            for p in persons:
                if people[p]["block"] != first:
                    dropped[p] = f"also appears in {first}"
            identities[keep[0]] = {"block": first, "tracklets": [n for p in keep for n in people[p]["tracklets"]]}
        return identities, dropped

    def stats(self):
        with self.lock:
            identities, dropped = self.identities()
            out = {}
            for block in ("train", "val", "test"):
                ids = [i for i in identities.values() if i["block"] == block]
                cams = [len({self.tracklets[n]["camera"] for n in i["tracklets"]}) for i in ids]
                out[block] = {"people": len(ids), "multi_camera_people": sum(c >= 2 for c in cams),
                              "tracklets": sum(len(i["tracklets"]) for i in ids),
                              "pictures": sum(self.tracklets[n]["crops"] for i in ids for n in i["tracklets"])}
            windows = self.windows()
            out["windows_done"] = sum(w["status"] == "done" for w in windows)
            out["windows_total"] = len(windows)
            out["minutes_spent"] = round(sum(w["seconds_spent"] for w in windows) / 60, 1)
            out["dropped_as_leaks"] = len(dropped)
            out["lookalike_pairs_decided"] = len(self.labels["pairs"])
            return out

    def export(self, name=None, train_windows=None):
        """Write the Market-1501-style dataset; returns a summary.

        ``train_windows``: keep only training pictures from these windows
        (validation and test unchanged), e.g. to compare training on fewer
        labelled minutes against the same test people.
        """
        with self.lock:
            identities, dropped = self.identities()
            if train_windows is not None:
                keep = set(train_windows)
                for key in list(identities):
                    if identities[key]["block"] == "train":
                        identities[key]["tracklets"] = [n for n in identities[key]["tracklets"]
                                                        if self.tracklets[n]["window"] in keep]
                        if not identities[key]["tracklets"]:
                            identities.pop(key)
            name = name or self.folder.name
            out = EXPORTS / name
            if out.exists():
                shutil.rmtree(out)
            cam_index = {c: i + 1 for i, c in enumerate(self.cameras)}
            summary = {"dataset": self.folder.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "cameras": cam_index, "dropped_as_leaks": dropped, "splits": {},
                       "train_windows": sorted(train_windows) if train_windows is not None else "all done"}
            for block in ("train", "val", "test"):
                ids = sorted((k for k, v in identities.items() if v["block"] == block))
                numbers = {k: i + 1 for i, k in enumerate(ids)}
                counts = {"people": len(ids), "pictures": 0, "query": 0, "gallery": 0}
                for ident in ids:
                    tracklets = sorted((self.tracklets[n] for n in identities[ident]["tracklets"]),
                                       key=lambda t: (t["camera"], t["start"]))
                    multi_camera = len({t["camera"] for t in tracklets}) >= 2
                    queried = set()
                    for t in tracklets:
                        middle = len(t["files"]) // 2
                        for k, (time_s, file) in enumerate(t["files"]):
                            cam = cam_index.get(t["camera"], 0)
                            target_name = f"{numbers[ident]:04d}_c{cam}s1_{int(round(time_s * 25)):06d}_{k:02d}.jpg"
                            if block == "train":
                                folder = out / "train"
                            elif multi_camera and t["camera"] not in queried and k == middle:
                                folder = out / block / "query"
                                queried.add(t["camera"])
                                counts["query"] += 1
                            else:
                                folder = out / block / "gallery"
                                counts["gallery"] += 1
                            folder.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(self.folder / file, folder / target_name)
                            counts["pictures"] += 1
                summary["splits"][block] = counts
            summary["rules"] = [
                "Splits are separate time blocks with gaps between them.",
                "One person never spans two splits; people found in two blocks were removed from the later one.",
                "Only windows marked done by the labeller are included; junk is excluded.",
                "Query: one picture per person per camera (people seen in 2+ cameras); same-camera matches "
                "are ignored when scoring, so the test is cross-camera.",
            ]
            (out / "dataset.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
            return summary
