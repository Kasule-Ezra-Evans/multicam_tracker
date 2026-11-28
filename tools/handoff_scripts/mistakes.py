"""Which first-guess mistakes do Intel 0277 and our round-2 model make, on people neither trained on?"""
import sys
from pathlib import Path

ROOT = Path(r"c:\Users\who\Documents\Qoder\2026-11-09\215b0ff6\multicam_tracker")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "training")]
import cv2
import numpy as np
from eval_reid_dataset import features
from multicam.registry import load_registry, weights_path
from multicam.reid import OsnetOnnxReID
from train_osnet import read_split

cv2.setNumThreads(1)
reg = load_registry()["models"]
names = {"Intel": "person_reid_retail_0277", "Ours": "osnet_ain_ours_r2"}
models = {k: OsnetOnnxReID(weights_path(reg[m]), device="cpu", threads=2,
                           input_format=reg[m].get("input_format", "imagenet_rgb")) for k, m in names.items()}


def colour(path):
    im = cv2.imread(path)
    im = im[: im.shape[0] // 2]                     # upper body: clothing colours
    h = cv2.calcHist([cv2.cvtColor(im, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, None).flatten()


def sim(a, b):
    return float(cv2.compareHist(colour(a), colour(b), cv2.HISTCMP_CORREL))


for title, folder in (("Plaza held-out test people", ROOT / "datasets/reid/ug_plaza_v2/test"),
                      ("WILDTRACK crowd exam", ROOT / "datasets/reid/r3_wildtrack_part/exam/test")):
    q, g = read_split(folder / "query"), read_split(folder / "gallery")
    F = {k: (features(m, q), features(m, g)) for k, m in models.items()}
    qid, qcam = F["Intel"][0][1], F["Intel"][0][2]
    gid, gcam = F["Intel"][1][1], F["Intel"][1][2]
    D = {k: 1 - F[k][0][0] @ F[k][1][0].T for k in models}
    D["Both"] = 0.5 * D["Intel"] + 0.5 * D["Ours"]
    top, ok, valid = {}, {}, []
    for i in range(len(q)):
        keep = ~((gid == qid[i]) & (gcam == qcam[i]))
        valid.append((gid[keep] == qid[i]).any())
    valid = np.array(valid)
    for k, d in D.items():
        d = d.copy()
        d[(gid[None] == qid[:, None]) & (gcam[None] == qcam[:, None])] = 9
        top[k] = d.argmin(1)
        ok[k] = gid[top[k]] == qid
    n = int(valid.sum())
    I, O, B = ok["Intel"][valid], ok["Ours"][valid], ok["Both"][valid]
    print(f"\n=== {title}: {n} questions")
    print("first guess right: " + ", ".join(f"{k} {ok[k][valid].mean():.3f}" for k in D))
    print(f"both right {np.sum(I & O)} | only Intel right {np.sum(I & ~O)} | only Ours right {np.sum(~I & O)} | both wrong {np.sum(~I & ~O)}")
    print(f"when only Intel was right, the pair answered right {np.sum(B & I & ~O)} of {np.sum(I & ~O)}; "
          f"when only Ours was right, {np.sum(B & ~I & O)} of {np.sum(~I & O)}; "
          f"when both were wrong, {np.sum(B & ~I & ~O)} of {np.sum(~I & ~O)}")
    heights = np.array([cv2.imread(p).shape[0] for p, _, _ in q])[valid]
    cut = np.median(heights)
    for label, m in ((f"smaller people (under {cut:.0f} px)", heights < cut), ("larger people", heights >= cut)):
        print(f"  {label}: Intel {I[m].mean():.3f}, Ours {O[m].mean():.3f}, Both {B[m].mean():.3f} ({m.sum()})")
    rng = np.random.RandomState(0)
    idx = np.where(valid)[0]
    for k in ("Intel", "Ours"):
        wrong = [i for i in idx if not ok[k][i]][:120]
        if wrong:
            cols = np.mean([sim(q[i][0], g[top[k][i]][0]) for i in wrong])
            samecam = np.mean([gcam[top[k][i]] == qcam[i] for i in wrong])
            print(f"  {k} wrong guesses: clothing-colour similarity to the query {cols:.2f}; "
                  f"wrong person from the query's own camera {samecam:.0%}")
    rand = []
    for i in idx[:120]:
        others = np.where(gid != qid[i])[0]
        rand.append(sim(q[i][0], g[others[rng.randint(len(others))]][0]))
    print(f"  (random different person: colour similarity {np.mean(rand):.2f})")
