"""Final v3 comparison, recomputed from the saved per-image predictions (never copied from results.json).

  python compare_v3.py MANIFEST.csv TRUFOR_TEST_EXTRA.csv OUT.json
Seeds: mean and sample SD. Bands minus encoder: paired by seed, with a 95% bootstrap interval over source groups
of the test split (seeds held fixed). IoU: threshold 0.5, pixels pooled over the images of a source.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "first_study"))
import settings as L
from huggingface_hub import hf_hub_download

SEEDS, ARMS = (42, 123, 456), ("bands", "encoder")
SETS = ["val", "test", "extra"] + [f"test_{d}" for d in ("jpeg_75", "jpeg_50", "blur_1.0", "blur_2.0", "rescale_0.5", "noise_8.0")]
PAIRS = (("casia_tp", "casia_au"), ("defacto", "coco_au"), ("sagi_sp", "coco_au"))
M = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
tok, repo = L.hf_settings(L.load_env()[0])

def f1(y, p, w=None):
    c = np.bincount(3 * y + p, w, 9).reshape(3, 3); d = np.diag(c)
    return 100 * float(np.mean(2 * d / np.maximum(c.sum(0) + c.sum(1), 1e-9)))

def metrics(z, split):
    y, p, s = z["labels"], z["probs"].argmax(1), z["source"]; o = {}
    if split != "extra": o["macro_f1"] = f1(y, p)
    for k in np.unique(s):
        m = s == k; o["acc/" + k] = 100 * float((p[m] == y[m]).mean())
        if y[m][0] == 2: o["iou/" + k] = 100 * float(z["inter"][m].sum() / z["union"][m].sum())
    if split == "test":
        e = z["probs"][:, 2]
        for a, b in PAIRS: o[f"auc/{a}"] = float(roc_auc_score(np.r_[np.ones((s == a).sum()), np.zeros((s == b).sum())], np.r_[e[s == a], e[s == b]]))
    return o

P, res, bad = {}, {}, []
for a in ARMS:
    for sd in SEEDS:
        j = f"runs_v3/s3_{a}_s{sd}/"; R = json.load(open(hf_hub_download(repo, j + "results.json", token=tok)))
        res[a, sd] = {"best_epoch": R["best_epoch"], "n_params": R["n_params"]}
        for n in SETS:
            z = dict(np.load(hf_hub_download(repo, j + f"predictions_{n}.npz", token=tok))); sp = n.split("_")[0]
            t = R["val"] if n == "val" else R["extra"] if n == "extra" else R["test"]["clean"] if n == "test" else R["test"]["degraded"][n[5:]]
            ok = set(z["item_id"]) == {i for i, r in M.items() if r["split"] == sp} and len(set(z["item_id"])) == len(z["item_id"]) \
                and all(int(M[i]["label"]) == l and M[i]["source"] == s for i, l, s in zip(z["item_id"], z["labels"], z["source"])) \
                and abs(f1(z["labels"], z["probs"].argmax(1)) - t["macro_f1"]) < 1e-6
            if not ok: bad.append((a, sd, n))
            if n == "test": P[a, sd] = z
            res[a, sd][n] = metrics(z, sp if n == sp else "deg")
assert not bad, bad
out = {"verified_files": len(ARMS) * len(SEEDS) * len(SETS), "runs": {f"{a}_s{s}": res[a, s] for a in ARMS for s in SEEDS}, "summary": {}}
for n in SETS:
    for k in res["bands", 42][n]:
        v = {a: np.array([res[a, s][n][k] for s in SEEDS]) for a in ARMS}; d = v["bands"] - v["encoder"]
        out["summary"][f"{n}/{k}"] = {**{a: [float(v[a].mean()), float(v[a].std(ddof=1))] for a in ARMS}, "diff": float(d.mean()), "diff_by_seed": d.tolist()}
# bootstrap over groups, test split
ids = P["bands", 42]["item_id"]
assert all((P[k]["item_id"] == ids).all() for k in P)
g = np.unique([M[i]["group"] for i in ids], return_inverse=True)[1]; src = P["bands", 42]["source"]; y = P["bands", 42]["labels"]; rng = np.random.default_rng(0)
B = {"macro_f1": [], **{"iou/" + e: [] for e, _ in PAIRS}}
pr = {k: z["probs"].argmax(1) for k, z in P.items()}
for _ in range(2000):
    w = np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)[g].astype(float)
    B["macro_f1"].append(np.mean([f1(y, pr["bands", s], w) - f1(y, pr["encoder", s], w) for s in SEEDS]))
    for e, _a in PAIRS:
        m = src == e; io = lambda z: 100 * (w[m] * z["inter"][m]).sum() / (w[m] * z["union"][m]).sum()
        B["iou/" + e].append(np.mean([io(P["bands", s]) - io(P["encoder", s]) for s in SEEDS]))
out["bootstrap_diff_ci95"] = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in B.items()}
T = list(csv.DictReader(open(sys.argv[2], encoding="utf-8"))); out["trufor"] = {}
for st in ("native", "s384"):
    o = out["trufor"][st] = {}
    for s in sorted({r["source"] for r in T}):
        X = [r for r in T if r["source"] == s and r["setting"] == st]
        if X[0]["label"] == "2": o["iou/" + s] = 100 * sum(int(r["inter"]) for r in X) / sum(int(r["union"]) for r in X)
        else: o["false_mask_pct/" + s] = 100 * float(np.mean([int(r["pred_px"]) for r in X])) / 384 ** 2
    q = {s: [float(r["score"]) for r in T if r["source"] == s and r["setting"] == st] for s in {x for p in PAIRS for x in p}}
    for a, b in PAIRS: o["auc/" + a] = float(roc_auc_score([1] * len(q[a]) + [0] * len(q[b]), q[a] + q[b]))
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
print("verified prediction files:", out["verified_files"], "| best epochs", {k: v["best_epoch"] for k, v in out["runs"].items()})
for k, v in out["summary"].items(): print(f"{k:34s} bands {v['bands'][0]:7.3f}+-{v['bands'][1]:.3f}  encoder {v['encoder'][0]:7.3f}+-{v['encoder'][1]:.3f}  diff {v['diff']:+.3f} {np.round(v['diff_by_seed'], 3).tolist()}")
print("bootstrap", json.dumps(out["bootstrap_diff_ci95"])); print("trufor", json.dumps(out["trufor"]))
