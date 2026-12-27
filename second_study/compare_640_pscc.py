"""640 px against 384 px encoder, and PSCC-Net against both, recomputed from saved per-image files.

  python compare_640_pscc.py MANIFEST.csv PSCC_TEST.csv PSCC_EXTRA.csv OUT.json
Mean and sample SD over three seeds; 95% bootstrap intervals over source groups with seeds held fixed.
IoU: threshold 0.5, 384 x 384 grid for every model, pixels pooled over the images of a source.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "first_study"))
import settings as L
from huggingface_hub import hf_hub_download

SEEDS, ARMS = (42, 123, 456), ("encoder", "encoder640")
DEG = ("jpeg_75", "jpeg_50", "blur_1.0", "blur_2.0", "rescale_0.5", "noise_8.0")
SETS = ["val", "test", "extra"] + [f"test_{d}" for d in DEG]
EDITS = (("casia_tp", "casia_au", "test"), ("defacto", "coco_au", "test"), ("sagi_sp", "coco_au", "test"),
         ("sagi_oi_sp", "openimages_au", "extra"), ("sagi_hdpainter", None, "extra"), ("sagi_fr", None, "extra"))
M = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
tok, repo = L.hf_settings(L.load_env()[0])


def f1(y, p, w=None):
    c = np.bincount(3 * y + p, w, 9).reshape(3, 3); d = np.diag(c)
    return 100 * float(np.mean(2 * d / np.maximum(c.sum(0) + c.sum(1), 1e-9)))


Z, best = {}, {}
for a in ARMS:
    for s in SEEDS:
        j = f"runs_v3/s3_{a}_s{s}/"; R = json.load(open(hf_hub_download(repo, j + "results.json", token=tok))); best[f"{a}_s{s}"] = R["best_epoch"]
        for n in SETS:
            z = dict(np.load(hf_hub_download(repo, j + f"predictions_{n}.npz", token=tok))); o = np.argsort(z["item_id"]); k = len(o)
            z = {q: (v[o] if v.ndim and len(v) == k else v) for q, v in z.items()}; sp = n.split("_")[0]
            t = R["val"] if n == "val" else R["extra"] if n == "extra" else R["test"]["clean"] if n == "test" else R["test"]["degraded"][n[5:]]
            assert list(z["item_id"]) == sorted(i for i, r in M.items() if r["split"] == sp), (a, s, n, "items")
            assert all(int(M[i]["label"]) == l and M[i]["source"] == q for i, l, q in zip(z["item_id"], z["labels"], z["source"])), (a, s, n, "labels")
            assert abs(f1(z["labels"], z["probs"].argmax(1)) - t["macro_f1"]) < 1e-6, (a, s, n, "macro-F1")
            Z[a, s, n] = z
for n in ("test", "extra"):
    r = Z["encoder", 42, n]["mask_area"]; assert all(np.allclose(Z[a, s, n]["mask_area"], r, atol=1e-6) for a in ARMS for s in SEEDS), "reference masks differ between input sizes"

ms = lambda v: [float(np.mean(v)), float(np.std(v, ddof=1))]
def one(z, sp):
    y, p, src = z["labels"], z["probs"].argmax(1), z["source"]; o = {} if sp == "extra" else {"macro_f1": f1(y, p)}
    for k in np.unique(src):
        m = src == k; o["acc/" + k] = 100 * float((p[m] == y[m]).mean())
        if y[m][0] == 2: o["iou/" + k] = 100 * float(z["inter"][m].sum() / z["union"][m].sum())
        elif y[m][0] == 0: o["false_mask/" + k] = 100 * float((z["union"][m] - z["mask_area"][m] * 384 ** 2 + z["inter"][m]).mean() / 384 ** 2)
    for e, a, q in EDITS:
        if a and q == sp: o["auc/" + e] = float(roc_auc_score(np.r_[np.ones((src == e).sum()), np.zeros((src == a).sum())], np.r_[z["probs"][src == e, 2], z["probs"][src == a, 2]]))
    return o
X = {k: one(z, k[2].split("_")[0]) for k, z in Z.items()}; summ = {}
for n in SETS:
    for k in X["encoder", 42, n]:
        v = {a: [X[a, s, n][k] for s in SEEDS] for a in ARMS}; d = np.subtract(v["encoder640"], v["encoder"])
        summ[f"{n}/{k}"] = {a: ms(v[a]) for a in ARMS} | {"diff": float(d.mean()), "diff_by_seed": d.tolist()}

T = {(r["id"], r["setting"]): r for f in sys.argv[2:4] for r in csv.DictReader(open(f, encoding="utf-8"))}
assert set(T) == {(i, s) for i, r in M.items() if r["split"] in ("test", "extra") and r["label"] in "02" for s in ("native", "s384")}, "PSCC-Net rows"
pscc = {}
for st in ("native", "s384"):
    o = pscc[st] = {}
    G = {}
    for (i, s), r in T.items():
        if s == st: G.setdefault(r["source"], []).append(r)
    for k, q in G.items():
        if q[0]["label"] == "2": o["iou/" + k] = 100 * sum(int(r["inter"]) for r in q) / sum(int(r["union"]) for r in q)
        else: o["false_mask/" + k] = 100 * float(np.mean([int(r["pred_px"]) for r in q])) / 384 ** 2; o["flagged/" + k] = 100 * float(np.mean([float(r["score"]) > .5 for r in q]))
    for e, a, _ in EDITS:
        if a: o["auc/" + e] = float(roc_auc_score([1] * len(G[e]) + [0] * len(G[a]), [float(r["score"]) for r in G[e] + G[a]]))

rng = np.random.default_rng(0); ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist(); NB = 2000; boot = {}
def groups(ids): return np.unique([M[i]["group"] for i in ids], return_inverse=True)[1]
def weights(g): K = g.max() + 1; return np.bincount(rng.integers(0, K, K), minlength=K)[g].astype(float)
z0 = Z["encoder", 42, "test"]; y = z0["labels"]; g = groups(z0["item_id"]); pr = {(a, s): Z[a, s, "test"]["probs"].argmax(1) for a in ARMS for s in SEEDS}; B = []
for _ in range(NB):
    w = weights(g); B.append(np.mean([f1(y, pr["encoder640", s], w) - f1(y, pr["encoder", s], w) for s in SEEDS]))
boot["macro_f1 640-384"] = ci(B)
m = z0["source"] == "coco_au"; gg = groups(z0["item_id"][m]); h = {a: np.mean([pr[a, s][m] == 0 for s in SEEDS], 0) for a in ARMS}; B = []
for _ in range(NB):
    w = weights(gg); B.append(100 * (w * (h["encoder640"] - h["encoder"])).sum() / w.sum())
boot["acc/coco_au 640-384"] = ci(B)
for e, _, n in EDITS:
    m = Z["encoder", 42, n]["source"] == e; ids = Z["encoder", 42, n]["item_id"][m]; g = groups(ids); B = []
    ps = [np.array([float(T[i, "native"][c]) for i in ids]) for c in ("inter", "union")]
    for _ in range(NB):
        w = weights(g); io = lambda a: np.mean([100 * w @ Z[a, s, n]["inter"][m] / (w @ Z[a, s, n]["union"][m]) for s in SEEDS])
        lo, hi, p = io("encoder"), io("encoder640"), 100 * w @ ps[0] / (w @ ps[1]); B.append((hi - lo, p, lo - p, hi - p))
    B = np.array(B); boot[f"iou/{e}"] = {k: ci(B[:, j]) for j, k in enumerate(("640-384", "pscc_native", "384-pscc_native", "640-pscc_native"))}
Path(sys.argv[4]).write_text(json.dumps({"verified_files": len(Z), "best_epochs": best, "summary": summ, "pscc": pscc, "bootstrap_ci95": boot}, indent=1))
print("verified files", len(Z), best)
for k, v in summ.items(): print(f"{k:32s} 384 {v['encoder'][0]:7.2f}+-{v['encoder'][1]:5.2f} | 640 {v['encoder640'][0]:7.2f}+-{v['encoder640'][1]:5.2f} | {v['diff']:+.2f} {np.round(v['diff_by_seed'], 2).tolist()}")
r1 = lambda o: {k: r1(v) if isinstance(v, dict) else np.round(v, 2).tolist() for k, v in o.items()}
print(json.dumps(r1(boot))); print(json.dumps(r1(pscc)))
