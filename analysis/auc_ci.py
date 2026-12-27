"""95% bootstrap intervals (2,000 resamples, seed 0) for AUC differences. First study: resampled images, seed 42. Second study: resampled
source groups, trained models fixed, AUC averaged over three seeds, against the localizers at full size. Writes auc_ci.json."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; V2, V3 = H.parent / "results_v2", H.parent / "results_v3"; D = V3 / "data_v3"; rng = np.random.default_rng(0); B = 2000; out = {}
def wauc(pos, s, W):
    """AUC for each row of integer weights W, ties count one half."""
    u, k = np.unique(s, return_inverse=True); r = []
    for w in W:
        p, n = np.bincount(k, w * pos, len(u)), np.bincount(k, w * ~pos, len(u)); r.append((p * (np.cumsum(n) - n / 2)).sum() / (p.sum() * n.sum()))
    return np.array(r)
ci = lambda d: [float(d[-1])] + np.percentile(d[:-1], [2.5, 97.5]).tolist()
L = lambda j: np.load(V2 / j / "test_predictions.npz")
y = L("pmfft_base_s42")["labels"]; W = np.vstack([rng.multinomial(len(y), np.full(len(y), 1 / len(y)), B), np.ones(len(y), int)])
P = {j: L(j)["probs"].astype(float) for j in ("pmfft_base_s42", "bl_swin_t")}; assert (L("bl_swin_t")["labels"] == y).all()
A = {j: [wauc(y == k, p[:, k], W) for k in range(3)] for j, p in P.items()}
for j, p in P.items(): assert abs(A[j][2][-1] - roc_auc_score(y == 2, p[:, 2])) < 1e-9
out["swin-base macro"] = ci(np.mean(A["bl_swin_t"], 0) - np.mean(A["pmfft_base_s42"], 0)); out["swin-base edited"] = ci(A["bl_swin_t"][2] - A["pmfft_base_s42"][2])
M = {r["id"]: r["group"] for r in csv.DictReader(open(D / "manifest_v3.csv", encoding="utf-8"))}
Q = {n: {r["id"]: float(r["score"]) for f in fs for r in csv.DictReader(open(D / f, encoding="utf-8")) if r["setting"] == "native"} for n, fs in
     {"TruFor": ["trufor/trufor_test_extra.csv"], "PSCC-Net": ["pscc/pscc_test.csv", "pscc/pscc_extra.csv"]}.items()}
for e, u, t in (("sagi_sp", "coco_au", "test"), ("defacto", "coco_au", "test"), ("casia_tp", "casia_au", "test"), ("sagi_oi_sp", "openimages_au", "extra")):
    R = {}
    for a in ("encoder", "encoder640"):
        for s in (42, 123, 456):
            z = np.load(V3 / "runs" / f"s3_{a}_s{s}" / f"predictions_{t}.npz"); m = np.isin(z["source"], [e, u]); ids, pos = z["item_id"][m], z["source"][m] == e
            if (a, s) == ("encoder", 42):
                ref = ids; g = np.unique([M[i] for i in ids], return_inverse=True)[1]; K = g.max() + 1; W = np.vstack([rng.multinomial(K, np.full(K, 1 / K), B), np.ones(K, int)])[:, g]
            assert (ids == ref).all(); R.setdefault(a, []).append(wauc(pos, z["probs"][m, 2].astype(float), W))
    for n in Q:
        q = wauc(pos, np.array([Q[n][i] for i in ref]), W)
        for a in R: out[f"{e} {a}-{n}"] = ci(np.mean(R[a], 0) - q)
    out[f"{e} 640-384"] = ci(np.mean(R["encoder640"], 0) - np.mean(R["encoder"], 0))
(H / "auc_ci.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, np.round(v, 3).tolist())
