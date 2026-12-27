"""95% bootstrap intervals (2,000 resamples of source groups, trained models fixed) for the pooled IoU of TriaLoc minus a published
localizer at full size, per edited-area bin. Writes area_ci.json. Exploratory: intervals are not corrected for the number of bins."""
import csv, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; V3 = H.parent / "results_v3"; D = V3 / "data_v3"; SEEDS = (42, 123, 456)
BINS = {"<1": (0, .01), "1-5": (.01, .05), "5-15": (.05, .15), ">=15": (.15, 1.01)}
M = {r["id"]: r["group"] for r in csv.DictReader(open(D / "manifest_v3.csv", encoding="utf-8"))}
L = {}
for n, fs in {"TruFor": ["trufor/trufor_test_extra.csv"], "PSCC-Net": ["pscc/pscc_test.csv", "pscc/pscc_extra.csv"]}.items():
    L[n] = {r["id"]: (float(r["inter"]), float(r["union"])) for f in fs for r in csv.DictReader(open(D / f, encoding="utf-8")) if r["setting"] == "native"}
rng = np.random.default_rng(0); out = {}
for e, t in (("sagi_sp", "test"), ("defacto", "test"), ("casia_tp", "test"), ("sagi_oi_sp", "extra")):
    Z = {}
    for a in ("encoder", "encoder640"):
        for s in SEEDS:
            z = np.load(V3 / "runs" / f"s3_{a}_s{s}" / f"predictions_{t}.npz"); m = z["source"] == e
            Z[a, s] = {i: (x, u, ar) for i, x, u, ar in zip(z["item_id"][m], z["inter"][m].astype(float), z["union"][m].astype(float), z["mask_area"][m])}
    for b, (lo, hi) in list(BINS.items()) + [("all", (0, 1.01))]:
        ids = [i for i, v in Z["encoder", 42].items() if lo <= v[2] < hi]; g = np.unique([M[i] for i in ids], return_inverse=True)[1]; K = g.max() + 1
        W = np.stack([np.bincount(rng.integers(0, K, K), minlength=K)[g] for _ in range(2000)] + [np.ones(len(ids))]).astype(float)
        io = lambda q: 100 * (W @ np.array([q[i][0] for i in ids])) / (W @ np.array([q[i][1] for i in ids]))
        r = {a: np.mean([io(Z[a, s]) for s in SEEDS], 0) for a in ("encoder", "encoder640")}; o = out[f"{e}/{b}"] = {"n": len(ids), "groups": int(K)}
        for a in r:
            for q in L:
                d = r[a] - io(L[q]); o[f"{a}-{q}"] = [float(d[-1])] + np.percentile(d[:-1], [2.5, 97.5]).tolist()
(H / "area_ci.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, v["n"], v["groups"], {q: np.round(x, 1).tolist() for q, x in v.items() if "-" in q})
