"""Independent check of the reliability diagrams (Fig. calibration) and the calibration statements, from the per-image
predictions of the Hub repository MohsinElis/patch-mfft-tampering-checkpoints (runs_v2/<job>/test_predictions.npz and
runs_v3/s3_<arch>_s<seed>/predictions_test.npz; local copies in results_v2/ and results_v3/runs/ are byte-identical).

ECE: 15 equal-width confidence bins (lo, hi], weighted |accuracy - mean confidence|. Direction: accuracy minus mean
confidence over all test images (> 0: underconfident). Fails if a plotted point or ECE differs from figure_data.json.
Writes calibration_verified.json.
"""
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; P = H.parent
F = json.loads((H / "figure_data.json").read_text())
ARCH = {"TriaLoc-384": "encoder", "TriaLoc + bands": "bands", "TriaLoc-640": "encoder640"}
SEEDS = {"Tiny": ["pmfft_tiny_s42", "pmfft_tiny_s123", "pmfft_tiny_s456"], "Base": [f"pmfft_base_s{s}" for s in (42, 123, 456, 789, 999)],
         "Large": [f"pmfft_large_wu_s{s}" for s in (42, 123, 456)]}


def rel(Pr, y):
    c, ok = Pr.max(1), Pr.argmax(1) == y; e = np.linspace(0, 1, 16); pts, ece = [], 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        s = (c > lo) & (c <= hi)
        if s.any():
            pts.append([float(c[s].mean()), float(ok[s].mean()), int(s.sum())]); ece += s.mean() * abs(ok[s].mean() - c[s].mean())
    return pts, 100 * float(ece), 100 * float(ok.mean() - c.mean())


out = {"first": {}, "second": {}, "seed_ece": {}}
for n, o in F["first"].items():
    z = np.load(P / "results_v2" / o["job"] / "test_predictions.npz"); pts, e, g = rel(z["probs"], z["labels"])
    assert np.allclose(pts, o["reliability"]) and abs(e - o["ece"]) < 1e-9, n
    out["first"][n] = {"job": o["job"], "ece": e, "acc_minus_conf": g}
for n, o in F["second"].items():
    zs = [np.load(P / "results_v3" / "runs" / f"s3_{ARCH[n]}_s{s}" / "predictions_test.npz") for s in (42, 123, 456)]
    es = [rel(z["probs"], z["labels"])[1] for z in zs]
    pts = rel(np.concatenate([z["probs"] for z in zs]), np.concatenate([z["labels"] for z in zs]))[0]
    assert np.allclose(pts, o["reliability"]) and np.allclose([np.mean(es), np.std(es, ddof=1)], o["ece"]), n
    out["second"][n] = {"ece_seeds": es, "ece_mean_sd": [float(np.mean(es)), float(np.std(es, ddof=1))]}
for v, js in SEEDS.items():
    out["seed_ece"][v] = {j: rel(*(lambda z: (z["probs"], z["labels"]))(np.load(P / "results_v2" / j / "test_predictions.npz")))[1] for j in js}
(H / "calibration_verified.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
f = out["first"]
print("all plotted reliability points and ECE values reproduced (12 + 3 models)")
print("ECE range %.2f-%.2f; at or below 2.2%%: %s" % (min(x["ece"] for x in f.values()), max(x["ece"] for x in f.values()), [n for n, x in f.items() if round(x["ece"], 1) <= 2.2]))
print("underconfident (acc - conf > 1 pt):", [n for n, x in f.items() if x["acc_minus_conf"] > 1], "| overconfident (< -1 pt):", [n for n, x in f.items() if x["acc_minus_conf"] < -1])
print("TriaLoc ECE:", {n: round(x["ece_mean_sd"][0], 2) for n, x in out["second"].items()})
print("seed ECE:", {v: [round(e, 2) for e in d.values()] for v, d in out["seed_ece"].items()})
