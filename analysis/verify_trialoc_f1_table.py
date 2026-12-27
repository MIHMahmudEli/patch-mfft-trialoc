"""Independent check of the TriaLoc macro-F1 table (tables/results/trialoc_f1.tex) from the per-image predictions of the Hub
repository MohsinElis/patch-mfft-tampering-checkpoints (runs_v3/s3_<arch>_s<seed>/predictions_test*.npz, data_v3/manifest_v3.csv;
local copies in results_v3/ are byte-identical), with scikit-learn for macro-F1.

Per run and condition: macro-F1 on the 8,588 test images; per model mean +- sample SD over seeds 42, 123, 456; Delta = difference
of the means. Also recomputes the two 95% intervals quoted in the text (resampling of source groups, seeds fixed, 2,000 draws,
numpy default_rng(0), as in second_study/compare_v3.py and compare_640_pscc.py). Fails on any mismatch. Writes trialoc_f1_verified.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

H = Path(__file__).resolve().parent; V3 = H.parent / "results_v3"
A = {"TriaLoc-384": "encoder", "TriaLoc + bands": "bands", "TriaLoc-640": "encoder640"}; S = (42, 123, 456)
C = ["test", "test_jpeg_75", "test_jpeg_50", "test_blur_1.0", "test_blur_2.0", "test_rescale_0.5", "test_noise_8.0"]
Z = {(a, s, c): np.load(V3 / "runs" / f"s3_{a}_s{s}" / f"predictions_{c}.npz") for a in A.values() for s in S for c in C}
F = {k: 100 * f1_score(z["labels"], z["probs"].argmax(1), average="macro") for k, z in Z.items()}
mean = lambda a, c: float(np.mean([F[a, s, c] for s in S]))
pm = lambda v: f"{np.mean(v):.1f} $\\pm$ {np.std(v, ddof=1):.1f}"; sg = lambda x: f"{x:+.1f}".replace("-", "$-$")
rows = [f"{n} & " + " & ".join(pm([F[a, s, c] for s in S]) for c in C) + " \\\\" for n, a in A.items()]
rows += ["$\\Delta$ bands & " + " & ".join(sg(mean("bands", c) - mean("encoder", c)) for c in C) + " \\\\",
         "$\\Delta$ input size & " + " & ".join(sg(mean("encoder640", c) - mean("encoder", c)) for c in C) + " \\\\"]
tab = (H.parent / "tables/results/trialoc_f1.tex").read_text(encoding="utf-8")
bad = [r for r in rows if r not in tab]

grp = {r["id"]: r["group"] for r in csv.DictReader(open(V3 / "data_v3" / "manifest_v3.csv", encoding="utf-8"))}
ids = Z["encoder", 42, "test"]["item_id"]; assert all((Z[a, s, "test"]["item_id"] == ids).all() for a in A.values() for s in S)
g = np.unique([grp[i] for i in ids], return_inverse=True)[1]; K = g.max() + 1; y = Z["encoder", 42, "test"]["labels"]
pr = {(a, s): Z[a, s, "test"]["probs"].argmax(1) for a in A.values() for s in S}
ci = {}
for other in ("bands", "encoder640"):
    rng, B = np.random.default_rng(0), []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, K, K), minlength=K)[g].astype(float)
        B.append(np.mean([f1_score(y, pr[other, s], average="macro", sample_weight=w) - f1_score(y, pr["encoder", s], average="macro", sample_weight=w) for s in S]) * 100)
    ci[f"{other}-encoder"] = np.percentile(B, [2.5, 97.5]).tolist()
(H / "trialoc_f1_verified.json").write_text(json.dumps({"macro_f1": {f"{a}_s{s}/{c}": F[a, s, c] for a, s, c in F}, "group_bootstrap_ci95": ci}, indent=1) + "\n",
                                            encoding="utf-8", newline="\n")
print(f"{len(rows) - len(bad)} of {len(rows)} rows of trialoc_f1.tex reproduced exactly (63 prediction files)")
print("95% intervals: " + ", ".join(f"{k} [{v[0]:.2f}, {v[1]:.2f}]" for k, v in ci.items()))
print("per-seed gain of 640:", [round(F["encoder640", s, "test"] - F["encoder", s, "test"], 2) for s in S],
      "| 640 best except noise:", all(mean("encoder640", c) > max(mean("encoder", c), mean("bands", c)) for c in C[:-1]))
if bad:
    print("\n".join(bad)); sys.exit(1)
