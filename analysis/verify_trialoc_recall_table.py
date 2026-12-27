"""Independent check of the TriaLoc recall table (tables/results/trialoc_recall_auth.tex and trialoc_recall_edit.tex) from the
per-image predictions of the Hub repository MohsinElis/patch-mfft-tampering-checkpoints
(runs_v3/s3_<arch>_s<seed>/predictions_{test,extra}.npz; local copies in results_v3/runs/ are byte-identical).

Recall per source: share of its images predicted as their true class (one class per source, asserted); mean +- sample SD over
seeds 42, 123, 456; Delta = difference of the means. Fails on any mismatch. Writes trialoc_recall_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; V3 = H.parent / "results_v3" / "runs"
A = {"TriaLoc-384": "encoder", "TriaLoc + bands": "bands", "TriaLoc-640": "encoder640"}; S = (42, 123, 456)
COLS = {"auth": [("test", "mfft_real"), ("test", "places365"), ("test", "casia_au"), ("test", "coco_au"), ("extra", "openimages_au")],
        "edit": [("test", "casia_tp"), ("test", "defacto"), ("test", "sagi_sp"), ("extra", "sagi_oi_sp"), ("extra", "sagi_hdpainter"), ("extra", "sagi_fr")]}
Z = {(a, s, t): np.load(V3 / f"s3_{a}_s{s}" / f"predictions_{t}.npz") for a in A.values() for s in S for t in ("test", "extra")}


def rec(a, s, t, src):
    z = Z[a, s, t]; m = z["source"] == src; c = np.unique(z["labels"][m]); assert len(c) == 1, src
    return float(100 * (z["probs"][m].argmax(1) == c[0]).mean())


pm = lambda v: f"{np.mean(v):.1f} $\\pm$ {np.std(v, ddof=1):.1f}"; sg = lambda x: f"{x:+.1f}".replace("-", "$-$")
out, bad = {}, []
for fn, cols in COLS.items():
    R = {(a, t, src): [rec(a, s, t, src) for s in S] for a in A.values() for t, src in cols}
    mn = lambda a, t, src: np.mean(R[a, t, src])
    rows = [f"{n} & " + " & ".join(pm(R[a, t, src]) for t, src in cols) + " \\\\" for n, a in A.items()]
    rows += ["$\\Delta$ bands & " + " & ".join(sg(mn("bands", t, src) - mn("encoder", t, src)) for t, src in cols) + " \\\\",
             "$\\Delta$ input size & " + " & ".join(sg(mn("encoder640", t, src) - mn("encoder", t, src)) for t, src in cols) + " \\\\"]
    tab = (H.parent / "tables" / "results" / f"trialoc_recall_{fn}.tex").read_text(encoding="utf-8")
    bad += [r for r in rows if r not in tab]
    out[fn] = {f"{a}/{t}/{src}": v for (a, t, src), v in R.items()}
(H / "trialoc_recall_verified.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print(f"{10 - len(bad)} of 10 rows of trialoc_recall_auth.tex and trialoc_recall_edit.tex reproduced exactly (18 prediction files)")
if bad:
    print("\n".join(bad)); sys.exit(1)
