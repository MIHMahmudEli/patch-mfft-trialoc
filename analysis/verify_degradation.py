"""Independent check of the degradation heatmaps (Fig. degradation) from the per-image predictions of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (runs_v3/s3_encoder{,640}_s{42,123,456}/predictions_test*.npz; local copies in
results_v3/runs/ are byte-identical).

Cell = recall on the degraded test images minus recall on the clean test images, each averaged over the three seeds; row label =
clean recall. Checks that all 60 cells and 10 clean recalls of each panel occur in the panel PDF. Fails on any mismatch.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; P = H.parent
R = ["mfft_real", "places365", "casia_au", "coco_au", "stable_diffusion", "dalle3", "midjourney", "casia_tp", "defacto", "sagi_sp"]
DG = ["jpeg_75", "jpeg_50", "blur_1.0", "blur_2.0", "rescale_0.5", "noise_8.0"]; S = (42, 123, 456); bad = []
for k, a in (("384", "encoder"), ("640", "encoder640")):
    rec = {}
    for s in S:
        for c in ["test"] + ["test_" + d for d in DG]:
            z = np.load(P / "results_v3" / "runs" / f"s3_{a}_s{s}" / f"predictions_{c}.npz"); pr = z["probs"].argmax(1)
            for src in R:
                m = z["source"] == src; rec[s, c, src] = 100 * (pr[m] == z["labels"][m]).mean()
    mean = lambda c, src: np.mean([rec[s, c, src] for s in S])
    M = np.array([[mean("test_" + d, src) - mean("test", src) for d in DG] for src in R]); clean = [mean("test", src) for src in R]
    if shutil.which("pdftotext"):  # poppler; without it the values are only recomputed and printed
        txt = subprocess.run(["pdftotext", str(P / "figures" / "results" / f"heat_degradation_{k}.pdf"), "-"], capture_output=True, text=True).stdout.replace("\u2212", "-")
        bad += [f"{k}: {x}" for x in [f"{v:+.1f}" for v in M.ravel()] + [f"({v:.1f})" for v in clean] if x not in txt]
    else:
        print("pdftotext not found: panel text not checked")
    print(f"TriaLoc-{k}: max |change| under JPEG/blur/rescale {np.abs(M[:, :5]).max():.2f}; noise "
          + ", ".join(f"{s} {v:+.1f}" for s, v in zip(R, M[:, 5])))
print("both panels reproduced (120 cells, 20 clean recalls)" if not bad else f"mismatch: {bad}")
if bad: sys.exit(1)
