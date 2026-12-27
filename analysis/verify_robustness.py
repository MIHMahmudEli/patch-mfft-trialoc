"""Independent check of the robustness figure (Fig. robustness) and supplementary Table S1 (tables/results/robustness.tex), from the
evaluation results stored with each run in the Hub repository MohsinElis/patch-mfft-tampering-checkpoints
(runs_v2/<job>/results.json, keys test and robustness; local copies in results_v2/ are identical). Per-image predictions of the
degraded test sets were not stored, so macro-F1 and accuracy are recomputed from the stored confusion matrices (8,477 images per
condition), while IoU and ECE are the stored values. Fails on any mismatch. Writes robustness_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; P = H.parent
V = {"Tiny": "pmfft_tiny_s42", "Base": "pmfft_base_s42", "Large": "pmfft_large_wu_s42"}
DG = [None, "jpeg_90", "jpeg_75", "jpeg_50", "blur_1.0", "blur_2.0", "rescale_0.5"]
K = ("macro_f1", "iou_pooled_class2", "ece_15bins")
tab = (P / "tables/results/robustness.tex").read_text(encoding="utf-8")


def mf1(c):
    c = np.asarray(c, float); return 100 * float(np.mean(2 * np.diag(c) / (c.sum(0) + c.sum(1))))


out, bad = {}, []
for v, j in V.items():
    R = json.loads((P / "results_v2" / j / "results.json").read_text())
    out[v] = {"job": j}
    for d in DG:
        o = R["test"] if d is None else R["robustness"][d]; c = np.array(o["confusion_matrix"])
        assert c.sum() == 8477 and abs(mf1(c) - o["macro_f1"]) < 1e-9 and abs(100 * np.trace(c) / c.sum() - o["accuracy"]) < 1e-9, (v, d)
        out[v][d or "clean"] = {k: o[k] for k in K}
    for k in K:
        row = " & ".join(f"{out[v][d or 'clean'][k]:.1f}" for d in DG)
        if row not in tab: bad.append((v, k, row))
(H / "robustness_verified.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
g = lambda v, d, k: out[v][d][k]
print("macro-F1 and accuracy recomputed from 21 stored confusion matrices; 9 rows of robustness.tex", "reproduced" if not bad else f"differ: {bad}")
print("JPEG 90 macro-F1 drop: " + ", ".join(f"{v} {g(v, 'clean', 'macro_f1') - g(v, 'jpeg_90', 'macro_f1'):.2f}" for v in V))
print("JPEG 90 IoU change: " + ", ".join(f"{v} {g(v, 'jpeg_90', 'iou_pooled_class2') - g(v, 'clean', 'iou_pooled_class2'):+.2f}" for v in V))
print("blur/rescale: macro-F1 %.2f-%.2f, IoU <= %.2f, ECE <= %.2f" % (
    min(g(v, d, "macro_f1") for v in V for d in DG[4:]), max(g(v, d, "macro_f1") for v in V for d in DG[4:]),
    max(g(v, d, "iou_pooled_class2") for v in V for d in DG[4:]), max(g(v, d, "ece_15bins") for v in V for d in DG[1:])))
if bad: sys.exit(1)
