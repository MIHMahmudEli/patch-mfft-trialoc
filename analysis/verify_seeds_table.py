"""Independent check of the seed table (tables/results/seeds.tex) from the per-image predictions of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (runs_v2/pmfft_{tiny,base,large_wu}_s<seed>/test_predictions.npz and manifest.json;
local copies in results_v2/ are byte-identical), with scikit-learn for macro-F1.

Per run: accuracy, macro-F1, ECE (15 equal-width bins), pooled IoU on real (CASIA, DEFACTO) and synthetic edits; per variant
mean +- sample SD [min, max]. Also checks that all runs share one test split and prints the per-source IoU quoted in the text.
Fails on any mismatch. Writes seeds_table_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

H = Path(__file__).resolve().parent; V2 = H.parent / "results_v2"
V = {"Tiny": [f"pmfft_tiny_s{s}" for s in (42, 123, 456)], "Base": [f"pmfft_base_s{s}" for s in (42, 123, 456, 789, 999)],
     "Large": [f"pmfft_large_wu_s{s}" for s in (42, 123, 456)]}
COLS = ["accuracy", "macro_f1", "ece", "iou_real", "iou_syn", "iou_splice", "iou_inpaint"]


def ece(P, y):
    c, ok = P.max(1), P.argmax(1) == y; e = np.linspace(0, 1, 16); r = 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        s = (c > lo) & (c <= hi)
        if s.any(): r += s.mean() * abs(ok[s].mean() - c[s].mean())
    return 100 * r


tab = (H.parent / "tables/results/seeds.tex").read_text(encoding="utf-8")
out, bad, ref = {}, [], None
for v, js in V.items():
    M = []
    for j in js:
        ti = json.loads((V2 / j / "manifest.json").read_text())["test_items"]; z = np.load(V2 / j / "test_predictions.npz")
        ref = z["item_index"] if ref is None else ref; assert (z["item_index"] == ref).all(), j
        src = np.array([ti[i]["source"] for i in z["item_index"]]); y, P = z["labels"], z["probs"]; p = P.argmax(1); I, U = z["inter"].astype(float), z["union"].astype(float)
        iou = lambda ss: 100 * I[(y == 2) & np.isin(src, ss)].sum() / U[(y == 2) & np.isin(src, ss)].sum()
        M.append([100 * (p == y).mean(), 100 * f1_score(y, p, average="macro"), ece(P, y), iou(["casia_tp", "defacto"]), iou(["synthetic_splice", "synthetic_inpaint"]),
                  iou(["synthetic_splice"]), iou(["synthetic_inpaint"])])
    M = np.array(M)
    out[v] = {j: dict(zip(COLS, map(float, m))) for j, m in zip(js, M)}
    row = f"{v} & {len(js)} & " + " & ".join(f"{M[:, k].mean():.1f} $\\pm$ {M[:, k].std(ddof=1):.1f} [{M[:, k].min():.1f}, {M[:, k].max():.1f}]" for k in range(5))
    if row not in tab: bad.append(row)
(H / "seeds_table_verified.json").write_text(json.dumps({"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints"}, "runs": out}, indent=1) + "\n",
                                             encoding="utf-8", newline="\n")
col = lambda v, k: [r[k] for r in out[v].values()]
allr = lambda k: [x for v in V for x in col(v, k)]
print(f"{3 - len(bad)} of 3 rows of seeds.tex reproduced exactly; all 11 runs share one test split")
print("max Large macro-F1 %.2f < min Base %.2f; Large splice IoU %.2f-%.2f; inpainting IoU (all runs) %.2f-%.2f; real-edit IoU (all runs) %.2f-%.2f" % (
    max(col("Large", "macro_f1")), min(col("Base", "macro_f1")), min(col("Large", "iou_splice")), max(col("Large", "iou_splice")),
    min(allr("iou_inpaint")), max(allr("iou_inpaint")), min(allr("iou_real")), max(allr("iou_real"))))
if bad:
    print("\n".join(bad)); sys.exit(1)
