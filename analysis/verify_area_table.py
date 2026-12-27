"""Independent check of the edited-area table (tables/results/area.tex) from the per-image predictions of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (runs_v2/<job>/test_predictions.npz and manifest.json; local copies in results_v2/
are byte-identical).

Area: mask_area = share of truly edited pixels in the 384 x 384 mask. Bins [0, 1), [1, 5), [5, 15), [15, 100] %; empty bins are
not shown. Recall: share predicted as edited; pooled IoU: 100 * sum(intersection) / sum(union). Fails on any mismatch with
area.tex. Writes area_table_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
V2 = H.parent / "results_v2"
Q = {"Average": "abl_pool_avg", "SMG (mean $\\Vert$ max)": "pmfft_base_s42", "Max": "abl_pool_max"}
BINS = [(0, .01), (.01, .05), (.05, .15), (.15, 1.01)]
GROUPS = {"real": ["casia_tp", "defacto"], "synthetic": ["synthetic_splice", "synthetic_inpaint"]}
out, lines = {}, []
for name, j in Q.items():
    ti = json.loads((V2 / j / "manifest.json").read_text())["test_items"]
    z = np.load(V2 / j / "test_predictions.npz")
    src = np.array([ti[i]["source"] for i in z["item_index"]]); y, p, a = z["labels"], z["probs"].argmax(1), z["mask_area"]
    I, U = z["inter"].astype(float), z["union"].astype(float)
    cells, rec = [], []
    for g, s in GROUPS.items():
        for lo, hi in BINS:
            m = (y == 2) & np.isin(src, s) & (a >= lo) & (a < hi)
            if not m.any():
                continue
            r, iou = 100 * (p[m] == 2).mean(), 100 * I[m].sum() / U[m].sum()
            rec.append({"group": g, "bin_pct": [100 * lo, 100 * hi], "n": int(m.sum()), "n_defacto": int((m & (src == "defacto")).sum()), "recall": float(r), "iou_pooled": float(iou)})
            cells += [f"{r:.1f}", f"{iou:.1f}"]
    out[name] = {"job": j, "bins": rec}
    lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
(H / "area_table_verified.json").write_text(json.dumps({"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints"}, "rows": out}, indent=1) + "\n",
                                            encoding="utf-8", newline="\n")
tab = (H.parent / "tables/results/area.tex").read_text(encoding="utf-8")
missing = [l for l in lines if l not in tab]
print(f"{len(lines) - len(missing)} of {len(lines)} rows of area.tex reproduced exactly")
if missing:
    print("\n".join(missing)); sys.exit(1)
