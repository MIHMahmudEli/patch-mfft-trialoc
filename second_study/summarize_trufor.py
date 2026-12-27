"""Summary of trufor_val.csv (validation split). Usage: python summarize_trufor.py DIR

IoU uses the v2 definition: threshold 0.5, pixels pooled over the images of a group. The per-image F1 follows
TruFor's metrics.py, which also accepts an inverted map; IoU does not, so it is the stricter figure.
Edited images that TruFor was trained on ("exact") are reported separately, never merged with unseen ones.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

D = Path(sys.argv[1]); R = list(csv.DictReader(open(D / "trufor_val.csv", encoding="utf-8")))
for r in R:
    for k in ("inter", "union", "gt_px", "pred_px"): r[k] = int(r[k])
    for k in ("score", "f1_best", "f1_fixed"): r[k] = float(r[k])
out = {}; rng = np.random.default_rng(0)
for st in ("native", "s384"):
    S = [r for r in R if r["setting"] == st]; by = defaultdict(list)
    for r in S: by[r["source"]].append(r)
    o = out[st] = {"localization": {}, "detection_auc": {}, "false_mask_area_pct": {}}
    def loc(L):
        i = np.array([r["inter"] for r in L], float); u = np.array([r["union"] for r in L], float); ix = rng.integers(0, len(L), (2000, len(L)))
        ci = np.percentile(100 * i[ix].sum(1) / u[ix].sum(1), [2.5, 97.5])
        return {"n": len(L), "iou_pooled": round(100 * i.sum() / u.sum(), 2), "ci95": ci.round(2).tolist(), "iou_per_image": round(100 * float((i / np.maximum(u, 1)).mean()), 2),
                "f1_best": round(float(np.nanmean([r["f1_best"] for r in L])), 3), "f1_fixed": round(float(np.nanmean([r["f1_fixed"] for r in L])), 3),
                "pred_to_true_area": round(sum(r["pred_px"] for r in L) / sum(r["gt_px"] for r in L), 2)}
    for s in ("casia_tp", "defacto", "sagi_sp"):
        L = by[s]
        if s == "casia_tp":
            for k in ("exact", ""):
                G = [r for r in L if r["seen_in_training"] == k]
                if G: o["localization"][s + (" (in TruFor training lists)" if k else " (not in its lists)")] = loc(G)
        elif L: o["localization"][s] = loc(L)
    for t in sorted({r["tool"].split(":")[0] for r in by["sagi_sp"]}):
        o["localization"]["sagi_sp/" + t] = loc([r for r in by["sagi_sp"] if r["tool"].startswith(t)])
    for e, a in (("casia_tp", "casia_au"), ("defacto", "coco_au"), ("sagi_sp", "coco_au")):
        if by[e] and by[a]:
            y = [1] * len(by[e]) + [0] * len(by[a]); o["detection_auc"][f"{e} vs {a}"] = round(roc_auc_score(y, [r["score"] for r in by[e] + by[a]]), 3)
    for a in ("mfft_real", "places365", "casia_au", "coco_au"):
        if by[a]: o["false_mask_area_pct"][a] = round(100 * float(np.mean([r["pred_px"] for r in by[a]])) / 384 ** 2, 2)
(D / "trufor_summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
