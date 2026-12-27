"""Independent check of the flow diagram (Fig. sankey) from the per-image predictions of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (runs_v3/s3_encoder{,640}_s{42,123,456}/predictions_test.npz; local copies in
results_v3/runs/ are byte-identical).

Per model: images per source and predicted class for each seed; flow width = mean count over seeds; percentage = mean over seeds
of the per-seed share. Checks sankey.json, and that every label (shares of misclassified flows of at least 10%) and every class
total printed in the two panels occurs in the panel PDF. Fails on any mismatch.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; P = H.parent
NODES = ["mfft_real", "places365", "casia_au", "coco_au", "stable_diffusion", "dalle3", "midjourney", "casia_tp", "defacto", "sagi_sp"]
TRUE = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
SJ = json.loads((H / "sankey.json").read_text()); bad = []
for k, a in (("384", "encoder"), ("640", "encoder640")):
    per = []
    for s in (42, 123, 456):
        z = np.load(P / "results_v3" / "runs" / f"s3_{a}_s{s}" / "predictions_test.npz"); pr = z["probs"].argmax(1); src = z["source"]
        assert all(set(z["labels"][src == nd].tolist()) == {TRUE[i]} for i, nd in enumerate(NODES))
        per.append(np.array([[np.sum((src == nd) & (pr == c)) for c in range(3)] for nd in NODES], float))
    per = np.array(per); n = per[0].sum(1); pct = (100 * per / n[None, :, None]).mean(0); cnt = per.mean(0)
    if not (np.allclose(cnt.round(2), SJ[k]["mean_count"]) and np.allclose(pct.round(3), SJ[k]["pct_mean"]) and n.tolist() == SJ[k]["n"]): bad.append(f"{k}: sankey.json")
    shown = [f"{pct[i, c]:.1f}%" for i in range(10) for c in range(3) if c != TRUE[i] and pct[i, c] >= 10] + [f"{x:,.0f}" for x in cnt.sum(0)]
    if shutil.which("pdftotext"):  # poppler; without it only sankey.json is checked
        txt = subprocess.run(["pdftotext", str(P / "figures" / "results" / f"sankey_{k}.pdf"), "-"], capture_output=True, text=True).stdout
        bad += [f"{k}: {x}" for x in shown if x not in txt]
    else:
        print("pdftotext not found: panel text not checked")
    print(f"TriaLoc-{k}: totals {[f'{x:,.0f}' for x in cnt.sum(0)]}, labels {shown[:-3]}, max share to generated (other sources) "
          f"{max(pct[i, 1] for i in range(10) if TRUE[i] != 1):.2f}%")
print("sankey.json and both panels reproduced" if not bad else f"mismatch: {bad}")
if bad: sys.exit(1)
