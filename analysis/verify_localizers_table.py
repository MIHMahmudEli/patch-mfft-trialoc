"""Independent check of the localizer table (tables/results/localizers.tex) from stored per-image data of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (local copies in results_v3/ are byte-identical):
  TriaLoc   runs_v3/s3_{encoder,bands,encoder640}_s{42,123,456}/predictions_{test,extra}.npz
  TruFor    data_v3/trufor/trufor_test_extra.csv     PSCC-Net  data_v3/pscc/pscc_{test,extra}.csv
All masks on the 384 x 384 grid, threshold 0.5. Pooled IoU = summed intersection / summed union over the edited images of a
source; AUC = image-level score (TriaLoc: edited-class probability) of edited against unedited images; TriaLoc mean +- sample SD
over seeds. Also prints the false-positive areas and the CASIA training overlap of TruFor quoted in the text.
Fails on any mismatch. (The full comparison, including bootstrap intervals, is rerun by second_study/compare_v3.py and
second_study/compare_640_pscc.py.)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent; V3 = H.parent / "results_v3"
A = ["encoder", "bands", "encoder640"]; S = (42, 123, 456)
E = [("SAGI-D", "sagi_sp", "test", 1145), ("DEFACTO", "defacto", "test", 1153), ("CASIA tampered$^{a}$", "casia_tp", "test", 298),
     ("SAGI-D, OpenImages", "sagi_oi_sp", "extra", 1500), ("SAGI-D, HD-Painter", "sagi_hdpainter", "extra", 637), ("SAGI-D, regenerated$^{b}$", "sagi_fr", "extra", 1500)]
AU = {"sagi_sp": "coco_au", "defacto": "coco_au", "casia_tp": "casia_au", "sagi_oi_sp": "openimages_au"}
Z = {(a, s, t): np.load(V3 / "runs" / f"s3_{a}_s{s}" / f"predictions_{t}.npz") for a in A for s in S for t in ("test", "extra")}
rd = lambda f: list(csv.DictReader(open(V3 / "data_v3" / f, encoding="utf-8")))
TF, PS = rd("trufor/trufor_test_extra.csv"), rd("pscc/pscc_test.csv") + rd("pscc/pscc_extra.csv")
sel = lambda rows, srcs, st: [x for x in rows if x["source"] in srcs and x["setting"] == st]
pm = lambda v, d=1: f"{np.mean(v):.{d}f} $\\pm$ {np.std(v, ddof=1):.{d}f}"
rows = []
for n, e, t, k in E:
    tri = [pm([100 * Z[a, s, t]["inter"][Z[a, s, t]["source"] == e].sum() / Z[a, s, t]["union"][Z[a, s, t]["source"] == e].sum() for s in S]) for a in A]
    ext = []
    for R in (TF, PS):
        for st in ("native", "s384"):
            r = sel(R, [e], st); assert len(r) == k, (e, st); ext.append(f"{100 * sum(float(x['inter']) for x in r) / sum(float(x['union']) for x in r):.1f}")
    rows.append(f"{n} & {k:,} & " + " & ".join(tri + ext) + " \\\\")
for n, e, t, k in E[:4]:
    tri = []
    for a in A:
        v = []
        for s in S:
            z = Z[a, s, t]; m = np.isin(z["source"], [e, AU[e]]); v.append(roc_auc_score(z["source"][m] == e, z["probs"][m, 2]))
        tri.append(pm(v, 2))
    ext = [f"{roc_auc_score([x['source'] == e for x in sel(R, [e, AU[e]], st)], [float(x['score']) for x in sel(R, [e, AU[e]], st)]):.2f}" for R in (TF, PS) for st in ("native", "s384")]
    rows.append(f"{n} & {k:,} & " + " & ".join(tri + ext) + " \\\\")
tab = (H.parent / "tables/results/localizers.tex").read_text(encoding="utf-8")
bad = [r for r in rows if r not in tab]
print(f"{len(rows) - len(bad)} of {len(rows)} rows of localizers.tex reproduced exactly")
fm = lambda R, src: 100 * np.mean([int(x["pred_px"]) for x in sel(R, [src], "native")]) / 384 ** 2
au = ["mfft_real", "places365", "casia_au", "coco_au"]
tri_fm = lambda src, t: np.mean([100 * ((z := Z["encoder", s, t])["union"][z["source"] == src] - z["mask_area"][z["source"] == src] * 384 ** 2 + z["inter"][z["source"] == src]).mean() / 384 ** 2 for s in S])
print("false-positive area, test authentic sources (max): TriaLoc-384 %.2f%%, PSCC-Net %.2f%%, TruFor %.2f%% | OpenImages: PSCC-Net %.2f%%, TriaLoc-384 %.2f%%" % (
    max(tri_fm(s, "test") for s in au), max(fm(PS, s) for s in au), max(fm(TF, s) for s in au), fm(PS, "openimages_au"), tri_fm("openimages_au", "extra")))
c = sel(TF, ["casia_tp"], "native"); u = [x for x in c if not x["seen_in_training"]]
print(f"CASIA tampered in TruFor training lists: {len(c) - len(u)} of {len(c)}; IoU on the other {len(u)}: {100 * sum(float(x['inter']) for x in u) / sum(float(x['union']) for x in u):.1f}%")
if bad:
    print("\n".join(bad)); sys.exit(1)
