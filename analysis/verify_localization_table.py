"""Independent check of the localization table (tables/results/localization.tex) from the per-image predictions of the Hub
repository MohsinElis/patch-mfft-tampering-checkpoints (runs_v2/<job>/test_predictions.npz and manifest.json; local copies
in results_v2/ are byte-identical).

  pooled IoU          100 * sum(intersection) / sum(union) over all truly edited images of a group (any predicted class)
  95% CI              percentile bootstrap, 2,000 resamples of all test images (numpy default_rng(0))
  predicted / true    (union + intersection - true area) summed over real edits, divided by the summed true area (384 x 384)
  paired differences  Base minus Tiny and Base minus Large on synthetic edits, same resamples

Fails if a rendered row differs from localization.tex. Writes localization_table_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
V2 = H.parent / "results_v2"
V = {"Tiny": "pmfft_tiny_s42", "Base": "pmfft_base_s42", "Large": "pmfft_large_wu_s42"}
REAL, SYN = ["casia_tp", "defacto"], ["synthetic_splice", "synthetic_inpaint"]
Z = {}
for v, j in V.items():
    ti = json.loads((V2 / j / "manifest.json").read_text())["test_items"]
    z = np.load(V2 / j / "test_predictions.npz")
    Z[v] = {"src": np.array([ti[i]["source"] for i in z["item_index"]]), "y": z["labels"], "I": z["inter"].astype(float),
            "U": z["union"].astype(float), "A": z["mask_area"].astype(float)}
n = len(Z["Base"]["y"])
BOOT = np.random.default_rng(0).integers(0, n, size=(2000, n))


def mask(z, srcs):
    return (z["y"] == 2) & np.isin(z["src"], srcs)


def iou(z, m, idx=None):
    if idx is None:
        return 100 * z["I"][m].sum() / z["U"][m].sum()
    mm = m[idx]
    return 100 * z["I"][idx][mm].sum() / z["U"][idx][mm].sum()


out, lines = {}, []
for v, z in Z.items():
    g = {k: mask(z, s) for k, s in (("casia", ["casia_tp"]), ("defacto", ["defacto"]), ("real", REAL), ("splice", ["synthetic_splice"]),
                                    ("inpaint", ["synthetic_inpaint"]), ("syn", SYN), ("all", REAL + SYN))}
    ci = {k: np.percentile([iou(z, g[k], i) for i in BOOT], [2.5, 97.5]).tolist() for k in ("real", "syn")}
    r = g["real"]; gt = z["A"][r] * 384 * 384
    ratio = float((z["U"][r] + z["I"][r] - gt).sum() / gt.sum())
    val = {k: float(iou(z, m)) for k, m in g.items()}
    out[v] = {"job": V[v], "iou_pooled": val, "ci95": ci, "pred_to_true_area_real": ratio, "n": {k: int(m.sum()) for k, m in g.items()}}
    lines.append(f"{v} & {val['casia']:.1f} & {val['defacto']:.1f} & {val['real']:.2f} [{ci['real'][0]:.1f}, {ci['real'][1]:.1f}] & {val['splice']:.1f} & "
                 f"{val['inpaint']:.1f} & {val['syn']:.2f} [{ci['syn'][0]:.1f}, {ci['syn'][1]:.1f}] & {val['all']:.2f} & {ratio:.1f} \\\\")
zb = Z["Base"]; m = mask(zb, SYN)
for v in ("Tiny", "Large"):
    zo = Z[v]
    d = [iou(zb, m, i) - iou(zo, m, i) for i in BOOT]
    out[f"Base-{v}_synthetic"] = {"diff": float(iou(zb, m) - iou(zo, m)), "ci95": np.percentile(d, [2.5, 97.5]).tolist()}
(H / "localization_table_verified.json").write_text(json.dumps({"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints"}, "rows": out}, indent=1) + "\n",
                                                    encoding="utf-8", newline="\n")
tab = (H.parent / "tables/results/localization.tex").read_text(encoding="utf-8")
missing = [l for l in lines if l not in tab]
print(f"{len(lines) - len(missing)} of {len(lines)} rows of localization.tex reproduced exactly;",
      ", ".join(f"Base-{v} synthetic {out[f'Base-{v}_synthetic']['diff']:.2f} [{out[f'Base-{v}_synthetic']['ci95'][0]:.2f}, {out[f'Base-{v}_synthetic']['ci95'][1]:.2f}]" for v in ("Tiny", "Large")))
if missing:
    print("\n".join(missing)); sys.exit(1)
