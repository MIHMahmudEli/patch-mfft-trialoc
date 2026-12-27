"""Independent check of the triage table (tab:main_results, tables/results/main.tex).

Recomputes every cell from the per-image predictions of the Hub repository MohsinElis/patch-mfft-tampering-checkpoints
(runs_v2/<job>/test_predictions.npz, results.json; local copies in results_v2/ are byte-identical), with scikit-learn and
SciPy instead of the code that wrote the table:

  accuracy, macro-F1          sklearn.metrics on argmax predictions
  95% CI                      percentile bootstrap, 2,000 resamples of the test images (numpy default_rng(0))
  AUC                         mean of the three one-vs-rest sklearn roc_auc_score values
  ECE                         15 equal-width confidence bins, in %
  p_Holm                      exact two-sided McNemar test (binomial) against Patch-MFFT Base, Holm step-down within the
                              12 Patch-MFFT configurations and within the 9 baselines
  parameters, ms / image, images / s   as stored in results.json (measured on an NVIDIA T4, FP32)

Fails if any rendered row differs from tables/results/main.tex. Writes main_table_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

H = Path(__file__).resolve().parent
V2 = H.parent / "results_v2"
ROWS = [("Patch-MFFT Tiny", "pmfft_tiny_s42"), ("Patch-MFFT Base", "pmfft_base_s42"), ("Patch-MFFT Large", "pmfft_large_wu_s42"),
        ("ResNet-18", "bl_resnet18"), ("ResNet-50", "bl_resnet50"), ("EfficientNet-B0", "bl_efficientnet_b0"), ("ViT-B/16", "bl_vit_b16"),
        ("Swin-T", "bl_swin_t"), ("CLIP, fine-tuned", "bl_clip_vitb32"), ("CLIP, frozen", "bl_clip_vitb32_frozen"),
        ("FreqDetect", "bl_freqdetect"), ("SimpleCNN", "bl_simplecnn")]
ABL = ["abl_loss_w0.2", "abl_loss_w2.0", "abl_no_fga", "abl_pool_avg", "abl_pool_cls", "abl_pool_gem", "abl_pool_max",
       "abl_spatial_only", "abl_transform_dct", "abl_transform_dwt"]
REF = "pmfft_base_s42"

Z = {j: np.load(V2 / j / "test_predictions.npz") for j in [j for _, j in ROWS] + ABL}
y = Z[REF]["labels"]; n = len(y)
for j, z in Z.items():
    assert (z["labels"] == y).all() and (z["item_index"] == Z[REF]["item_index"]).all(), j
pred = {j: z["probs"].argmax(1) for j, z in Z.items()}


def ece(P, y, bins=15):
    c, ok, e = P.max(1), P.argmax(1) == y, 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (c > lo) & (c <= hi)
        if s.any():
            e += s.mean() * abs(ok[s].mean() - c[s].mean())
    return 100 * e


def mcnemar_exact(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return 1.0 if n10 + n01 == 0 else min(1.0, 2 * binom.cdf(min(n10, n01), n10 + n01, 0.5))


def holm(p):
    out, run = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, (len(p) - i) * p[k])); out[k] = run
    return out


ok_ref = pred[REF] == y
raw = {j: mcnemar_exact(pred[j] == y, ok_ref) for j in Z if j != REF}
p_holm = {**holm({j: raw[j] for j in ABL + ["pmfft_tiny_s42", "pmfft_large_wu_s42"]}), **holm({j: raw[j] for j in raw if j.startswith("bl_")})}
I = np.random.default_rng(0).integers(0, n, size=(2000, n))
f1 = lambda yy, pp: 100 * f1_score(yy, pp, average="macro", labels=[0, 1, 2], zero_division=0)

out, lines = {}, []
pf = lambda q: "ref." if q is None else ("$<$0.001" if q < .001 else f"{q:.3f}")
for name, j in ROWS:
    p, P = pred[j], Z[j]["probs"]; R = json.loads((V2 / j / "results.json").read_text())
    boot = np.array([[100 * (p[i] == y[i]).mean(), f1(y[i], p[i])] for i in I])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    r = {"job": j, "n_params": R["n_params"], "accuracy": 100 * accuracy_score(y, p), "accuracy_ci": [lo[0], hi[0]],
         "macro_f1": f1(y, p), "macro_f1_ci": [lo[1], hi[1]], "auc_macro": float(np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])),
         "ece_15bins": ece(P, y), "mcnemar_p_holm": p_holm.get(j), "latency_ms_bs1_fp32": R["efficiency"]["latency_ms_bs1_fp32"],
         "throughput_img_s_bs32_fp32": R["efficiency"]["throughput_img_s_bs32_fp32"]}
    assert abs(r["accuracy"] - R["test"]["accuracy"]) < 1e-9 and abs(r["macro_f1"] - R["test"]["macro_f1"]) < 1e-9 and abs(r["ece_15bins"] - R["test"]["ece_15bins"]) < 1e-6, j
    out[name] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
    out[name]["accuracy_ci"] = [float(x) for x in r["accuracy_ci"]]; out[name]["macro_f1_ci"] = [float(x) for x in r["macro_f1_ci"]]
    lines.append(f"{name} & {r['n_params'] / 1e6:.2f} & {r['accuracy']:.2f} [{lo[0]:.1f}, {hi[0]:.1f}] & {r['macro_f1']:.2f} [{lo[1]:.1f}, {hi[1]:.1f}] & "
                 f"{r['auc_macro']:.3f} & {r['ece_15bins']:.1f} & {pf(r['mcnemar_p_holm'])} & {r['latency_ms_bs1_fp32']:.1f} & {r['throughput_img_s_bs32_fp32']:,.0f} \\\\")
(H / "main_table_verified.json").write_text(json.dumps({"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints",
                                                                    "files": "runs_v2/<job>/test_predictions.npz, results.json"}, "n_test": n, "rows": out}, indent=1) + "\n",
                                            encoding="utf-8", newline="\n")
tab = (H.parent / "tables/results/main.tex").read_text(encoding="utf-8")
missing = [l for l in lines if l not in tab]
print(f"{len(lines) - len(missing)} of {len(lines)} rows of main.tex reproduced exactly")
if missing:
    print("\n".join(missing)); sys.exit(1)
