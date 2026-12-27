"""Independent check of the ablation table (tables/results/ablation.tex) from the per-image predictions of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (runs_v2/<job>/test_predictions.npz, results.json, manifest.json; local copies in
results_v2/ are byte-identical), with scikit-learn and SciPy instead of the code that wrote the table.

  accuracy, macro-F1, ECE (15 bins)          from argmax predictions and probabilities
  Delta F1, Delta IoU syn. [95% CI]          ablation minus Base, paired percentile bootstrap, 2,000 resamples (default_rng(0))
  p_Holm                                     exact McNemar test against Base, Holm within the 12 Patch-MFFT comparisons
                                             (10 ablations, Tiny, Large)
  IoU syn., IoU real                         pooled IoU over the 1,079 synthetic and 1,443 real edits
  ms                                         stored latency (NVIDIA T4, batch size 1, FP32)

Also recomputes the ranges over the five Base seeds and the paired intervals of the IoU on real edits used in the text.
Fails on any mismatch with ablation.tex. Writes ablation_table_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.metrics import accuracy_score, f1_score

H = Path(__file__).resolve().parent
V2 = H.parent / "results_v2"
ROWS = [("Patch-MFFT Base", "pmfft_base_s42"), ("\\quad Average", "abl_pool_avg"), ("\\quad Max", "abl_pool_max"), ("\\quad GeM", "abl_pool_gem"),
        ("\\quad Class token", "abl_pool_cls"), ("\\quad 2D DCT bands", "abl_transform_dct"), ("\\quad Haar DWT bands", "abl_transform_dwt"),
        ("\\quad Spatial only (no bands)", "abl_spatial_only"), ("\\quad Without FGA", "abl_no_fga"), ("\\quad $\\lambda = 0.2$", "abl_loss_w0.2"),
        ("\\quad $\\lambda = 2.0$", "abl_loss_w2.0")]
FAMILY = [j for _, j in ROWS[1:]] + ["pmfft_tiny_s42", "pmfft_large_wu_s42"]
SEEDS = ["pmfft_base_s42", "pmfft_base_s123", "pmfft_base_s456", "pmfft_base_s789", "pmfft_base_s999"]
REF = "pmfft_base_s42"


def load(j):
    ti = json.loads((V2 / j / "manifest.json").read_text())["test_items"]
    z = np.load(V2 / j / "test_predictions.npz")
    src = np.array([ti[i]["source"] for i in z["item_index"]])
    return {"y": z["labels"], "P": z["probs"], "p": z["probs"].argmax(1), "I": z["inter"].astype(float), "U": z["union"].astype(float),
            "real": (z["labels"] == 2) & np.isin(src, ["casia_tp", "defacto"]), "syn": (z["labels"] == 2) & np.isin(src, ["synthetic_splice", "synthetic_inpaint"]),
            "R": json.loads((V2 / j / "results.json").read_text()), "idx": z["item_index"]}


Z = {j: load(j) for j in set([j for _, j in ROWS] + FAMILY + SEEDS)}
y = Z[REF]["y"]; n = len(y)
for j, z in Z.items():
    assert (z["y"] == y).all() and (z["idx"] == Z[REF]["idx"]).all(), j
BOOT = np.random.default_rng(0).integers(0, n, size=(2000, n))
f1 = lambda yy, pp: 100 * f1_score(yy, pp, average="macro", labels=[0, 1, 2], zero_division=0)


def iou(z, key, i=None):
    m = z[key] if i is None else z[key][i]
    I, U = (z["I"], z["U"]) if i is None else (z["I"][i], z["U"][i])
    return 100 * I[m].sum() / U[m].sum()


def ece(P, y, bins=15):
    c, ok, e = P.max(1), P.argmax(1) == y, 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        s = (c > lo) & (c <= hi)
        if s.any():
            e += s.mean() * abs(ok[s].mean() - c[s].mean())
    return 100 * e


def mcnemar(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return 1.0 if n10 + n01 == 0 else min(1.0, 2 * binom.cdf(min(n10, n01), n10 + n01, 0.5))


ok_ref = Z[REF]["p"] == y
raw = {j: mcnemar(Z[j]["p"] == y, ok_ref) for j in FAMILY}
holm, run = {}, 0.0
for k, j in enumerate(sorted(raw, key=raw.get)):
    run = max(run, min(1.0, (len(raw) - k) * raw[j])); holm[j] = run

b = Z[REF]
b_f1 = np.array([f1(y[i], b["p"][i]) for i in BOOT]); b_syn = np.array([iou(b, "syn", i) for i in BOOT]); b_real = np.array([iou(b, "real", i) for i in BOOT])
sg = lambda x: f"{x:+.2f}".replace("-", "$-$"); cf = lambda v: "[" + ", ".join(f"{x:.1f}".replace("-", "$-$") for x in v) + "]"
pf = lambda q: "$<$0.001" if q < .001 else f"{q:.3f}"
out, lines = {"rows": {}}, []
for name, j in ROWS:
    z = Z[j]
    r = {"accuracy": 100 * accuracy_score(y, z["p"]), "macro_f1": f1(y, z["p"]), "iou_syn": iou(z, "syn"), "iou_real": iou(z, "real"),
         "ece": ece(z["P"], y), "ms": z["R"]["efficiency"]["latency_ms_bs1_fp32"]}
    if j == REF:
        lines.append(f"{name} & {r['accuracy']:.2f} & {r['macro_f1']:.2f} & ref. & -- & {r['iou_syn']:.2f} & ref. & {r['iou_real']:.2f} & {r['ece']:.1f} & {r['ms']:.1f} \\\\")
    else:
        dF = np.array([f1(y[i], z["p"][i]) for i in BOOT]) - b_f1
        dS = np.array([iou(z, "syn", i) for i in BOOT]) - b_syn
        dR = np.array([iou(z, "real", i) for i in BOOT]) - b_real
        r.update({"d_f1": r["macro_f1"] - f1(y, b["p"]), "d_f1_ci": np.percentile(dF, [2.5, 97.5]).tolist(), "p_holm": holm[j],
                  "d_iou_syn": r["iou_syn"] - iou(b, "syn"), "d_iou_syn_ci": np.percentile(dS, [2.5, 97.5]).tolist(),
                  "d_iou_real": r["iou_real"] - iou(b, "real"), "d_iou_real_ci": np.percentile(dR, [2.5, 97.5]).tolist()})
        lines.append(f"{name} & {r['accuracy']:.2f} & {r['macro_f1']:.2f} & {sg(r['d_f1'])} {cf(r['d_f1_ci'])} & {pf(r['p_holm'])} & {r['iou_syn']:.2f} & "
                     f"{sg(r['d_iou_syn'])} {cf(r['d_iou_syn_ci'])} & {r['iou_real']:.2f} & {r['ece']:.1f} & {r['ms']:.1f} \\\\")
    out["rows"][j] = {k: (float(v) if not isinstance(v, list) else [float(x) for x in v]) for k, v in r.items()}
seed_f1 = [f1(y, Z[j]["p"]) for j in SEEDS]; seed_syn = [iou(Z[j], "syn") for j in SEEDS]
out["base_seed_range"] = {"macro_f1": [min(seed_f1), max(seed_f1)], "iou_syn": [min(seed_syn), max(seed_syn)]}
out["sources"] = {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints"}
(H / "ablation_table_verified.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
tab = (H.parent / "tables/results/ablation.tex").read_text(encoding="utf-8")
missing = [l for l in lines if l not in tab]
print(f"{len(lines) - len(missing)} of {len(lines)} rows of ablation.tex reproduced exactly")
print("Base seeds: macro-F1 %.2f to %.2f, IoU syn. %.2f to %.2f" % (*out["base_seed_range"]["macro_f1"], *out["base_seed_range"]["iou_syn"]))
print("real-edit IoU paired intervals all include zero:", all(v["d_iou_real_ci"][0] <= 0 <= v["d_iou_real_ci"][1] for j, v in out["rows"].items() if j != REF))
if missing:
    print("\n".join(missing)); sys.exit(1)
