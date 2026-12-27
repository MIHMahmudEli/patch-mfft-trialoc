"""Quantities shown in the figures of the Results section, computed only from the per-image files pulled from the
Hugging Face repository (hashes checked by analysis/pull_results.py). Writes figure_data.json. No plotting here.

ROC: first study one-vs-rest from the class probabilities; second study edited vs. unedited originals from the
probability of the edited class (TriaLoc) or the image-level score (TruFor, PSCC-Net, full size).
"""
import csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

H = Path(__file__).resolve().parent; V2, V3 = H.parent / "results_v2", H.parent / "results_v3"; D = V3 / "data_v3"
A = {"pmfft_tiny_s42": "Patch-MFFT Tiny", "pmfft_base_s42": "Patch-MFFT Base", "pmfft_large_wu_s42": "Patch-MFFT Large",
     "bl_resnet18": "ResNet-18", "bl_resnet50": "ResNet-50", "bl_efficientnet_b0": "EfficientNet-B0", "bl_vit_b16": "ViT-B/16", "bl_swin_t": "Swin-T",
     "bl_clip_vitb32": "CLIP, fine-tuned", "bl_clip_vitb32_frozen": "CLIP, frozen", "bl_freqdetect": "FreqDetect", "bl_simplecnn": "SimpleCNN"}
ARMS, SEEDS = {"encoder": "TriaLoc-384", "bands": "TriaLoc + bands", "encoder640": "TriaLoc-640"}, (42, 123, 456)
DEG = ["jpeg_75", "jpeg_50", "blur_1.0", "blur_2.0", "rescale_0.5", "noise_8.0"]
GRID = np.linspace(0, 1, 201); BINS = [(0, .01), (.01, .05), (.05, .15), (.15, 1.01)]
ms = lambda v: [float(np.mean(v)), float(np.std(v, ddof=1))]

def cm(y, p): return np.bincount(3 * y.astype(int) + p, minlength=9).reshape(3, 3)
def mf1(c): return 100 * float(np.mean(2 * np.diag(c) / (c.sum(0) + c.sum(1))))
def curve(t, s):
    f, r, _ = roc_curve(t, s); return np.interp(GRID, f, r)
def reliability(P, y):
    c, ok = P.max(1), P.argmax(1) == y; e = np.linspace(0, 1, 16); out, ece = [], 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        s = (c > lo) & (c <= hi)
        if s.any(): out.append([float(c[s].mean()), float(ok[s].mean()), int(s.sum())]); ece += s.mean() * abs(ok[s].mean() - c[s].mean())
    return out, 100 * float(ece)

O = {"first": {}, "second": {}, "localizers": {}}
for j, n in A.items():
    z = np.load(V2 / j / "test_predictions.npz"); R = json.loads((V2 / j / "results.json").read_text()); y, P = z["labels"], z["probs"].astype(float)
    c = cm(y, P.argmax(1)); assert c.tolist() == R["test"]["confusion_matrix"] and abs(mf1(c) - R["test"]["macro_f1"]) < 1e-9
    rel, ece = reliability(z["probs"], y); assert abs(ece - R["test"]["ece_15bins"]) < 1e-3
    au = [float(roc_auc_score(y == k, P[:, k])) for k in range(3)]; cu = [curve(y == k, P[:, k]) for k in range(3)]
    ea = y != 1
    h = list(csv.DictReader(open(V2 / j / "metrics.csv")))
    O["first"][n] = {"job": j, "n": len(y), "cm": c.tolist(), "macro_f1": mf1(c), "ece": ece, "reliability": rel, "auc_ovr": au, "auc_macro": float(np.mean(au)),
                     "roc_macro": np.mean(cu, 0).tolist(), "roc_edited": cu[2].tolist(), "auc_edited_vs_authentic": float(roc_auc_score(y[ea] == 2, P[ea, 2])),
                     "by_source": {s: v["accuracy"] for s, v in R["test"]["by_source"].items()}, "efficiency": R.get("efficiency"), "n_params": R["n_params"],
                     "history": {k: [float(r[k]) for r in h] for k in ("train_loss", "train_acc", "val_macro_f1")}, "n_epochs": len(h)}

PAIRS = {"sagi_sp": ("coco_au", "test"), "defacto": ("coco_au", "test"), "casia_tp": ("casia_au", "test"), "sagi_oi_sp": ("openimages_au", "extra")}
def ztab(z):  # one row set with common names
    return z["source"], z["inter"].astype(float), z["union"].astype(float), z["mask_area"].astype(float)
for a, n in ARMS.items():
    Z = {(s, t): dict(np.load(V3 / "runs" / f"s3_{a}_s{s}" / f"predictions_{t}.npz")) for s in SEEDS for t in ["test", "extra"] + ["test_" + d for d in DEG]}
    o = O["second"][n] = {}; C = [cm(Z[s, "test"]["labels"], Z[s, "test"]["probs"].argmax(1)) for s in SEEDS]
    for s, c in zip(SEEDS, C): assert abs(mf1(c) - json.loads((V3 / "runs" / f"s3_{a}_s{s}" / "results.json").read_text())["test"]["clean"]["macro_f1"]) < 1e-6
    o["cm_sum"] = np.sum(C, 0).tolist(); o["macro_f1"] = ms([mf1(c) for c in C]); o["accuracy"] = ms([100 * np.trace(c) / c.sum() for c in C])
    r = [reliability(Z[s, "test"]["probs"], Z[s, "test"]["labels"])[1] for s in SEEDS]; o["ece"] = ms(r); o["ece_seeds"] = r
    o["reliability"] = reliability(np.concatenate([Z[s, "test"]["probs"] for s in SEEDS]), np.concatenate([Z[s, "test"]["labels"] for s in SEEDS]))[0]
    o["auc_ovr_macro"] = ms([np.mean([roc_auc_score(Z[s, "test"]["labels"] == k, Z[s, "test"]["probs"][:, k]) for k in range(3)]) for s in SEEDS])
    o["recall"] = {}
    for t in ["test", "extra"] + ["test_" + d for d in DEG]:
        src = Z[42, t]["source"]
        for q in np.unique(src): o["recall"][f"{t}/{q}"] = ms([100 * (Z[s, t]["probs"].argmax(1) == Z[s, t]["labels"])[Z[s, t]["source"] == q].mean() for s in SEEDS])
    o["roc"], o["auc"] = {}, {}
    for e, (u, t) in PAIRS.items():
        cu, au = [], []
        for s in SEEDS:
            z = Z[s, t]; m = np.isin(z["source"], [e, u]); yy, ss = z["source"][m] == e, z["probs"][m, 2].astype(float); cu.append(curve(yy, ss)); au.append(roc_auc_score(yy, ss))
        o["roc"][e] = np.mean(cu, 0).tolist(); o["auc"][e] = ms(au)
    o["iou_area"] = {}
    for e in ("sagi_sp", "defacto", "casia_tp", "sagi_oi_sp"):
        t = "extra" if e == "sagi_oi_sp" else "test"; o["iou_area"][e] = []
        for lo, hi in BINS:
            v = []
            for s in SEEDS:
                q, i, u, ar = ztab(Z[s, t]); m = (q == e) & (ar >= lo) & (ar < hi); v.append(100 * i[m].sum() / u[m].sum() if m.any() else np.nan)
            o["iou_area"][e].append({"n": int(m.sum()), "iou": ms(v) if m.any() else None})
    H_ = [list(csv.DictReader(open(V3 / "runs" / f"s3_{a}_s{s}" / "metrics" / "metrics.csv"))) for s in SEEDS]
    o["history"] = {k: [[float(r[k]) for r in h] for h in H_] for k in ("train_loss", "train_acc", "val_macro_f1")}

for n, fs in {"TruFor": ["trufor/trufor_test_extra.csv"], "PSCC-Net": ["pscc/pscc_test.csv", "pscc/pscc_extra.csv"]}.items():
    X = [r for f in fs for r in csv.DictReader(open(D / f, encoding="utf-8"))]; o = O["localizers"][n] = {}
    for st in ("native", "s384"):
        T = [r for r in X if r["setting"] == st]; src = np.array([r["source"] for r in T]); sc = np.array([float(r["score"]) for r in T])
        i, u, g = (np.array([float(r[k]) for r in T]) for k in ("inter", "union", "gt_px")); ar = g / 384 ** 2; w = o[st] = {"roc": {}, "auc": {}, "iou_area": {}}
        for e, (b, _) in PAIRS.items():
            m = np.isin(src, [e, b]); w["roc"][e] = curve(src[m] == e, sc[m]).tolist(); w["auc"][e] = float(roc_auc_score(src[m] == e, sc[m]))
        for e in ("sagi_sp", "defacto", "casia_tp", "sagi_oi_sp"):
            w["iou_area"][e] = [{"n": int(m.sum()), "iou": 100 * i[m].sum() / u[m].sum() if m.any() else None} for lo, hi in BINS for m in [(src == e) & (ar >= lo) & (ar < hi)]]
    # consistency with the published comparison files
C1, C2 = json.loads((V3 / "comparison.json").read_text()), json.loads((V3 / "comparison_640_pscc.json").read_text())
for e in ("sagi_sp", "defacto", "casia_tp"):
    assert abs(O["localizers"]["TruFor"]["native"]["auc"][e] - C1["trufor"]["native"]["auc/" + e]) < 1e-9
    assert abs(O["localizers"]["PSCC-Net"]["native"]["auc"][e] - C2["pscc"]["native"]["auc/" + e]) < 1e-9
    assert abs(O["second"]["TriaLoc-640"]["auc"][e][0] - C2["summary"]["test/auc/" + e]["encoder640"][0]) < 1e-6
for e in ("sagi_sp", "defacto", "casia_tp", "sagi_oi_sp"):  # the same images must fall into every bin
    k = [x["n"] for x in O["second"]["TriaLoc-384"]["iou_area"][e]]
    assert all([x["n"] for x in w] == k for w in [O["second"][q]["iou_area"][e] for q in O["second"]] + [O["localizers"][q][s]["iou_area"][e] for q in O["localizers"] for s in ("native", "s384")]), e
(H / "figure_data.json").write_text(json.dumps(O)); print("all consistency checks passed")

print("\nfirst study: macro-F1, macro AUC, AUC auth/gen/edit, edited-vs-authentic, ECE, best ep, final train acc, val F1 best/last")
for n, o in O["first"].items():
    v = o["history"]["val_macro_f1"]; print(f"{n:18s} {o['macro_f1']:.2f} {o['auc_macro']:.4f}", np.round(o["auc_ovr"], 4), f"{o['auc_edited_vs_authentic']:.4f} {o['ece']:.2f} ep{int(np.argmax(v)) + 1}/{o['n_epochs']} {o['history']['train_acc'][-1]:.1f} {max(v):.2f}/{v[-1]:.2f}")
print("\nsecond study")
for n, o in O["second"].items():
    print(n, "F1", np.round(o["macro_f1"], 2), "acc", np.round(o["accuracy"], 2), "ECE", np.round(o["ece"], 2), "macroAUC", np.round(o["auc_ovr_macro"], 4), {k: np.round(v, 3).tolist() for k, v in o["auc"].items()})
    print("  cm%", np.round(100 * np.array(o["cm_sum"]) / np.sum(o["cm_sum"], 1, keepdims=True), 1).tolist(), "best ep", [int(np.argmax(v)) + 1 for v in o["history"]["val_macro_f1"]], "final acc", [round(v[-1], 1) for v in o["history"]["train_acc"]])
    print("  area", {k: [(x["n"], np.round(x["iou"], 1).tolist() if x["iou"] else None) for x in v] for k, v in o["iou_area"].items()})
    if n != "TriaLoc + bands": print("  recall", {k: np.round(v, 1).tolist() for k, v in o["recall"].items()})
    else: print("  extra recall", {k: np.round(v, 1).tolist() for k, v in o["recall"].items() if k.startswith("extra")})
for n, o in O["localizers"].items(): print(n, {s: {k: round(v, 3) for k, v in w["auc"].items()} for s, w in o.items()}, {k: [(x["n"], round(x["iou"], 1)) for x in v if x["iou"] is not None] for k, v in o["native"]["iou_area"].items()})
print("\naccuracy by source"); S = ["mfft_real", "places365", "casia_au", "stable_diffusion", "dalle3", "midjourney", "casia_tp", "defacto", "synthetic_splice", "synthetic_inpaint"]
for n, o in O["first"].items(): print(f"{n:18s}", [round(o["by_source"][s], 1) for s in S])
