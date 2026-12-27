"""Analysis of the v2 runs for the Results section.

Inputs : results_v2/<job>/{results.json, manifest.json, test_predictions.npz, metrics.csv}
         (copied from the HF repo by analysis/pull_results.py).
Outputs: results_v2/analysis.json and the LaTeX tables in tables/v2/.

Step 1 recomputes every stored test metric from the per-image predictions and stops if any
differs from results.json. Steps 2-4 add bootstrap confidence intervals, paired tests against
Patch-MFFT Base (all runs share one test set) and the analysis by edit area and source.
Jobs that have not finished are listed as pending; nothing is filled in for them.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent.parent / "results_v2"
TAB = HERE.parent / "tables" / "v2"
B = 2000            # bootstrap resamples
RNG_SEED = 0
REF = "pmfft_base_s42"
CLASSES = ["authentic", "fully_generated", "locally_edited"]
REAL_EDIT = {"casia_tp", "defacto"}
SYN_EDIT = {"synthetic_splice", "synthetic_inpaint"}
SEEDS = {"Tiny": ["pmfft_tiny_s42", "pmfft_tiny_s123", "pmfft_tiny_s456"],
         "Base": ["pmfft_base_s42", "pmfft_base_s123", "pmfft_base_s456", "pmfft_base_s789", "pmfft_base_s999"],
         "Large": ["pmfft_large_wu_s42", "pmfft_large_wu_s123", "pmfft_large_wu_s456"]}
LOGO = {"logo_holdout_midjourney": ["midjourney"], "logo_holdout_dalle3": ["dalle3"],
        "logo_holdout_sd": ["stable_diffusion"], "logo_holdout_inpainting": ["defacto", "synthetic_inpaint"]}
AREA_BINS = [(0.0, 0.01, r"$<1$"), (0.01, 0.05, r"1--5"), (0.05, 0.15, r"5--15"), (0.15, 1.01, r"$\geq 15$")]


# ------------------------------------------------------------------ loading and verification
def load(job):
    d = HERE / job
    if not (d / "results.json").exists():
        return None
    R = json.loads((d / "results.json").read_text())
    M = json.loads((d / "manifest.json").read_text())
    Z = np.load(d / "test_predictions.npz")
    items = M["test_items"]
    run = {"job": job, "R": R, "probs": Z["probs"], "y": Z["labels"], "idx": Z["item_index"],
           "inter": Z["inter"], "union": Z["union"], "area": Z["mask_area"]}
    run["src"] = np.array([items[i]["source"] for i in run["idx"]])
    run["pred"] = run["probs"].argmax(1)
    run["real"] = (run["y"] == 2) & np.isin(run["src"], list(REAL_EDIT))
    run["syn"] = (run["y"] == 2) & np.isin(run["src"], list(SYN_EDIT))
    run["has_loc"] = R["test"].get("iou_pooled_class2") is not None      # baselines produce no mask
    run["hist"] = list(csv.DictReader(open(d / "metrics.csv")))
    return run


def ece15(probs, y):
    pred, conf = probs.argmax(1), probs.max(1)
    correct = (pred == y).astype(np.float64)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs(correct[s].mean() - conf[s].mean())
    return 100 * e


def pooled_iou(inter, union):
    return 100 * inter.sum() / max(union.sum(), 1e-8)


def verify(run):
    """Recompute the stored metrics; return the list of mismatches (empty when all agree)."""
    T, y, p = run["R"]["test"], run["y"], run["pred"]
    t = y == 2
    mine = {"accuracy": 100 * (p == y).mean(),
            "macro_f1": 100 * f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0),
            "ece_15bins": ece15(run["probs"], y),
            "iou_pooled_class2": pooled_iou(run["inter"][t], run["union"][t]),
            "iou_mean_per_image_class2": 100 * (run["inter"][t] / np.maximum(run["union"][t], 1e-8)).mean()}
    bad = [f"{k}: stored {T[k]:.6f} vs recomputed {v:.6f}" for k, v in mine.items()
           if T.get(k) is not None and abs(T[k] - v) > 1e-3]
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, p), 1)
    if cm.tolist() != T["confusion_matrix"]:
        bad.append("confusion matrix differs")
    for s, d in T["by_source"].items():
        sel = run["src"] == s
        if int(sel.sum()) != d["n"] or abs(100 * (p[sel] == y[sel]).mean() - d["accuracy"]) > 1e-3:
            bad.append(f"by_source {s} differs")
        if "iou_pooled" in d:
            tt = sel & t
            if abs(pooled_iou(run["inter"][tt], run["union"][tt]) - d["iou_pooled"]) > 1e-3:
                bad.append(f"by_source {s} IoU differs")
    if len(y) != T["n"]:
        bad.append("n differs")
    return bad


# ------------------------------------------------------------------ statistics
def family(job):
    """Holm family: the 12 single-seed Patch-MFFT configurations, and the 9 baselines.

    Further seeds and leave-one-generator-out runs are not tested against Base: the former estimate
    run-to-run variation, the latter use different training data.
    """
    if job.startswith("abl_") or job in ("pmfft_tiny_s42", "pmfft_large_wu_s42"):
        return "patch_mfft"
    return "baseline" if job.startswith("bl_") else None


def fast_macro_f1(y, p):
    """Macro-F1 over the three classes; same value as sklearn f1_score (zero_division=0)."""
    cm = np.bincount(3 * y.astype(np.int64) + p, minlength=9).reshape(3, 3)
    den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * np.diag(cm) / np.maximum(den, 1), 0.0)))


def boot_idx(n, rng):
    return rng.integers(0, n, size=(B, n))


def metrics_on(run, ii):
    """accuracy, macro-F1, pooled IoU over all edited images, over real edits, over synthetic edits"""
    y, p = run["y"][ii], run["pred"][ii]
    inter, union = run["inter"][ii], run["union"][ii]
    t, r, s = y == 2, run["real"][ii], run["syn"][ii]
    return (100 * (p == y).mean(),
            100 * fast_macro_f1(y, p),
            pooled_iou(inter[t], union[t]), pooled_iou(inter[r], union[r]), pooled_iou(inter[s], union[s]))


def ci(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap(run, idx_sets):
    vals = np.array([metrics_on(run, ii) for ii in idx_sets])
    return {"accuracy": ci(vals[:, 0]), "macro_f1": ci(vals[:, 1]), "iou_pooled": ci(vals[:, 2]),
            "iou_real": ci(vals[:, 3]), "iou_synthetic": ci(vals[:, 4])}


def paired(run, ref, idx_sets):
    """Exact McNemar test on per-image correctness and paired bootstrap CIs of the differences."""
    a, b = run["pred"] == run["y"], ref["pred"] == ref["y"]
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())       # ref right / run wrong, and the reverse
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    d = np.array([np.subtract(metrics_on(run, ii), metrics_on(ref, ii)) for ii in idx_sets])
    point = np.subtract(metrics_on(run, np.arange(len(run["y"]))), metrics_on(ref, np.arange(len(ref["y"]))))
    return {"n_ref_only_correct": n01, "n_run_only_correct": n10, "mcnemar_p": float(p),
            "d_accuracy": float(point[0]), "d_macro_f1": float(point[1]), "d_iou_pooled": float(point[2]),
            "d_iou_real": float(point[3]), "d_iou_synthetic": float(point[4]),
            "d_accuracy_ci": ci(d[:, 0]), "d_macro_f1_ci": ci(d[:, 1]), "d_iou_pooled_ci": ci(d[:, 2]),
            "d_iou_real_ci": ci(d[:, 3]), "d_iou_synthetic_ci": ci(d[:, 4])}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (dict name -> p)."""
    names = sorted(pvals, key=pvals.get)
    m, out, running = len(names), {}, 0.0
    for k, nme in enumerate(names):
        running = max(running, min(1.0, (m - k) * pvals[nme]))
        out[nme] = running
    return out


def area_table(run):
    t, rows = run["y"] == 2, []
    for group, srcs in (("real", REAL_EDIT), ("synthetic", SYN_EDIT)):
        for lo, hi, lab in AREA_BINS:
            sel = t & np.isin(run["src"], list(srcs)) & (run["area"] >= lo) & (run["area"] < hi)
            n = int(sel.sum())
            rows.append({"group": group, "bin": lab, "lo": lo, "hi": hi, "n": n,
                         "recall": float(100 * (run["pred"][sel] == 2).mean()) if n else None,
                         "iou_pooled": float(pooled_iou(run["inter"][sel], run["union"][sel])) if n else None})
    return rows


# ------------------------------------------------------------------ LaTeX helpers
def f(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def fci(lo_hi, d=1):
    return f"[{lo_hi[0]:.{d}f}, {lo_hi[1]:.{d}f}]"


def pstr(p):
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def sgn(x, d=2):
    return f"{x:+.{d}f}".replace("-", "$-$")


PENDING = r"\textit{pending}"


# ------------------------------------------------------------------ main
def main():
    jobs = json.loads((HERE / "index.json").read_text())["jobs"]
    runs = {j: load(j) for j in jobs}
    runs = {j: r for j, r in runs.items() if r is not None}
    problems = {j: verify(r) for j, r in runs.items()}
    problems = {j: v for j, v in problems.items() if v}
    if problems:
        print(json.dumps(problems, indent=1))
        sys.exit("ABORT: stored metrics do not match the per-image predictions.")
    print(f"verified {len(runs)} runs: stored metrics match the per-image predictions")

    ref = runs[REF]
    n = len(ref["y"])
    for r in runs.values():
        assert abs(fast_macro_f1(r["y"], r["pred"]) - f1_score(r["y"], r["pred"], average="macro", labels=[0, 1, 2], zero_division=0)) < 1e-12
        assert (r["idx"] == ref["idx"]).all() and (r["y"] == ref["y"]).all(), r["job"]
    rng = np.random.default_rng(RNG_SEED)
    idx_sets = boot_idx(n, rng)

    out = {"reference": REF, "bootstrap_resamples": B, "seed": RNG_SEED, "n_test": n, "runs": {}}
    for j, r in runs.items():
        T = r["R"]["test"]
        e = {"n_params": r["R"]["n_params"], "best_val_macro_f1": r["R"]["best_val_macro_f1"],
             "best_epoch": int(max(r["hist"], key=lambda h: float(h["val_macro_f1"]))["epoch"]),
             "final_train_acc": float(r["hist"][-1]["train_acc"]),
             "test": {k: T.get(k) for k in ("accuracy", "macro_f1", "ece_15bins", "iou_pooled_class2",
                                        "iou_mean_per_image_class2", "confusion_matrix")},
             "per_class_f1": {c: T["per_class"][c]["f1"] for c in CLASSES},
             "per_class_recall": {c: T["per_class"][c]["recall"] for c in CLASSES},
             "by_source": T["by_source"], "ci95": bootstrap(r, idx_sets), "area": area_table(r),
             "efficiency": r["R"].get("efficiency"), "robustness": r["R"].get("robustness")}
        t = r["y"] == 2
        for grp, srcs in (("real", REAL_EDIT), ("synthetic", SYN_EDIT)):
            sel = t & np.isin(r["src"], list(srcs))
            e[f"iou_pooled_{grp}"] = float(pooled_iou(r["inter"][sel], r["union"][sel]))
            e[f"recall_{grp}_edits"] = float(100 * (r["pred"][sel] == 2).mean())
            gt = r["area"][sel] * 384 * 384
            pred_area = r["union"][sel] + r["inter"][sel] - gt
            e[f"pred_to_gt_area_{grp}"] = float(pred_area.sum() / gt.sum())
        if j != REF:
            e["vs_ref"] = paired(r, ref, idx_sets)
        if not r["has_loc"]:       # no mask: localization is undefined, not zero
            for d in (e, e["ci95"], e["vs_ref"]):
                for k in [k for k in d if "iou" in k or k.startswith("pred_to_gt")]:
                    d[k] = None
            for a in e["area"]:
                a["iou_pooled"] = None
        out["runs"][j] = e
    # Holm correction within each family of comparisons with the reference
    out["holm_families"] = {}
    for fam in ("patch_mfft", "baseline"):
        adj = holm({j: e["vs_ref"]["mcnemar_p"] for j, e in out["runs"].items() if family(j) == fam})
        out["holm_families"][fam] = sorted(adj)
        for j, p in adj.items():
            out["runs"][j]["vs_ref"]["mcnemar_p_holm"] = p
    # Mean, sample SD and range over training seeds
    out["seeds"] = {}
    for v, js in SEEDS.items():
        es = [out["runs"][j] for j in js if j in out["runs"]]
        get = {"accuracy": lambda e: e["test"]["accuracy"], "macro_f1": lambda e: e["test"]["macro_f1"],
               "ece": lambda e: e["test"]["ece_15bins"], "iou_real": lambda e: e["iou_pooled_real"],
               "iou_synthetic": lambda e: e["iou_pooled_synthetic"]}
        out["seeds"][v] = {"n": len(es)}
        for k, g in get.items():
            x = np.array([g(e) for e in es])
            out["seeds"][v][k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()),
                                  "max": float(x.max()), "values": x.tolist()}
    # Held-out sources: predicted-class shares, against the five Base runs trained on all sources
    out["logo"] = {}
    for j, srcs in LOGO.items():
        r = runs[j]
        assert set(r["R"].get("holdout_sources", srcs)) == set(srcs)
        out["logo"][j] = {}
        for s in srcs:
            sel, bases = r["src"] == s, [runs[b] for b in SEEDS["Base"]]
            c = int(r["y"][sel][0])
            x = np.array([100 * (b["pred"][sel] == c).mean() for b in bases])
            d = {"n": int(sel.sum()), "recall": float(100 * (r["pred"][sel] == c).mean()),
                 "pred_share": [float(100 * (r["pred"][sel] == k).mean()) for k in range(3)],
                 "base_recall_mean": float(x.mean()), "base_recall_min": float(x.min()), "base_recall_max": float(x.max())}
            if c == 2:
                q = np.array([pooled_iou(b["inter"][sel], b["union"][sel]) for b in bases])
                d.update(iou=float(pooled_iou(r["inter"][sel], r["union"][sel])), base_iou_mean=float(q.mean()),
                         base_iou_min=float(q.min()), base_iou_max=float(q.max()))
            out["logo"][j][s] = d
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1))
    write_tables(out, runs)
    print("wrote analysis.json and tables to", TAB)


def write_tables(A, runs):
    TAB.mkdir(parents=True, exist_ok=True)
    R = A["runs"]

    # ---------------- Table: main results (Patch-MFFT variants + baselines) ----------------
    main_rows = [("Patch-MFFT Tiny", "pmfft_tiny_s42"), ("Patch-MFFT Base", "pmfft_base_s42"),
                 ("Patch-MFFT Large", "pmfft_large_wu_s42")]
    base_rows = [("ResNet-18", "bl_resnet18"), ("ResNet-50", "bl_resnet50"), ("EfficientNet-B0", "bl_efficientnet_b0"),
                 ("ViT-B/16", "bl_vit_b16"), ("Swin-T", "bl_swin_t"), ("CLIP ViT-B/32, fine-tuned", "bl_clip_vitb32"),
                 ("CLIP ViT-B/32, frozen", "bl_clip_vitb32_frozen"),
                 ("FreqDetect", "bl_freqdetect"), ("SimpleCNN", "bl_simplecnn")]

    def mrow(name, j, loc=True):
        if j not in R:
            return f"{name} & \\multicolumn{{9}}{{c}}{{{PENDING}}} \\\\"
        e = R[j]; T = e["test"]; c = e["ci95"]
        if loc:
            iou = (f"{e['iou_pooled_real']:.2f} & {fci(c['iou_real'])} & "
                   f"{e['iou_pooled_synthetic']:.2f} & {fci(c['iou_synthetic'])}")
        else:
            iou = "-- & & -- &"
        return (f"{name} & {e['n_params']/1e6:.2f} & {T['accuracy']:.2f} & {fci(c['accuracy'])} & {T['macro_f1']:.2f} & "
                f"{fci(c['macro_f1'])} & {iou} \\\\")
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r c r c r c r c@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{\textbf{Three-way triage}} & \multicolumn{4}{c}{\textbf{Localization (pooled IoU)}} \\",
         r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         r"\textbf{Model} & \textbf{Params (M)} & \textbf{Acc.} & \textbf{95\% CI} & \textbf{Macro-F1} & \textbf{95\% CI} & \textbf{Real} & \textbf{95\% CI} & \textbf{Synthetic} & \textbf{95\% CI} \\",
         r"\midrule", r"\multicolumn{10}{@{}l}{\textit{Patch-MFFT}} \\"]
    L += [mrow(a, b) for a, b in main_rows]
    L += [r"\addlinespace", r"\multicolumn{10}{@{}l}{\textit{Baselines (classification only)}} \\"]
    L += [mrow(a, b, loc=False) for a, b in base_rows]
    L += [r"\bottomrule", r"\end{tabular*}"]
    (TAB / "main_results.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: variation across seeds ----------------
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l r r r r r@{}}", r"\toprule",
         r"\textbf{Variant} & \textbf{Seeds} & \textbf{Acc.} & \textbf{Macro-F1} & \textbf{IoU real} & \textbf{IoU syn.} \\", r"\midrule"]
    for v, d in A["seeds"].items():
        L.append(f"{v} & {d['n']} & " + " & ".join(f"${d[k]['mean']:.1f} \\pm {d[k]['sd']:.1f}$" for k in ("accuracy", "macro_f1", "iou_real", "iou_synthetic")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    (TAB / "seeds.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: leave-one-generator-out ----------------
    names = {"midjourney": "Midjourney", "dalle3": "DALL-E 3", "stable_diffusion": "Stable Diffusion",
             "defacto": "DEFACTO", "synthetic_inpaint": "Synthetic inpaint"}
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l r r c r r r@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{\textbf{Recall}} & \multicolumn{3}{c}{\textbf{Predicted as}} \\",
         r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
         r"\textbf{Held-out source} & $n$ & Held out & In training & Auth. & Gen. & Edit. \\", r"\midrule"]
    for j, srcs in LOGO.items():
        for s in srcs:
            d = A["logo"][j][s]
            L.append(f"{names[s]}{'$^{a}$' if len(srcs) > 1 else ''} & {d['n']:,} & {d['recall']:.1f} & {d['base_recall_mean']:.1f} [{d['base_recall_min']:.1f}, {d['base_recall_max']:.1f}] & "
                     + " & ".join(f"{x:.1f}" for x in d["pred_share"]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    (TAB / "logo.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: per-class and per-source breakdown ----------------
    srcs = [("Authentic", [("Mfft-real", "mfft_real"), ("Places365", "places365"), ("CASIA authentic", "casia_au")]),
            ("Fully generated", [("Stable Diffusion", "stable_diffusion"), ("DALL-E 3", "dalle3"), ("Midjourney", "midjourney")]),
            ("Locally edited", [("CASIA tampered", "casia_tp"), ("DEFACTO", "defacto"),
                                ("Synthetic splice", "synthetic_splice"), ("Synthetic inpaint", "synthetic_inpaint")])]
    cols = [("Tiny", "pmfft_tiny_s42"), ("Base", "pmfft_base_s42")]
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l r r r r r@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{\textbf{Tiny}} & \multicolumn{2}{c}{\textbf{Base}} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"\textbf{Test source} & $n$ & Acc. & IoU & Acc. & IoU \\", r"\midrule"]
    for cname, lst in srcs:
        k = CLASSES[[c for c, _ in srcs].index(cname)]
        f1s = " & ".join(f"\\multicolumn{{2}}{{c}}{{F1 {R[j]['per_class_f1'][k]:.1f}}}" for _, j in cols)
        L.append(f"\\textit{{{cname}}} & {sum(R[REF]['by_source'][s]['n'] for _, s in lst):,} & {f1s} \\\\")
        for lab, s in lst:
            vals = []
            for _, j in cols:
                d = R[j]["by_source"][s]
                vals += [f"{d['accuracy']:.1f}", f(d.get("iou_pooled"), 1)]
            L.append(f"\\quad {lab} & {R[REF]['by_source'][s]['n']:,} & " + " & ".join(vals) + r" \\")
    L.append(r"\midrule")
    for grp, lab in (("real", "Real edits (CASIA + DEFACTO)"), ("synthetic", "Synthetic edits")):
        nn = sum(R[REF]["by_source"][s]["n"] for s in (REAL_EDIT if grp == "real" else SYN_EDIT))
        L.append(f"{lab} & {nn:,} & " + " & ".join(f"{R[j]['recall_'+grp+'_edits']:.1f} & {R[j]['iou_pooled_'+grp]:.1f}" for _, j in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    (TAB / "per_source.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: ablations with paired tests ----------------
    groups = [("Pooling", [("SMG (mean $\\Vert$ max)", REF), ("Average", "abl_pool_avg"), ("Max", "abl_pool_max"),
                           ("GeM", "abl_pool_gem"), ("Class token", "abl_pool_cls")]),
              ("Spectral input", [("Radial FFT bands", REF), ("2D DCT bands", "abl_transform_dct"),
                                  ("Haar DWT bands", "abl_transform_dwt"), ("Spatial only (no split)", "abl_spatial_only")]),
              ("Cross-band attention", [("With FGA", REF), ("Without FGA", "abl_no_fga")]),
              ("Mask-loss weight $\\lambda$", [("$\\lambda = 0.5$", REF), ("$\\lambda = 0.2$", "abl_loss_w0.2"),
                                               ("$\\lambda = 2.0$", "abl_loss_w2.0")])]
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r r r r r@{}}", r"\toprule",
         r"\textbf{Variant} & \textbf{Acc.} & \textbf{Macro-F1} & $\Delta$\textbf{F1} [95\% CI] & \textbf{IoU syn.} & $\Delta$\textbf{IoU syn.} [95\% CI] & \textbf{IoU real} & \textbf{ECE} & $p_{\mathrm{Holm}}$ \\",
         r"\midrule"]
    for gname, lst in groups:
        L.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{gname}}}}} \\\\")
        for lab, j in lst:
            if j not in R:
                L.append(f"\\quad {lab} & \\multicolumn{{8}}{{c}}{{{PENDING}}} \\\\"); continue
            e = R[j]; T = e["test"]
            if j == REF:
                d1 = d2 = r"\multicolumn{1}{c}{ref.}"; p = "--"
            else:
                v = e["vs_ref"]
                d1 = f"{sgn(v['d_macro_f1'])} {fci(v['d_macro_f1_ci'])}".replace("-", "$-$").replace("$$-$$", "$-$")
                d2 = f"{sgn(v['d_iou_synthetic'])} {fci(v['d_iou_synthetic_ci'])}".replace("-", "$-$").replace("$$-$$", "$-$")
                p = pstr(v["mcnemar_p_holm"])
            L.append(f"\\quad {lab} & {T['accuracy']:.2f} & {T['macro_f1']:.2f} & {d1} & {e['iou_pooled_synthetic']:.2f} & {d2} & "
                     f"{e['iou_pooled_real']:.2f} & {T['ece_15bins']:.2f} & {p} \\\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular*}")
    (TAB / "ablation.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: edit area ----------------
    show = [("Avg.", "abl_pool_avg"), ("SMG", REF), ("Max", "abl_pool_max")]
    show = [(a, b) for a, b in show if b in R]
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l l r " + "r r " * len(show) + r"@{}}", r"\toprule",
         r" & & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{a}}}}}" for a, _ in show) + r" \\",
         "".join(f"\\cmidrule(lr){{{4+2*k}-{5+2*k}}}" for k in range(len(show))),
         r"\textbf{Edits} & \textbf{Area (\%)} & $n$ & " + " & ".join("Rec. & IoU" for _ in show) + r" \\", r"\midrule"]
    for grp, glab in (("real", "Real"), ("synthetic", "Synthetic")):
        rows = [r for r in R[REF]["area"] if r["group"] == grp and r["n"] > 0]
        for k, row in enumerate(rows):
            cells = []
            for _, j in show:
                rr = next(x for x in R[j]["area"] if x["group"] == grp and x["bin"] == row["bin"])
                cells += [f(rr["recall"], 1), f(rr["iou_pooled"], 1)]
            L.append(f"{glab if k == 0 else ''} & {row['bin']} & {row['n']:,} & " + " & ".join(cells) + r" \\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular*}")
    (TAB / "area.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: robustness ----------------
    conds = [("jpeg_90", "JPEG 90"), ("jpeg_75", "JPEG 75"), ("jpeg_50", "JPEG 50"),
             ("blur_1.0", r"Blur $\sigma{=}1$"), ("blur_2.0", r"Blur $\sigma{=}2$"), ("rescale_0.5", r"Rescale $\times 0.5$")]
    rob = [("Tiny", "pmfft_tiny_s42"), ("Base", "pmfft_base_s42"), ("Large", "pmfft_large_wu_s42")]
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l l r " + "r " * len(conds) + r"@{}}", r"\toprule",
         r"\textbf{Model} & \textbf{Metric} & \textbf{Clean} & " + " & ".join(f"\\textbf{{{c}}}" for _, c in conds) + r" \\",
         r"\midrule"]
    for name, j in rob:
        if j not in R or not R[j]["robustness"]:
            L.append(f"{name} & \\multicolumn{{{2 + len(conds)}}}{{c}}{{{PENDING}}} \\\\"); L.append(r"\addlinespace"); continue
        e = R[j]; T = e["test"]; rb = e["robustness"]
        for k, (key, lab) in enumerate((("accuracy", "Acc."), ("macro_f1", "Macro-F1"), ("iou_pooled_class2", "IoU (all edits)"), ("ece_15bins", "ECE"))):
            L.append(f"{name if k == 0 else ''} & {lab} & {T[key]:.1f} & " + " & ".join(f"{rb[c][key]:.1f}" for c, _ in conds) + r" \\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular*}")
    (TAB / "robustness.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: efficiency ----------------
    eff = [("Patch-MFFT Tiny", "pmfft_tiny_s42"), ("Patch-MFFT Base", "pmfft_base_s42"), ("Patch-MFFT Large", "pmfft_large_wu_s42"),
           ("Base, average pooling", "abl_pool_avg"), ("Base, without FGA", "abl_no_fga"), ("Base, spatial only", "abl_spatial_only")] + base_rows
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l r r r@{}}", r"\toprule",
         r"\textbf{Model} & \textbf{Params (M)} & \textbf{ms / image} & \textbf{images / s} \\", r"\midrule"]
    for name, j in eff:
        if j not in R or not R[j]["efficiency"]:
            L.append(f"{name} & \\multicolumn{{3}}{{c}}{{{PENDING}}} \\\\"); continue
        e = R[j]["efficiency"]
        L.append(f"{name} & {R[j]['n_params']/1e6:.2f} & {e['latency_ms_bs1_fp32']:.1f} & {e['throughput_img_s_bs32_fp32']:.0f} \\\\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    (TAB / "efficiency.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
