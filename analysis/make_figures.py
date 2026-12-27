"""Figures of the Results section. Every panel is its own Matplotlib figure with one axes (no subplots); LaTeX combines them.
Input: figure_data.json (compute.py) and ../results_v2/analysis.json (analyze.py). Output: ../figures/results/*.pdf"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

H = Path(__file__).resolve().parent; OUT = H.parent / "figures" / "results"; OUT.mkdir(parents=True, exist_ok=True)
for p in OUT.glob("*.pdf"): p.unlink()  # generated files only
F = json.loads((H / "figure_data.json").read_text()); AN = json.loads((H.parent / "results_v2" / "analysis.json").read_text())
A, B, L = F["first"], F["second"], F["localizers"]; INK, MUTE = "#191919", "#666666"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": MUTE, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "legend.frameon": False, "pdf.fonttype": 42,
    "grid.color": "#e4e4e4", "grid.linewidth": .5, "axes.axisbelow": True})
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00a182", "#555555"
SEQ = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
D1, D2, D3 = (0, (4, 1.5)), (0, (1, 1.2)), (0, (5, 1.2, 1, 1.2))
ST = {"Patch-MFFT Tiny": (BLUE, D1), "Patch-MFFT Base": (BLUE, "-"), "Patch-MFFT Large": (BLUE, D2), "ResNet-18": (ORANGE, D2), "ResNet-50": (ORANGE, D1),
      "EfficientNet-B0": (ORANGE, "-"), "ViT-B/16": (AQUA, D1), "Swin-T": (AQUA, "-"), "CLIP, fine-tuned": (AQUA, D2), "CLIP, frozen": (AQUA, D3),
      "FreqDetect": (GRAY, D1), "SimpleCNN": (GRAY, "-")}
S2 = {"TriaLoc-384": (BLUE, "-", "o"), "TriaLoc + bands": (BLUE, D1, "s"), "TriaLoc-640": (ORANGE, "-", "D"), "TruFor": (AQUA, "-", "^"), "PSCC-Net": (GRAY, D3, "v")}

def ax_(w, h, l, b, r=.05, t=.05):
    """One figure with one axes; margins in inches, so panels of a row align."""
    f = plt.figure(figsize=(w, h)); return f, f.add_axes([l / w, b / h, (w - l - r) / w, (h - b - t) / h])
def save(f, n): f.savefig(OUT / f"{n}.pdf"); plt.close(f)

# 1 confusion matrices, row-normalized
for n, o in list(A.items()) + list(B.items()):
    c = np.array(o.get("cm") or o["cm_sum"], float); q = 100 * c / c.sum(1, keepdims=True); f, a = ax_(1.34, 1.14, .48, .29, .04, .03)  # square plot area: 0.82 x 0.82 in
    a.imshow(q, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    for i in range(3):
        for j in range(3): a.text(j, i, f"{q[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if q[i, j] > 55 else INK)
    a.set_xticks(range(3), ["Auth.", "Gen.", "Edit."]); a.set_yticks(range(3), ["Auth.", "Gen.", "Edit."]); a.tick_params(length=0, pad=2)
    a.set_xlabel("Predicted", fontsize=6.3, color=MUTE, labelpad=1.5); a.set_ylabel("True", fontsize=6.3, color=MUTE, labelpad=1.5)
    for s in a.spines.values(): s.set_visible(False)
    a.set_xticks([.5, 1.5], minor=True); a.set_yticks([.5, 1.5], minor=True); a.grid(which="minor", color="white", lw=1.2); a.tick_params(which="minor", length=0)
    save(f, "cm_" + n.lower().replace(", ", "_").replace(" + ", "_").replace("/", "").replace(" ", "_").replace("-", "_"))

# 2 ROC
G = np.linspace(0, 1, 201)
def roc(name, series, w=3.38, h=2.65):
    f, a = ax_(w, h, .42, .36, .12); a.plot([0, 1], [0, 1], color="#aaaaaa", lw=.7)
    for lab, y, (c, ls) in series: a.plot(np.r_[0, G], np.r_[0, y], color=c, ls=ls, lw=1.2, label=lab)
    a.set(xlim=(0, 1), ylim=(0, 1.005), xlabel="False-positive rate", ylabel="True-positive rate"); a.grid(True); a.set_xticks(np.arange(0, 1.01, .2)); a.set_yticks(np.arange(0, 1.01, .2))
    a.legend(loc="lower right", handlelength=2.6, labelspacing=.22, borderaxespad=.3, title="AUC", title_fontsize=6.4, frameon=True, facecolor="white", edgecolor="none", framealpha=.9); save(f, name)
O1 = sorted(A, key=lambda n: -A[n]["auc_macro"]); roc("roc_first_macro", [(f"{A[n]['auc_macro']:.3f}  {n}", A[n]["roc_macro"], ST[n]) for n in O1])
O2 = sorted(A, key=lambda n: -A[n]["auc_ovr"][2]); roc("roc_first_edited", [(f"{A[n]['auc_ovr'][2]:.3f}  {n}", A[n]["roc_edited"], ST[n]) for n in O2])
for e in ("sagi_sp", "defacto"):
    s = [(f"{o['auc'][e][0]:.3f} $\\pm$ {o['auc'][e][1]:.3f}  {n}", o["roc"][e], S2[n][:2]) for n, o in B.items()] + [(f"{o['native']['auc'][e]:.3f}  {n}", o["native"]["roc"][e], S2[n][:2]) for n, o in L.items()]
    roc("roc_second_" + e, s)

# 3 training curves
def hist(name, series, key, ylab, ylim=None, w=2.22, h=1.62):
    f, a = ax_(w, h, .42, .33, .06, .06)
    for y, (c, ls) in series:
        y = np.atleast_2d(y); x = np.arange(1, y.shape[1] + 1); m = y.mean(0); a.plot(x, m, color=c, ls=ls, lw=1.1)
        if len(y) > 1: a.fill_between(x, y.min(0), y.max(0), color=c, alpha=.13, lw=0)
        if key == "val_macro_f1":  # epoch of the best validation macro-F1 of each run: the checkpoint that is tested
            k = y.argmax(1); a.plot(k + 1, y[np.arange(len(y)), k], ls="none", marker="o", ms=3.2, mfc=c, mec="white", mew=.5, zorder=4, clip_on=False)
    a.set(xlabel="Epoch", ylabel=ylab, xlim=(1, 20), xticks=[1, 5, 10, 15, 20]); a.grid(True, axis="y")
    if ylim: a.set_ylim(*ylim)
    save(f, name)
for k, yl, lim in (("train_loss", "Training loss", (0, None)), ("train_acc", "Training accuracy (%)", (45, 101)), ("val_macro_f1", "Validation macro-F1 (%)", (33, 101))):
    hist("train_first_" + k, [(A[n]["history"][k], ST[n]) for n in A], k, yl, lim)
for k, yl, lim in (("train_loss", "Training loss", (0, None)), ("train_acc", "Training accuracy (%)", (70, 95)), ("val_macro_f1", "Validation macro-F1 (%)", (70, 95))):
    hist("train_second_" + k, [(B[n]["history"][k], S2[n][:2]) for n in B], k, yl, lim)
def legend(name, items, ncol, h):
    f = plt.figure(figsize=(6.8, h)); f.legend([Line2D([], [], color=c, ls=ls, lw=1.3) for _, (c, ls) in items], [n for n, _ in items], loc="center", ncol=ncol, handlelength=2.6, columnspacing=1.4, fontsize=6.8); save(f, name)
legend("legend_first", [(n, ST[n]) for n in A], 6, .34); legend("legend_second", [(n, S2[n][:2]) for n in B], 3, .19)

# 4 performance: macro-F1 with CI and seed runs; macro-F1 against latency
O = sorted(A, key=lambda n: A[n]["macro_f1"]); f, a = ax_(3.38, 2.45, .95, .36, .12)
SD = {"Patch-MFFT " + k: v["macro_f1"]["values"] for k, v in AN["seeds"].items()}
for i, n in enumerate(O):
    lo, hi = AN["runs"][A[n]["job"]]["ci95"]["macro_f1"]; c = ST[n][0]; a.plot([lo, hi], [i, i], color=c, lw=1.0); a.plot([lo, lo], [i - .18, i + .18], color=c, lw=.8); a.plot([hi, hi], [i - .18, i + .18], color=c, lw=.8)
    if n in SD:
        xs = sorted(SD[n][1:]); ys = [i - .36 - (.16 if k and xs[k] - xs[k - 1] < .25 else 0) for k in range(len(xs))]  # stack seeds that would overlap
        a.scatter(xs, ys, s=9, facecolor="none", edgecolor=c, lw=.7)
    a.scatter([A[n]["macro_f1"]], [i], s=20, color=c, edgecolor="white", lw=.6, zorder=3); a.text(hi + .8, i, f"{A[n]['macro_f1']:.2f}", va="center", fontsize=6.3)
a.set_yticks(range(len(O)), O); a.tick_params(axis="y", length=0); a.set(xlim=(58, 100), ylim=(-.9, len(O) - .5), xlabel="Macro-F1 (%)"); a.grid(True, axis="x"); a.spines["left"].set_visible(False)
a.legend([Line2D([], [], color=MUTE, lw=1.0, marker="o", ms=4.2, mfc=MUTE, mec="white"), Line2D([], [], ls="", marker="o", ms=3.2, mfc="none", mec=MUTE)],
         ["Seed 42, 95% CI", "Further seeds"], loc="lower right", handlelength=1.6, borderaxespad=.2); save(f, "perf_macro_f1")
f, a = ax_(3.38, 2.45, .42, .36)
OFF = {"Patch-MFFT Tiny": (-5, -2, "right"), "Patch-MFFT Base": (5, 0, "left"), "Patch-MFFT Large": (8, -10, "right"), "ResNet-18": (-5, -2, "right"), "ResNet-50": (-5, 2, "right"), "EfficientNet-B0": (-5, 3, "right"),
       "ViT-B/16": (5, -2, "left"), "Swin-T": (5, 1, "left"), "CLIP, fine-tuned": (5, -2, "left"), "CLIP, frozen": (5, 2, "left"), "FreqDetect": (5, -2, "left"), "SimpleCNN": (-5, -2, "right")}
for n in A:
    x, y = A[n]["efficiency"]["latency_ms_bs1_fp32"], A[n]["macro_f1"]; a.scatter([x], [y], s=24, color=ST[n][0], edgecolor="white", lw=.6, zorder=3); dx, dy, ha = OFF[n]; a.annotate(n, (x, y), (dx, dy), textcoords="offset points", ha=ha, fontsize=6.3)
a.set_xscale("log"); a.set(xlim=(.4, 50), ylim=(58, 98), xlabel="Latency per image (ms, log scale)", ylabel="Macro-F1 (%)"); a.set_xticks([.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"]); a.minorticks_off(); a.grid(True)
a.legend([Line2D([], [], ls="", marker="o", ms=4.2, mfc=c, mec="white") for c in (BLUE, ORANGE, AQUA, GRAY)],
         ["Patch-MFFT", "Pre-trained CNNs", "Pre-trained transformers", "Baselines from random init."], loc="lower right", bbox_to_anchor=(1, .15), handletextpad=.3, borderaxespad=.2); save(f, "perf_latency")

# 5 heatmaps
def heat(name, Q, rows, cols, w, h, l, b, cmap, vmin, vmax, fmt, flip, seps=(), t=.04, hseps=(), groups=()):
    f, a = ax_(w, h, l, b, .04, t); Q = np.array(Q, float); a.imshow(Q, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(Q.shape[0]):
        for j in range(Q.shape[1]): a.text(j, i, fmt(Q[i, j]), ha="center", va="center", fontsize=6.5, color="white" if flip(Q[i, j]) else INK)
    a.set_xticks(range(len(cols)), cols); a.set_yticks(range(len(rows)), rows); a.tick_params(length=0, pad=2)
    for s in a.spines.values(): s.set_visible(False)
    a.set_xticks(np.arange(.5, len(cols) - 1), minor=True); a.set_yticks(np.arange(.5, len(rows) - 1), minor=True); a.grid(which="minor", color="white", lw=1); a.tick_params(which="minor", length=0)
    for x in seps: a.axvline(x, color="white", lw=4)
    for y in hseps: a.axhline(y, color="white", lw=4)
    for x0, x1, lab in groups:  # column-group headers above the matrix
        a.annotate(lab, ((x0 + x1) / 2, -.62), xycoords="data", ha="center", va="bottom", fontsize=6.8, color=INK, annotation_clip=False)
        a.plot([x0 - .38, x1 + .38], [-.58, -.58], color=MUTE, lw=.6, clip_on=False)
    save(f, name)
S = ["mfft_real", "places365", "casia_au", "stable_diffusion", "dalle3", "midjourney", "casia_tp", "defacto", "synthetic_splice", "synthetic_inpaint"]
heat("heat_first", [[A[n]["by_source"][s] for s in S] for n in A], list(A), ["Mfft-real", "Places365", "CASIA\nauthentic", "Stable\nDiffusion", "DALL-E 3", "Midjourney", "CASIA\ntampered", "DEFACTO", "Synthetic\nsplice", "Synthetic\ninpainting"],
     6.8, 2.52, .98, .32, SEQ, 0, 100, lambda v: f"{v:.1f}", lambda v: v > 55, (2.5, 5.5), t=.2, hseps=(2.5, 9.5),
     groups=((0, 2, "Authentic"), (3, 5, "Fully generated"), (6, 9, "Locally edited")))
DIV = LinearSegmentedColormap.from_list("d", ["#a32021", "#ec4647", "#f8b4b0", "#efefef", "#a9cdf6", "#257de0", "#0f4a96"])
R = ["mfft_real", "places365", "casia_au", "coco_au", "stable_diffusion", "dalle3", "midjourney", "casia_tp", "defacto", "sagi_sp"]; RN = ["Mfft-real", "Places365", "CASIA authentic", "COCO originals", "Stable Diffusion", "DALL-E 3", "Midjourney", "CASIA tampered", "DEFACTO", "SAGI-D"]
DG = ["jpeg_75", "jpeg_50", "blur_1.0", "blur_2.0", "rescale_0.5", "noise_8.0"]
for n, k in (("TriaLoc-384", "384"), ("TriaLoc-640", "640")):
    r = B[n]["recall"]; heat("heat_degradation_" + k, [[r[f"test_{d}/{s}"][0] - r[f"test/{s}"][0] for d in DG] for s in R], [f"{m} ({r['test/' + s][0]:.1f})" for m, s in zip(RN, R)], ["JPEG\n75", "JPEG\n50", "Blur\n1", "Blur\n2", "Rescale\n0.5", "Noise\n8"],
         3.38, 2.15, 1.18, .32, DIV, -66, 66, lambda v: f"{v:+.1f}".replace("-", "\u2212"), lambda v: abs(v) > 30)

# 6 reliability
def rel(name, series, loc="lower right", w=3.38, h=1.85):
    f, a = ax_(w, h, .42, .34, .12, .05); a.plot([0, 1], [0, 1], color="#aaaaaa", lw=.7)
    for lab, r, (c, ls), mn in series: q = np.array([x for x in r if x[2] >= mn]); a.plot(q[:, 0], q[:, 1], color=c, ls=ls, lw=1.1, marker="o", ms=2.2, label=lab)
    a.set(xlim=(.3, 1), ylim=(.2, 1.01), xlabel="Mean confidence", ylabel="Accuracy"); a.set_xticks([.4, .6, .8, 1]); a.set_yticks([.2, .4, .6, .8, 1]); a.grid(True)
    a.legend(loc=loc, handlelength=2.4, labelspacing=.2, borderaxespad=.2, title="ECE (%)", title_fontsize=6.4, frameon=True, facecolor="white", edgecolor="none", framealpha=.85); save(f, name)
r1 = lambda ns: [(f"{A[n]['ece']:.1f}  {n}", A[n]["reliability"], ST[n], 20) for n in ns]
rel("rel_scratch", r1(["Patch-MFFT Tiny", "Patch-MFFT Base", "Patch-MFFT Large", "FreqDetect", "SimpleCNN"]))
rel("rel_cnn", r1(["ResNet-18", "ResNet-50", "EfficientNet-B0"])); rel("rel_transformer", r1(["ViT-B/16", "Swin-T", "CLIP, fine-tuned", "CLIP, frozen"]), "upper left")
rel("rel_trialoc", [(f"{o['ece'][0]:.1f} $\\pm$ {o['ece'][1]:.1f}  {n}", o["reliability"], S2[n][:2], 60) for n, o in B.items()])

# 7 IoU against edited area
for e in ("sagi_sp", "defacto", "casia_tp", "sagi_oi_sp"):
    f, a = ax_(3.38, 1.75, .38, .45, .05, .06); N = [x["n"] for x in B["TriaLoc-384"]["iou_area"][e]]
    for i, (n, o) in enumerate(list(B.items()) + [(n, v["native"]) for n, v in L.items()]):
        v = [x["iou"] for x in o["iou_area"][e]]; m = [x[0] if isinstance(x, list) else x for x in v]; sd = [x[1] if isinstance(x, list) else 0 for x in v]; c, ls, mk = S2[n]
        a.errorbar(np.arange(4) + (i - 2) * .06, m, yerr=sd if n in B else None, color=c, ls=ls, marker=mk, ms=3.4, mec="white", mew=.4, lw=1.1, elinewidth=.8, capsize=1.5)
    a.set(xlim=(-.3, 3.3), ylim=(0, 82), ylabel="Pooled IoU (%)", xlabel="Edited area (% of the image)"); a.set_xticks(range(4), [f"{b}\n$n$ = {k}" for b, k in zip(["<1", "1\u20135", "5\u201315", "\u226515"], N)]); a.grid(True, axis="y"); save(f, "area_" + e)
f = plt.figure(figsize=(6.8, .19)); f.legend([Line2D([], [], color=c, ls=ls, marker=mk, ms=3.8, mec="white", mew=.4, lw=1.3) for c, ls, mk in S2.values()], list(S2), loc="center", ncol=5, handlelength=2.8, fontsize=6.8); save(f, "legend_area")
import runpy  # figures written by separate scripts; this script deletes the folder first, so regenerate them here
for sc in ("make_sankey.py", "make_figures_tables.py"): runpy.run_path(str(H / sc), run_name="__main__")
print(len(list(OUT.glob("*.pdf"))), "panels")
