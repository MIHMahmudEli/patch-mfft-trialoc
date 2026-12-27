"""Figures that show the content of four results tables as charts, each chart type used once in the manuscript:
ablation as a diverging bar chart (supplementary Fig. S1; values in main-text Table 9), Patch-MFFT robustness as radar charts
(values in supplementary Table S1), shortcut probe as a dumbbell chart (Table S2) and published localizers as a clustered
column chart (supplementary Fig. S2; values in main-text Table 14).
Input: the same files as make_tables.py (results_v2/analysis.json, results_v3/comparison*.json, results_v3/data_v3/audit_v3.json,
figure_data.json). Every plotted value is formatted as in make_tables.py and asserted to occur in the corresponding table file,
so a figure cannot differ from its table. Output: ../figures/results/{ablation_f1,ablation_iou,robust_*,probe,loc_iou,loc_auc,legend_loc}.pdf"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D

H = Path(__file__).resolve().parent; P = H.parent; OUT = P / "figures" / "results"; TAB = P / "tables" / "results"
J = lambda p: json.loads((P / p).read_text())
AN, C1, C2, F = J("results_v2/analysis.json"), J("results_v3/comparison.json"), J("results_v3/comparison_640_pscc.json"), J("analysis/figure_data.json")
R, B, L = AN["runs"], F["second"], F["localizers"]; s1, s2 = C1["summary"], C2["summary"]
INK, MUTE = "#191919", "#666666"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": MUTE, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "legend.frameon": False, "pdf.fonttype": 42,
    "grid.color": "#e4e4e4", "grid.linewidth": .5, "axes.axisbelow": True})
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00a182", "#555555"          # palette of make_figures.py
D1, D2, D3 = (0, (4, 1.5)), (0, (1, 1.2)), (0, (5, 1.2, 1, 1.2))
S2 = {"TriaLoc-384": (BLUE, "-", "o"), "TriaLoc + bands": (BLUE, D1, "s"), "TriaLoc-640": (ORANGE, "-", "D"), "TruFor": (AQUA, "-", "^"), "PSCC-Net": (GRAY, D3, "v")}
tex = {n: (TAB / f"{n}.tex").read_text(encoding="utf-8") for n in ("ablation", "robustness", "probe", "localizers")}
def check(table, s):
    assert s in tex[table], (table, s)
neg = lambda s: s.replace("-", "$-$")
def ax_(w, h, l, b, r=.05, t=.05):
    f = plt.figure(figsize=(w, h)); return f, f.add_axes([l / w, b / h, (w - l - r) / w, (h - b - t) / h])
def save(f, n): f.savefig(OUT / f"{n}.pdf"); plt.close(f)

# 1 ablation: diverging bars from zero, whisker = 95% paired bootstrap interval (Table S1)
AB = [("Pooling", "Average", "abl_pool_avg"), ("Pooling", "Max", "abl_pool_max"), ("Pooling", "GeM", "abl_pool_gem"), ("Pooling", "Class token", "abl_pool_cls"),
      ("Spectral input", "2D DCT bands", "abl_transform_dct"), ("Spectral input", "Haar DWT bands", "abl_transform_dwt"), ("Spectral input", "Spatial only (no bands)", "abl_spatial_only"),
      ("Attention", "Without FGA", "abl_no_fga"), ("Mask-loss weight", "\u03bb = 0.2", "abl_loss_w0.2"), ("Mask-loss weight", "\u03bb = 2.0", "abl_loss_w2.0")]
ypos, y, prev = [], 0, None
for g, _, _ in AB:
    if g != prev: y += .95
    ypos.append(y); y += 1; prev = g
ypos = -np.array(ypos)
GH = {g: ypos[[i for i, a in enumerate(AB) if a[0] == g][0]] + .78 for g in dict.fromkeys(a[0] for a in AB)}
def bars(name, key, xlabel, xlim, ticks, labels):
    l = 1.32 if labels else .12; w = 3.7 if labels else 2.9
    f, a = ax_(w, 2.75, l, .36, .08, .04)
    for i, (g, n, j) in enumerate(AB):
        v = R[j]["vs_ref"]; d, (lo, hi) = v["d_" + key], v["d_" + key + "_ci"]
        check("ablation", neg(f"{d:+.2f} [{lo:.1f}, {hi:.1f}]"))
        c = BLUE if d > 0 else ORANGE; sig = lo > 0 or hi < 0
        a.barh([ypos[i]], [d], left=0, height=.62, color=c, alpha=1 if sig else .35, lw=0, zorder=2)
        a.plot([lo, hi], [ypos[i]] * 2, color=INK, lw=.7, zorder=3); a.plot([lo, lo], [ypos[i] - .14, ypos[i] + .14], color=INK, lw=.7, zorder=3); a.plot([hi, hi], [ypos[i] - .14, ypos[i] + .14], color=INK, lw=.7, zorder=3)
        a.text(xlim[1], ypos[i], f"{d:+.2f}".replace("-", "\u2212"), va="center", ha="right", fontsize=6.1)
    a.axvline(0, color=INK, lw=.7, zorder=4)
    a.set(xlim=xlim, ylim=(ypos[-1] - .7, ypos[0] + 1.25), xlabel=xlabel); a.set_xticks(ticks); a.grid(True, axis="x")
    a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    if labels:
        a.set_yticks(ypos, [n for _, n, _ in AB])
        for g, yy in GH.items(): a.text(-0.005, yy, g, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.4, fontweight="bold")
    else: a.set_yticks([])
    save(f, name)
bars("ablation_f1", "macro_f1", "\u0394 macro-F1 (points) vs. Base", (-11, 4.2), [-10, -8, -6, -4, -2, 0, 2], True)
bars("ablation_iou", "iou_synthetic", "\u0394 IoU, synthetic edits (points) vs. Base", (-17.5, 9.5), [-15, -10, -5, 0, 5], False)

# 2 robustness of Patch-MFFT as radar charts: one axis per test condition (Table S2)
V = {"Tiny": ("pmfft_tiny_s42", D1, "o"), "Base": ("pmfft_base_s42", "-", "s"), "Large": ("pmfft_large_wu_s42", D2, "D")}
VC = {"Tiny": AQUA, "Base": BLUE, "Large": ORANGE}
DG = [("Clean", None), ("JPEG 90", "jpeg_90"), ("JPEG 75", "jpeg_75"), ("JPEG 50", "jpeg_50"), ("Blur 1", "blur_1.0"), ("Blur 2", "blur_2.0"), ("Rescale 0.5", "rescale_0.5")]
ang = np.linspace(0, 2 * np.pi, len(DG), endpoint=False); angc = np.r_[ang, ang[0]]
for k, title, rmax, rt in (("macro_f1", "Macro-F1 (%)", 90, [30, 60, 90]), ("iou_pooled_class2", "IoU, all edits (%)", 45, [15, 30, 45]), ("ece_15bins", "ECE (%), lower is better", 50, [10, 30, 50])):
    f = plt.figure(figsize=(2.24, 2.2)); a = f.add_axes([.17, .1, .66, .7], polar=True)
    a.set_theta_offset(np.pi / 2); a.set_theta_direction(-1)
    for n, (j, ls, mk) in V.items():
        vals = [R[j]["test"][k] if d is None else R[j]["robustness"][d][k] for _, d in DG]
        check("robustness", " & ".join(f"{x:.1f}" for x in vals))
        vc = np.r_[vals, vals[0]]; a.plot(angc, vc, color=VC[n], ls=ls, lw=1.1, marker=mk, ms=2.6, mec="white", mew=.3, label=n); a.fill(angc, vc, color=VC[n], alpha=.07)
    a.set_xticks(ang, [n for n, _ in DG], fontsize=5.9); a.set_ylim(0, rmax); a.set_yticks(rt, [str(x) for x in rt], fontsize=5.2, color=MUTE); a.set_rlabel_position(90 / len(DG))
    a.grid(color="#dddddd", lw=.5); a.spines["polar"].set_color("#bbbbbb"); a.spines["polar"].set_linewidth(.5)
    f.text(.5, .955, title, ha="center", va="top", fontsize=6.8, fontweight="bold")
    save(f, "robust_" + k)
f = plt.figure(figsize=(6.8, .19))
f.legend([Line2D([], [], color=VC[n], ls=ls, marker=mk, ms=3.6, mec="white", mew=.4, lw=1.3) for n, (_, ls, mk) in V.items()], [f"Patch-MFFT {n}" for n in V], loc="center", ncol=3, handlelength=2.6, columnspacing=1.6, fontsize=6.8)
save(f, "legend_robust")

# 3 shortcut probe as a dumbbell chart: spectrum and file data per comparison, against chance (Table S3)
PR = J("results_v3/data_v3/audit_v3.json")["shortcut_probe_balanced_accuracy"]
CO = [("defacto vs other authentic (v2 situation)", "DEFACTO vs. other authentic\u1d43"), ("defacto vs COCO originals", "DEFACTO vs. COCO originals"), ("sagi_sp vs COCO originals", "SAGI-D vs. COCO originals"),
      ("sagi_sp/removeanything vs COCO originals", "   Remove-Anything"), ("sagi_sp/inpaintanything vs COCO originals", "   Inpaint-Anything"), ("sagi_sp/powerpaint vs COCO originals", "   PowerPaint"),
      ("sagi_sp/brushnet vs COCO originals", "   BrushNet"), ("casia_tp vs casia_au", "CASIA tampered vs. authentic"), ("all edited vs all authentic", "All edited vs. all authentic")]
for cue in ("spectrum", "metadata"): check("probe", " & ".join(f"{PR[c][cue]:.1f}" for c, _ in CO))
f, a = ax_(6.8, 2.2, 1.45, .34, .3, .2)
yy = -np.arange(len(CO)) * 1.0
a.axvspan(45, 50, color="#f3f3f3", zorder=0); a.axvline(50, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
for yi, (k, _) in zip(yy, CO):
    sp, md = PR[k]["spectrum"], PR[k]["metadata"]
    a.plot([sp, md], [yi, yi], color="#c8c8c8", lw=2.2, solid_capstyle="round", zorder=2)
    a.scatter([sp], [yi], s=26, color=BLUE, edgecolor="white", lw=.5, zorder=3); a.scatter([md], [yi], s=26, color=ORANGE, edgecolor="white", lw=.5, zorder=3)
    lo, hi = (sp, md) if sp <= md else (md, sp); ls_, hs = ("spectrum", "metadata") if sp <= md else ("metadata", "spectrum")
    if 50 < lo < 55:  # a label left of the dot would sit on the chance line: put it above the dot
        a.text(lo, yi + .22, f"{lo:.1f}", va="bottom", ha="center", fontsize=5.8, color=BLUE if ls_ == "spectrum" else ORANGE, zorder=5)
    else:
        a.text(lo - 1.0, yi, f"{lo:.1f}", va="center", ha="right", fontsize=5.8, color=BLUE if ls_ == "spectrum" else ORANGE, zorder=5, bbox=dict(fc="white", ec="none", pad=.4))
    a.text(hi + 1.0, yi, f"{hi:.1f}", va="center", ha="left", fontsize=5.8, color=BLUE if hs == "spectrum" else ORANGE)
a.set(xlim=(40, 106), ylim=(yy[-1] - .6, yy[0] + .6), xlabel="Balanced accuracy (%); 50 = no cue (shaded: below chance)")
a.set_yticks(yy, [n for _, n in CO]); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); a.set_xticks([40, 50, 60, 70, 80, 90, 100]); a.grid(True, axis="x")
a.legend([Line2D([], [], color=BLUE, marker="o", lw=0, ms=4.5), Line2D([], [], color=ORANGE, marker="o", lw=0, ms=4.5)], ["Spectrum", "File data"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1, columnspacing=1.2, borderaxespad=.1)
save(f, "probe")

# 4 published localizers as a clustered column chart; TriaLoc whiskers = SD over seeds; TruFor and PSCC-Net at full size (Table S4)
E = [("SAGI-D", "sagi_sp", "test"), ("DEFACTO", "defacto", "test"), ("CASIA\ntampered\u1d43", "casia_tp", "test"),
     ("SAGI-D,\nOpenImages", "sagi_oi_sp", "extra"), ("SAGI-D,\nHD-Painter", "sagi_hdpainter", "extra"), ("SAGI-D,\nregen.\u1d47", "sagi_fr", "extra")]
pm = lambda v, d=1: f"{v[0]:.{d}f} $\\pm$ {v[1]:.{d}f}"
MC = {"TriaLoc-384": BLUE, "TriaLoc + bands": "#84b9f3", "TriaLoc-640": ORANGE, "TruFor": AQUA, "PSCC-Net": GRAY}
def columns(name, rows, ylabel, ylim, yt, w, sep=None, base=0):
    f, a = ax_(w, 1.95, .42, .5, .05, .06); M = list(MC); bw = .16
    for r, (lab, vals) in enumerate(rows):
        for q, m in enumerate(M):
            v = vals[m]; x = r + (q - 2) * bw; mean = v[0]
            a.bar([x], [mean - base], bottom=base, width=bw * .92, color=MC[m], lw=0, zorder=2)
            if abs(mean - base) < .005: a.plot([x - bw * .46, x + bw * .46], [base, base], color=MC[m], lw=2.2, zorder=5)
            if m.startswith("TriaLoc"): a.errorbar([x], [mean], yerr=[v[1]], color=INK, lw=0, elinewidth=.6, capsize=1.2, zorder=3)
    if base: a.axhline(base, color=INK, lw=.6, zorder=4)
    if sep is not None: a.axvline(sep, color="#999999", lw=.6, ls=(0, (3, 2))); a.text(sep + .05, ylim[1], "evaluation only", fontsize=5.8, color=MUTE, va="top")
    a.set(xlim=(-.5, len(rows) - .5), ylim=ylim, ylabel=ylabel); a.set_yticks(yt); a.set_xticks(range(len(rows)), [lab for lab, _ in rows], fontsize=6); a.tick_params(axis="x", length=0); a.grid(True, axis="y")
    save(f, name)
rows = []
for lab, e, t in E:
    k = f"{t}/iou/{e}"; v = {"TriaLoc-384": s2[k]["encoder"], "TriaLoc + bands": s1[k]["bands"], "TriaLoc-640": s2[k]["encoder640"],
                             "TruFor": [C1["trufor"][s]["iou/" + e] for s in ("native", "s384")], "PSCC-Net": [C2["pscc"][s]["iou/" + e] for s in ("native", "s384")]}
    check("localizers", " & ".join([pm(v["TriaLoc-384"]), pm(v["TriaLoc + bands"]), pm(v["TriaLoc-640"])] + [f"{x:.1f}" for x in v["TruFor"] + v["PSCC-Net"]]))
    rows.append((lab, v))
columns("loc_iou", rows, "Pooled IoU (%)", (0, 80), [0, 20, 40, 60, 80], 4.1, sep=2.5)
rows = []
for lab, e, t in E[:4]:
    v = {m: B[m]["auc"][e] for m in ("TriaLoc-384", "TriaLoc + bands", "TriaLoc-640")}
    v.update({m: [L[m][s]["auc"][e] for s in ("native", "s384")] for m in ("TruFor", "PSCC-Net")})
    check("localizers", " & ".join([pm(v[m], 2) for m in ("TriaLoc-384", "TriaLoc + bands", "TriaLoc-640")] + [f"{x:.2f}" for x in v["TruFor"] + v["PSCC-Net"]]))
    rows.append((lab, v))
columns("loc_auc", rows, "AUC, edited vs. unedited", (.4, 1.0), [.4, .5, .6, .7, .8, .9, 1.0], 2.65, sep=2.5, base=.5)
from matplotlib.patches import Patch
f = plt.figure(figsize=(6.8, .19))
f.legend([Patch(fc=c, ec="none") for c in MC.values()], list(MC), loc="center", ncol=5, handlelength=1.3, columnspacing=1.6, fontsize=6.8)
save(f, "legend_loc")
print("all plotted values match the tables")
