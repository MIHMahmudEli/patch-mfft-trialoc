"""Full-width tables of the Results section, written only from analysis.json, the comparison files and figure_data.json."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; T = H.parent / "tables" / "results"; T.mkdir(parents=True, exist_ok=True); J = lambda p: json.loads((H.parent / p).read_text())
AN, C1, C2, F = J("results_v2/analysis.json"), J("results_v3/comparison.json"), J("results_v3/comparison_640_pscc.json"), J("analysis/figure_data.json")
R, A, B, L = AN["runs"], F["first"], F["second"], F["localizers"]
ci = lambda v, d=1: "[" + ", ".join(f"{x:.{d}f}".replace("-", "$-$") for x in v) + "]"
sg = lambda x, d=2: f"{x:+.{d}f}".replace("-", "$-$"); p_ = lambda p: "$<$0.001" if p < .001 else f"{p:.3f}"
pm = lambda v, d=1: f"{v[0]:.{d}f} $\\pm$ {v[1]:.{d}f}"; mc = lambda n, s, a="c": f"\\multicolumn{{{n}}}{{{a}}}{{{s}}}"; b = lambda s: f"\\textbf{{{s}}}"; it = lambda s: f"\\textit{{{s}}}"
def write(name, spec, rows):
    x = "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + spec + "@{}}\n\\toprule\n"
    for r in rows: x += (r if isinstance(r, str) else " & ".join(r) + " \\\\") + "\n"
    (T / f"{name}.tex").write_text(x + "\\bottomrule\n\\end{tabular*}\n", encoding="utf-8")
SP = "\\addlinespace"; MID = "\\midrule"; ncol = lambda n, s: mc(n, it(s), "@{}l") + " \\\\"

# main
W = [[b("Model"), b("Params (M)"), b("Accuracy") + " [95\\% CI]", b("Macro-F1") + " [95\\% CI]", b("AUC"), b("ECE"), "$p_{\\mathrm{Holm}}$", b("ms / image"), b("images / s")], MID, ncol(9, "Patch-MFFT")]
for i, (n, o) in enumerate(A.items()):
    if i == 3: W += [SP, ncol(9, "Baselines, pre-trained")]
    if i == 10: W += [SP, ncol(9, "Baselines, trained from random initialization")]
    r = R[o["job"]]; e = r["efficiency"]; q = r.get("vs_ref", {}).get("mcnemar_p_holm")
    W.append([n, f"{r['n_params'] / 1e6:.2f}", f"{r['test']['accuracy']:.2f} {ci(r['ci95']['accuracy'])}", f"{r['test']['macro_f1']:.2f} {ci(r['ci95']['macro_f1'])}", f"{o['auc_macro']:.3f}", f"{o['ece']:.1f}",
              "ref." if q is None else p_(q), f"{e['latency_ms_bs1_fp32']:.1f}", f"{e['throughput_img_s_bs32_fp32']:,.0f}"])
write("main", "l r c c c r r r r", W)

# localization, seed 42, and seeds
V = {"Tiny": "pmfft_tiny_s42", "Base": "pmfft_base_s42", "Large": "pmfft_large_wu_s42"}
W = [["", mc(3, b("Real edits")), mc(3, b("Synthetic edits")), "", b("Predicted /")], "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", [b("Variant")] + [f"{nm} ({R['pmfft_base_s42']['by_source'][s]['n']:,})" for nm, s in (("CASIA", "casia_tp"), ("DEFACTO", "defacto"))] + ["Pooled [95\\% CI]"] + [f"{nm} ({R['pmfft_base_s42']['by_source'][s]['n']:,})" for nm, s in (("Splice", "synthetic_splice"), ("Inpainting", "synthetic_inpaint"))] + ["Pooled [95\\% CI]", b("All edits"), b("true area") + "$^{a}$"], MID]
for v, j in V.items():
    r = R[j]; s = r["by_source"]; W.append([v] + [f"{s[k]['iou_pooled']:.1f}" for k in ("casia_tp", "defacto")] + [f"{r['iou_pooled_real']:.2f} {ci(r['ci95']['iou_real'])}"] + [f"{s[k]['iou_pooled']:.1f}" for k in ("synthetic_splice", "synthetic_inpaint")] +
        [f"{r['iou_pooled_synthetic']:.2f} {ci(r['ci95']['iou_synthetic'])}", f"{r['test']['iou_pooled_class2']:.2f}", f"{r['pred_to_gt_area_real']:.1f}"])
write("localization", "l r r c r r c r r", W)
W = [[b("Variant"), b("Seeds")] + [b(x) for x in ("Accuracy", "Macro-F1", "ECE", "IoU, real edits", "IoU, synthetic edits")], MID]
for v, s in AN["seeds"].items():
    W.append([v, str(s["n"])] + [f"{s[k]['mean']:.1f} $\\pm$ {s[k]['sd']:.1f} [{s[k]['min']:.1f}, {s[k]['max']:.1f}]" for k in ("accuracy", "macro_f1", "ece", "iou_real", "iou_synthetic")])
write("seeds", "l c c c c c c", W)

# area
Q = {"Average": "abl_pool_avg", "SMG (mean $\\Vert$ max)": "pmfft_base_s42", "Max": "abl_pool_max"}; K = [k for k, x in enumerate(R["pmfft_base_s42"]["area"]) if x["n"]]; X = [R["pmfft_base_s42"]["area"][k] for k in K]
nr = sum(x["group"] == "real" for x in X); assert (nr, len(X)) == (4, 6)
W = [["", mc(8, b("Real edits, area (\\%)")), mc(4, b("Synthetic edits, area (\\%)"))], "\\cmidrule(lr){2-9}\\cmidrule(l){10-13}", [""] + [mc(2, f"{x['bin']} ($n = {x['n']}$)") for x in X],
     "".join(f"\\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(6)), [b("Pooling")] + ["Rec.", "IoU"] * 6, MID]
for n, j in Q.items(): W.append([n] + [f"{R[j]['area'][k][m]:.1f}" for k in K for m in ("recall", "iou_pooled")])
write("area", "l" + " r" * 12, W)

# ablation
G = [("Pooling (Base: mean $\\Vert$ max)", [("Average", "abl_pool_avg"), ("Max", "abl_pool_max"), ("GeM", "abl_pool_gem"), ("Class token", "abl_pool_cls")]),
     ("Spectral input (Base: radial FFT bands)", [("2D DCT bands", "abl_transform_dct"), ("Haar DWT bands", "abl_transform_dwt"), ("Spatial only (no bands)", "abl_spatial_only")]),
     ("Attention (Base: FGA)", [("Without FGA", "abl_no_fga")]), ("Mask-loss weight (Base: $\\lambda = 0.5$)", [("$\\lambda = 0.2$", "abl_loss_w0.2"), ("$\\lambda = 2.0$", "abl_loss_w2.0")])]
def ab(n, j):
    r = R[j]; v = r.get("vs_ref"); c = lambda k: f"{sg(v['d_' + k])} {ci(v['d_' + k + '_ci'])}" if v else "ref."
    return [n, f"{r['test']['accuracy']:.2f}", f"{r['test']['macro_f1']:.2f}", c("macro_f1"), p_(v["mcnemar_p_holm"]) if v else "--", f"{r['iou_pooled_synthetic']:.2f}", c("iou_synthetic"), f"{r['iou_pooled_real']:.2f}", f"{r['test']['ece_15bins']:.1f}", f"{r['efficiency']['latency_ms_bs1_fp32']:.1f}"]
W = [[b("Variant"), b("Acc."), b("Macro-F1"), "$\\Delta$" + b("F1") + " [95\\% CI]", "$p_{\\mathrm{Holm}}$", b("IoU syn."), "$\\Delta$" + b("IoU syn.") + " [95\\% CI]", b("IoU real"), b("ECE"), b("ms")], MID, ab("Patch-MFFT Base", "pmfft_base_s42")]
for g, v in G: W += [SP, ncol(10, g)] + [ab("\\quad " + n, j) for n, j in v]
write("ablation", "l r r c r r c r r r", W)

# robustness, first study: one row per model and metric
D = [("JPEG 90", "jpeg_90"), ("JPEG 75", "jpeg_75"), ("JPEG 50", "jpeg_50"), ("Blur 1", "blur_1.0"), ("Blur 2", "blur_2.0"), ("Rescale 0.5", "rescale_0.5")]
W = [[b("Metric"), b("Variant"), b("Clean")] + [b(n) for n, _ in D], MID]
for i, (m, k) in enumerate((("Macro-F1", "macro_f1"), ("IoU, all edits", "iou_pooled_class2"), ("ECE", "ece_15bins"))):
    if i: W.append(SP)
    for q, (v, j) in enumerate(V.items()): W.append(["" if q else m, v, f"{R[j]['test'][k]:.1f}"] + [f"{R[j]['robustness'][d][k]:.1f}" for _, d in D])
write("robustness", "l l" + " r" * 7, W)

# held-out sources
W = [["", "", mc(2, b("Recall")), mc(3, b("Held-out images predicted as")), mc(2, b("IoU"))], "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-9}", [b("Held-out source"), "$n$", "Held out", "In training", "Authentic", "Generated", "Edited", "Held out", "In training"], MID]
for j, s, n in (("midjourney", "midjourney", "Midjourney"), ("dalle3", "dalle3", "DALL-E 3"), ("sd", "stable_diffusion", "Stable Diffusion"), ("inpainting", "defacto", "DEFACTO$^{a}$"), ("inpainting", "synthetic_inpaint", "Synthetic inpainting$^{a}$")):
    o = AN["logo"]["logo_holdout_" + j][s]; W.append([n, f"{o['n']:,}", f"{o['recall']:.1f}", f"{o['base_recall_mean']:.1f} [{o['base_recall_min']:.1f}, {o['base_recall_max']:.1f}]"] + [f"{x:.1f}" for x in o["pred_share"]] +
        ([f"{o['iou']:.1f}", f"{o['base_iou_mean']:.1f} [{o['base_iou_min']:.1f}, {o['base_iou_max']:.1f}]"] if "iou" in o else ["--", "--"]))
write("logo", "l r r c r r r r c", W)

# shortcut probe
P = J("results_v3/data_v3/audit_v3.json")["shortcut_probe_balanced_accuracy"]
CO = [("defacto vs other authentic (v2 situation)", "DEFACTO$^{a}$"), ("defacto vs COCO originals", "DEFACTO"), ("sagi_sp vs COCO originals", "SAGI-D"), ("sagi_sp/removeanything vs COCO originals", "Remove-Any."), ("sagi_sp/inpaintanything vs COCO originals", "Inpaint-Any."),
      ("sagi_sp/powerpaint vs COCO originals", "PowerPaint"), ("sagi_sp/brushnet vs COCO originals", "BrushNet"), ("casia_tp vs casia_au", "CASIA"), ("all edited vs all authentic", "All edits")]
W = [[b("Authentic images"), "Other"] + [mc(6, "COCO originals"), "CASIA", "All"], "\\cmidrule(lr){2-2}\\cmidrule(lr){3-8}\\cmidrule(lr){9-9}\\cmidrule(l){10-10}", [b("Edited images")] + [n for _, n in CO], MID]
for n, k in (("Spectrum", "spectrum"), ("File data", "metadata")): W.append([n] + [f"{P[c][k]:.1f}" for c, _ in CO])
write("probe", "l" + " c" * 9, W)

# Corpus B, TriaLoc variants
s1, s2 = C1["summary"], C2["summary"]; DB = [("Clean", "test"), ("JPEG 75", "test_jpeg_75"), ("JPEG 50", "test_jpeg_50"), ("Blur 1", "test_blur_1.0"), ("Blur 2", "test_blur_2.0"), ("Rescale 0.5", "test_rescale_0.5"), ("Noise 8$^{a}$", "test_noise_8.0")]
def block(keys, d=1):
    for k in keys: assert max(abs(x - y) for x, y in zip(s1[k]["encoder"], s2[k]["encoder"])) < 1e-6, k
    return [["TriaLoc-384"] + [pm(s2[k]["encoder"], d) for k in keys], ["TriaLoc + bands"] + [pm(s1[k]["bands"], d) for k in keys], ["TriaLoc-640"] + [pm(s2[k]["encoder640"], d) for k in keys], SP,
            ["$\\Delta$ bands"] + [sg(s1[k]["diff"], d) for k in keys], ["$\\Delta$ input size"] + [sg(s2[k]["diff"], d) for k in keys]]
write("trialoc_f1", "l" + " c" * 7, [[b("Macro-F1")] + [b(n) for n, _ in DB], MID] + block([k + "/macro_f1" for _, k in DB]))
S1 = [("Mfft-real", "test/acc/mfft_real"), ("Places365", "test/acc/places365"), ("CASIA", "test/acc/casia_au"), ("COCO", "test/acc/coco_au"), ("OpenImages$^{b}$", "extra/acc/openimages_au")]
S3 = [("CASIA", "test/acc/casia_tp"), ("DEFACTO", "test/acc/defacto"), ("SAGI-D", "test/acc/sagi_sp"), ("OpenImages$^{b}$", "extra/acc/sagi_oi_sp"), ("HD-Painter$^{b}$", "extra/acc/sagi_hdpainter"), ("Regenerated$^{b}$", "extra/acc/sagi_fr")]
write("trialoc_recall_auth", "l" + " c" * 5, [["", mc(5, b("Authentic images recognized as authentic"))], "\\cmidrule(l){2-6}", [b("Recall")] + [n for n, _ in S1], MID] + block([k for _, k in S1]))
write("trialoc_recall_edit", "l" + " c" * 6, [["", mc(6, b("Edited images recognized as edited"))], "\\cmidrule(l){2-7}", [b("Recall")] + [n for n, _ in S3], MID] + block([k for _, k in S3]))

# localizers
E = [("SAGI-D", "sagi_sp", "test", 1145), ("DEFACTO", "defacto", "test", 1153), ("CASIA tampered$^{a}$", "casia_tp", "test", 298), ("SAGI-D, OpenImages", "sagi_oi_sp", "extra", 1500), ("SAGI-D, HD-Painter", "sagi_hdpainter", "extra", 637), ("SAGI-D, regenerated$^{b}$", "sagi_fr", "extra", 1500)]
hd = [["", "", mc(3, b("Trained on Corpus B")), mc(2, b("TruFor")), mc(2, b("PSCC-Net"))], "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}", [b("Edited images"), "$n$", "TriaLoc-384", "TriaLoc + bands", "TriaLoc-640", "full size", "384 px", "full size", "384 px"], MID]
W = hd + [ncol(9, "Pooled IoU (\\%), test split")]
for i, (n, e, t, k) in enumerate(E):
    if i == 3: W += [SP, ncol(9, "Pooled IoU (\\%), evaluation-only sets")]
    W.append([n, f"{k:,}", pm(s2[f"{t}/iou/{e}"]["encoder"]), pm(s1[f"{t}/iou/{e}"]["bands"]), pm(s2[f"{t}/iou/{e}"]["encoder640"])] + [f"{C1['trufor'][s]['iou/' + e]:.1f}" for s in ("native", "s384")] + [f"{C2['pscc'][s]['iou/' + e]:.1f}" for s in ("native", "s384")])
W += [SP, ncol(9, "AUC, edited against unedited images$^{c}$")]
for n, e, t, k in E[:4]: W.append([n, f"{k:,}"] + [pm(B[m]["auc"][e], 2) for m in ("TriaLoc-384", "TriaLoc + bands", "TriaLoc-640")] + [f"{L[m][s]['auc'][e]:.2f}" for m in ("TruFor", "PSCC-Net") for s in ("native", "s384")])
write("localizers", "l r c c c r r r r", W)
for f in sorted(T.glob("*.tex")): print("==", f.name); print(f.read_text(encoding="utf-8"))
