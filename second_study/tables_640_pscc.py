"""LaTeX tables of the localizer and input-size comparisons, and the paired intervals against TruFor.

  python tables_640_pscc.py MANIFEST.csv TRUFOR_TEST_EXTRA.csv COMPARISON.json COMPARISON_640_PSCC.json TABLE_DIR
Writes localizers.tex, input_size.tex and results_v3/text_numbers_640.json.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "first_study"))
import settings as L
from huggingface_hub import hf_hub_download
M = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
T = {(r["id"], r["setting"]): r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
C, D = (json.load(open(p)) for p in sys.argv[3:5]); out = Path(sys.argv[5]); S, B = D["summary"], C["summary"]
for k, v in B.items():
    if k in S: assert np.allclose(v["encoder"], S[k]["encoder"]), k  # both comparisons give the same 384 px values
f = lambda d, k, a, n=1: f"${d[k][a][0]:.{n}f} \\pm {d[k][a][1]:.{n}f}$"
ROWS = (("SAGI-D", "sagi_sp", "test"), ("DEFACTO", "defacto", "test"), ("CASIA tampered$^{a}$", "casia_tp", "test"),
        ("SAGI-D, OpenImages", "sagi_oi_sp", "extra"), ("SAGI-D, HD-Painter", "sagi_hdpainter", "extra"), ("SAGI-D, regenerated$^{b}$", "sagi_fr", "extra"))
def write(name, begin, end, head, rows):
    (out / name).write_text(begin + "\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(r if r.startswith("\\") else r + " \\\\" for r in rows) + "\n\\bottomrule\n" + end + "\n", encoding="utf-8")
rows = ["\\multicolumn{9}{@{}l}{\\textit{Test split}} \\\\"]
for n, k, sp in ROWS:
    if k == "sagi_oi_sp": rows += ["\\addlinespace", "\\multicolumn{9}{@{}l}{\\textit{Evaluation-only sets}} \\\\"]
    q = f"{sp}/iou/{k}"; cnt = sum(r["source"] == k and r["split"] == sp for r in M.values())
    rows.append(" & ".join([n, f"{cnt:,}", f(S, q, "encoder"), f(B, q, "bands"), f(S, q, "encoder640")] + [f"{d[t]['iou/' + k]:.1f}" for d in (C["trufor"], D["pscc"]) for t in ("native", "s384")]))
write("localizers.tex", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l r c c c r r r r@{}}", "\\end{tabular*}",
      "& & \\multicolumn{3}{c}{\\textbf{Trained on our corpus}} & \\multicolumn{2}{c}{\\textbf{TruFor}} & \\multicolumn{2}{c}{\\textbf{PSCC-Net}} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}\n\\textbf{Edited images} & $n$ & TriaLoc-384 & TriaLoc-384 + bands & TriaLoc-640 & full size & 384 px & full size & 384 px", rows)
def row(n, k, d=1): return f"{n} & {f(S, k, 'encoder', d)} & {f(S, k, 'encoder640', d)} & ${S[k]['diff']:+.{d}f}$"
h = lambda t: ["\\addlinespace", f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{t}}}}} \\\\"]
rows = h("Macro-F1")[1:] + [row(n, k + "/macro_f1") for n, k in (("Clean", "test"), ("JPEG 75", "test_jpeg_75"), ("JPEG 50", "test_jpeg_50"), ("Blur 1", "test_blur_1.0"), ("Blur 2", "test_blur_2.0"), ("Rescale 0.5", "test_rescale_0.5"), ("Noise 8 (unseen)", "test_noise_8.0"))]
rows += h("Recall of the true class") + [row(n, k) for n, k in (("COCO originals", "test/acc/coco_au"), ("Mfft-real", "test/acc/mfft_real"), ("Places365", "test/acc/places365"), ("CASIA authentic", "test/acc/casia_au"), ("OpenImages originals", "extra/acc/openimages_au"),
         ("SAGI-D", "test/acc/sagi_sp"), ("DEFACTO", "test/acc/defacto"), ("CASIA tampered", "test/acc/casia_tp"), ("SAGI-D, OpenImages", "extra/acc/sagi_oi_sp"), ("SAGI-D, HD-Painter", "extra/acc/sagi_hdpainter"), ("SAGI-D, regenerated", "extra/acc/sagi_fr"))]
rows += h("AUC against unedited originals") + [row(n, k, 2) for n, k in (("SAGI-D", "test/auc/sagi_sp"), ("DEFACTO", "test/auc/defacto"), ("SAGI-D, OpenImages", "extra/auc/sagi_oi_sp"))]
write("input_size.tex", "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}l c c r@{}}", "\\end{tabular*}", "\\textbf{Measure} & \\textbf{TriaLoc-384} & \\textbf{TriaLoc-640} & $\\Delta$", rows)

tok, repo = L.hf_settings(L.load_env()[0]); Z = {}; N = {}; rng = np.random.default_rng(0)
for s in (42, 123, 456):
    for n in ("test", "extra"):
        z = dict(np.load(hf_hub_download(repo, f"runs_v3/s3_encoder640_s{s}/predictions_{n}.npz", token=tok))); o = np.argsort(z["item_id"]); Z[s, n] = {k: z[k][o] for k in ("item_id", "source", "inter", "union", "probs", "labels")}
for _, k, n in ROWS:
    m = Z[42, n]["source"] == k; ids = Z[42, n]["item_id"][m]; g = np.unique([M[i]["group"] for i in ids], return_inverse=True)[1]; K = g.max() + 1
    ti, tu = (np.array([float(T[i, "native"][c]) for i in ids]) for c in ("inter", "union")); I = [(Z[s, n]["inter"][m], Z[s, n]["union"][m]) for s in (42, 123, 456)]
    io = lambda w: np.mean([100 * (w @ a) / (w @ b) for a, b in I]) - 100 * (w @ ti) / (w @ tu)
    b = [io(np.bincount(rng.integers(0, K, K), minlength=K)[g].astype(float)) for _ in range(2000)]
    N[f"640-trufor {k}"] = [round(float(io(np.ones(len(g)))), 1), np.percentile(b, [2.5, 97.5]).round(1).tolist()]
p = [Z[s, "test"]["probs"].argmax(1)[Z[s, "test"]["source"] == "coco_au"] for s in (42, 123, 456)]
N["640 coco_au predicted auth/gen/edit"] = [round(float(np.mean([100 * (q == c).mean() for q in p])), 1) for c in range(3)]
q = [r for r in M.values() if r["label"] == "2" and r["split"] in ("test", "extra")]
N["share with a side above 640 px"] = {k: round(100 * float(np.mean([max(int(r["w"]), int(r["h"])) > 640 for r in q if r["source"] == k])), 1) for _, k, _s in ROWS}
(out.parent.parent / "results_v3" / "text_numbers_640.json").write_text(json.dumps(N, indent=1)); print(json.dumps(N, indent=1))
