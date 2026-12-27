"""LaTeX tables and text numbers of the second study. Everything is computed from saved per-image files.

  python tables_v3.py MANIFEST.csv TRUFOR_TEST_EXTRA.csv COMPARISON.json TABLE_DIR
"""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "first_study"))
import settings as L
from huggingface_hub import hf_hub_download
M = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
T = list(csv.DictReader(open(sys.argv[2], encoding="utf-8"))); C = json.load(open(sys.argv[3])); out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
tok, repo = L.hf_settings(L.load_env()[0]); S = C["summary"]; SEEDS = (42, 123, 456); N = {}
Z = {(a, s, n): dict(np.load(hf_hub_download(repo, f"runs_v3/s3_{a}_s{s}/predictions_{n}.npz", token=tok))) for a in ("bands", "encoder") for s in SEEDS for n in ("test", "extra")}
ms = lambda v: [round(float(np.mean(v)), 2), round(float(np.std(v, ddof=1)), 2)]
for a in ("bands", "encoder"):
    for src in ("coco_au", "mfft_real", "places365", "casia_au", "defacto", "casia_tp", "sagi_sp"):
        N[f"{a} {src} predicted as auth/gen/edit"] = [ms([100 * (Z[a, s, "test"]["probs"].argmax(1)[Z[a, s, "test"]["source"] == src] == k).mean() for s in SEEDS]) for k in range(3)]
    f1 = []
    for s in SEEDS:
        z = Z[a, s, "test"]; p, y = z["probs"].argmax(1), z["labels"]; f1.append([200 * ((p == k) & (y == k)).sum() / ((p == k).sum() + (y == k).sum()) for k in range(3)])
    N[f"{a} class F1"] = [ms([f[k] for f in f1]) for k in range(3)]
    for n, srcs in (("test", ("coco_au", "mfft_real", "places365", "casia_au")), ("extra", ("openimages_au",))):
        for src in srcs:
            N[f"{a} false mask % {src}"] = ms([100 * ((lambda z, m: (z["union"][m] - z["mask_area"][m] * 384 ** 2 + z["inter"][m]).mean() / 384 ** 2)(Z[a, s, n], Z[a, s, n]["source"] == src)) for s in SEEDS])
    e = {src: ms([100 * ((lambda z, m: (z["union"][m] - z["mask_area"][m] * 384 ** 2 + z["inter"][m]).sum() / (z["mask_area"][m] * 384 ** 2).sum())(Z[a, s, "test"], Z[a, s, "test"]["source"] == src)) for s in SEEDS]) for src in ("defacto", "casia_tp", "sagi_sp")}
    N[f"{a} predicted/true area %"] = e
# interval of TruFor IoU and of encoder minus TruFor, resampling source groups
rng = np.random.default_rng(0); t = {(r["id"], r["setting"]): r for r in T}
for src, n in (("defacto", "test"), ("casia_tp", "test"), ("sagi_sp", "test"), ("sagi_oi_sp", "extra"), ("sagi_hdpainter", "extra"), ("sagi_fr", "extra")):
    z = Z["encoder", 42, n]; m = z["source"] == src; ids = z["item_id"][m]; g = np.unique([M[i]["group"] for i in ids], return_inverse=True)[1]
    ti, tu = (np.array([float(t[i, "native"][c]) for i in ids]) for c in ("inter", "union")); B = []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)[g]
        tr = 100 * (w * ti).sum() / (w * tu).sum()
        en = np.mean([100 * (w * Z["encoder", s, n]["inter"][m]).sum() / (w * Z["encoder", s, n]["union"][m]).sum() for s in SEEDS]); B.append((tr, en, en - tr))
    N[f"CI {src}"] = {k: np.percentile([b[j] for b in B], [2.5, 97.5]).round(1).tolist() for j, k in enumerate(("trufor", "encoder", "encoder-trufor"))} | {"n": int(m.sum())}
for s in ("casia_tp",):
    for k in ("exact", ""):
        X = [r for r in T if r["source"] == s and r["setting"] == "native" and r["seen_in_training"] == k]; N[f"trufor {s} seen={k!r}"] = [len(X), round(100 * sum(int(r["inter"]) for r in X) / sum(int(r["union"]) for r in X), 1)]
(out.parent.parent / "results_v3" / "text_numbers.json").write_text(json.dumps(N, indent=1)); print(json.dumps(N))

f = lambda k, a, d=1: f"${S[k][a][0]:.{d}f} \\pm {S[k][a][1]:.{d}f}$"
def tab(name, spec, head, rows):
    (out / name).write_text("\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}" + spec + "@{}}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(r if r.startswith("\\") else r + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular*}\n", encoding="utf-8")
def dl(k): return f"${S[k]['diff']:+.1f}$" if abs(S[k]["diff"]) >= .05 else "$0.0$"
H = "\\textbf{Measure} & \\textbf{+ bands} & \\textbf{TriaLoc} & $\\Delta$"
rows = ["\\multicolumn{4}{@{}l}{\\textit{Macro-F1}} \\\\", *[f"{n} & {f(k + '/macro_f1', 'bands')} & {f(k + '/macro_f1', 'encoder')} & {dl(k + '/macro_f1')}" for n, k in
        (("Clean", "test"), ("JPEG 75", "test_jpeg_75"), ("JPEG 50", "test_jpeg_50"), ("Blur 1", "test_blur_1.0"), ("Blur 2", "test_blur_2.0"), ("Rescale 0.5", "test_rescale_0.5"), ("Noise 8 (unseen)", "test_noise_8.0"))],
        "\\addlinespace", "\\multicolumn{4}{@{}l}{\\textit{Pooled IoU}} \\\\", *[f"{n} & {f('test/iou/' + k, 'bands')} & {f('test/iou/' + k, 'encoder')} & {dl('test/iou/' + k)}" for n, k in (("SAGI-D", "sagi_sp"), ("DEFACTO", "defacto"), ("CASIA tampered", "casia_tp"))],
        "\\addlinespace", "\\multicolumn{4}{@{}l}{\\textit{Recall of the true class}} \\\\", *[f"{n} & {f('test/acc/' + k, 'bands')} & {f('test/acc/' + k, 'encoder')} & {dl('test/acc/' + k)}" for n, k in
        (("COCO originals", "coco_au"), ("Mfft-real", "mfft_real"), ("Places365", "places365"), ("CASIA authentic", "casia_au"), ("SAGI-D", "sagi_sp"), ("DEFACTO", "defacto"), ("CASIA tampered", "casia_tp"))]]
tab("bands_vs_encoder.tex", "l c c r", H, rows)
# localizers.tex is written by tables_640_pscc.py
