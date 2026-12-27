"""Table of corpus characteristics (tab:datasets), computed from the files of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (copies in this repository are byte-identical):

  data_v3/manifest_v3.csv                    per-image source, split, format, width, height and mask area (Corpus B
                                             and the evaluation-only sets); SHA-256 checked against data_v3/README.json
  data_v3/audit_v3.json                      per-source split counts, used as a cross-check
  runs_v2/pmfft_base_s789/manifest.json      Corpus A quotas (per-source totals) and its test items
  runs_v2/pmfft_base_s789/test_predictions.npz  mask_area = share of true-mask pixels at 384 x 384 for each test item

Writes corpus_table.json (every value with its source) next to this script and tables/results/corpus.tex.
Run from anywhere:  python corpus_table.py   (paths are relative to the repository root, the parent of this folder)
Percentiles: numpy defaults (linear interpolation). Edited area: the 384 x 384 mask target (column area384).
"""
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
P = H.parent
MAN = P / "results_v3/data_v3/manifest_v3.csv"
AUDIT = json.loads((P / "results_v3/data_v3/audit_v3.json").read_text())
README = json.loads((P / "results_v3/data_v3/README.json").read_text())
assert hashlib.sha256(MAN.read_bytes()).hexdigest() == README["manifest_sha256"], "manifest hash"
rows = list(csv.DictReader(MAN.open(encoding="utf-8")))
A = json.loads((P / "results_v2/pmfft_base_s789/manifest.json").read_text())
Z = np.load(P / "results_v2/pmfft_base_s789/test_predictions.npz")

by = collections.defaultdict(list)
for r in rows:
    by[r["source"]].append(r)
for s, L in by.items():   # cross-check with the audit
    for split, n in collections.Counter(r["split"] for r in L).items():
        assert AUDIT["counts"][s][split] == n, (s, split)


def pct(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 5)), float(np.median(v)), float(np.percentile(v, 95))]


stats = {}
for s, L in by.items():
    fmt = collections.Counter(r["fmt"] for r in L)
    d = {"n_corpus_b" if L[0]["split"] != "extra" else "n_eval": len(L),
         "splits": dict(collections.Counter(r["split"] for r in L)),
         "format_share_pct": {k: round(100 * v / len(L), 2) for k, v in fmt.most_common()},
         "longer_side_px_p5_med_p95": pct([max(int(r["w"]), int(r["h"])) for r in L])}
    ar = [100 * float(r["area384"]) for r in L if r["area384"]]
    if ar:
        d["edited_area_pct_p5_med_p95"] = pct(ar)
    stats[s] = d

# Corpus A: totals from the quotas, test counts from the test items, edited area from the true masks of the test split
qa = {k: v for c in A["quotas"].values() for k, v in c.items()}
ti = A["test_items"]
test_a = collections.Counter(t["source"] for t in ti)
test_a["synthetic"] = test_a.pop("synthetic_inpaint") + test_a.pop("synthetic_splice")
src = np.array([ti[i]["source"] for i in Z["item_index"]])
area_a = Z["mask_area"] * 100
syn = np.isin(src, ["synthetic_inpaint", "synthetic_splice"])
corpus_a = {"total": qa, "test": dict(test_a),
            "test_synthetic_inpaint": int((src == "synthetic_inpaint").sum()), "test_synthetic_splice": int((src == "synthetic_splice").sum()),
            "edited_area_pct_test": {"synthetic": pct(area_a[syn]), "defacto": pct(area_a[src == "defacto"])}}
assert sum(qa.values()) == 60000 and len(ti) == 8477

# facts used in the notes
mf = collections.Counter(r["path"].rsplit("/", 1)[1].split("_")[0].upper() for r in by["mfft_real"])
cat = collections.Counter(r["group"].split(":")[1].split("/")[0] for r in by["places365"])
dg = {r["group"] for r in by["defacto"]}; sg = {r["group"] for r in by["sagi_sp"]}; cg = {r["group"] for r in by["coco_au"]}
splits_of = collections.defaultdict(set)
for r in rows:
    if r["split"] != "extra":
        splits_of[r["group"]].add(r["split"])
auth = [r for s in ("mfft_real", "places365", "casia_au", "coco_au") for r in by[s]]
facts = {"mfft_real_name_prefix": dict(mf), "places365_categories": len(cat), "places365_per_category_min_max": [min(cat.values()), max(cat.values())],
         "places365_all_256x256": all(r["w"] == "256" and r["h"] == "256" for r in by["places365"]),
         "defacto_photographs": len(dg), "defacto_images": len(by["defacto"]), "sagi_sp_photographs": len(sg), "sagi_sp_images": len(by["sagi_sp"]),
         "defacto_sagi_shared_photographs": len(dg & sg), "coco_originals_of_defacto": len(cg & dg), "coco_originals_of_sagi_sp": len(cg & sg),
         "photographs_in_more_than_one_split": sum(len(v) > 1 for v in splits_of.values()),
         "authentic_jpeg_share_pct": round(100 * sum(r["fmt"] == "JPEG" for r in auth) / len(auth), 2),
         "casia_tp_copy_move_splicing": [sum(Path(r["path"]).name.startswith("Tp_S") for r in by["casia_tp"]),
                                         sum(Path(r["path"]).name.startswith("Tp_D") for r in by["casia_tp"])],
         "sagi_tools": {s: sorted({r["tool"].split(":")[0] for r in by[s]}) for s in ("sagi_sp", "sagi_oi_sp", "sagi_fr", "sagi_hdpainter")}}
out = {"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints", "manifest_sha256": README["manifest_sha256"]},
       "corpus_b_and_eval": stats, "corpus_a": corpus_a, "facts": facts}
(H / "corpus_table.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")

# ---------------------------------------------------------------- LaTeX
n = lambda x: f"{int(round(x)):,}"
def side(s):
    p5, m, p95 = stats[s]["longer_side_px_p5_med_p95"]
    return f"{n(m)} & (all)" if p5 == p95 else f"{n(m)} & [{n(p5)}, {n(p95)}]"
def area(v, mark=""):
    p5, m, p95 = v
    return f"{m:.1f} & [{p5:.1f}, {p95:.1f}]{mark}"
NA2 = r"\multicolumn{2}{c}{--}"
def row(name, content, fmt, s=None, ar=None, a_tot="--", a_test="--", b_tot="--"):
    sd = side(s) if s else NA2
    return f"{name} & {content} & {fmt} & {sd} & {ar or NA2} & {a_tot} & {a_test} & {b_tot} \\\\"
def nb(s): return n(stats[s].get("n_corpus_b", stats[s].get("n_eval")))
cls = lambda c: sum(stats[s]["n_corpus_b"] for s in c)
fs = lambda s, k: stats[s]["format_share_pct"].get(k, 0)

L = [r"\begin{tabularx}{\textwidth}{@{}l >{\raggedright\arraybackslash}X l r@{\,}l r@{\,}l r r r@{}}",
     r"\toprule",
     r" & & & \multicolumn{2}{c}{\textbf{Longer side}} & \multicolumn{2}{c}{\textbf{Edited area}} & \multicolumn{2}{c}{\textbf{Corpus A}} & \textbf{Corpus B} \\",
     r"\cmidrule(lr){8-9}\cmidrule(l){10-10}",
     r"\textbf{Source} & \textbf{Content} & \textbf{Format} & \multicolumn{2}{c}{\textbf{(px), median}} & \multicolumn{2}{c}{\textbf{(\%), median}} & \textbf{Total} & \textbf{Test} & \textbf{Total} \\",
     r"\midrule",
     rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{Class 0 -- authentic}}}} & \textit{{{n(qa['mfft_real'] + qa['places365'] + qa['casia_au'])}}} & \textit{{{n(test_a['mfft_real'] + test_a['places365'] + test_a['casia_au'])}}} & \textit{{{n(cls(['mfft_real', 'places365', 'casia_au', 'coco_au']))}}} \\",
     row("Mfft-real", r"Photographs$^{a}$", r"JPEG$^{b}$", "mfft_real", None, n(qa["mfft_real"]), n(test_a["mfft_real"]), nb("mfft_real")),
     row("Places365", r"Scene photographs$^{a}$", "JPEG", "places365", None, n(qa["places365"]), n(test_a["places365"]), nb("places365")),
     row(r"CASIA v2.0~\cite{dong2013casia}, authentic", "Authentic images", r"JPEG$^{b}$", "casia_au", None, n(qa["casia_au"]), n(test_a["casia_au"]), nb("casia_au")),
     row(r"COCO originals~\cite{lin2014coco}", r"Unedited originals of edits$^{c}$", "JPEG", "coco_au", None, "--", "--", nb("coco_au")),
     r"\addlinespace",
     rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{Class 1 -- fully AI-generated}}}} & \textit{{{n(qa['stable_diffusion'] + qa['dalle3'] + qa['midjourney'])}}} & \textit{{{n(test_a['stable_diffusion'] + test_a['dalle3'] + test_a['midjourney'])}}} & \textit{{{n(cls(['stable_diffusion', 'dalle3', 'midjourney']))}}} \\",
     row("Stable Diffusion", "Text-to-image outputs", "PNG", "stable_diffusion", None, n(qa["stable_diffusion"]), n(test_a["stable_diffusion"]), nb("stable_diffusion")),
     row("DALL-E 3", "Text-to-image outputs", "PNG", "dalle3", None, n(qa["dalle3"]), n(test_a["dalle3"]), nb("dalle3")),
     row("Midjourney", "Text-to-image outputs", "JPEG", "midjourney", None, n(qa["midjourney"]), n(test_a["midjourney"]), nb("midjourney")),
     r"\addlinespace",
     rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{Class 2 -- locally edited}}}} & \textit{{{n(qa['casia_tp'] + qa['defacto'] + qa['synthetic'])}}} & \textit{{{n(test_a['casia_tp'] + test_a['defacto'] + test_a['synthetic'])}}} & \textit{{{n(cls(['casia_tp', 'defacto', 'sagi_sp']))}}} \\",
     row(r"CASIA v2.0~\cite{dong2013casia}, tampered", "Splicing and copy-move", r"TIFF, JPEG$^{b}$", "casia_tp", area(stats["casia_tp"]["edited_area_pct_p5_med_p95"]), n(qa["casia_tp"]), n(test_a["casia_tp"]), nb("casia_tp")),
     row(r"DEFACTO~\cite{mahfoudi2019defacto}", r"Exemplar-based removal$^{c}$", "TIFF", "defacto", area(stats["defacto"]["edited_area_pct_p5_med_p95"], "$^{d}$"), n(qa["defacto"]), n(test_a["defacto"]), nb("defacto")),
     row("Synthetic edits (ours)", r"Splicing, simulated inpainting$^{e}$", "--", None, area(corpus_a["edited_area_pct_test"]["synthetic"]), n(qa["synthetic"]), n(test_a["synthetic"]), "--"),
     row(r"SAGI-D~\cite{giakoumoglou2025sagi}, spliced", r"Learned inpainting, four tools$^{c}$", "JPEG", "sagi_sp", area(stats["sagi_sp"]["edited_area_pct_p5_med_p95"]), "--", "--", nb("sagi_sp")),
     r"\midrule",
     rf"\textbf{{Total}} & & & & & & & \textbf{{{n(sum(qa.values()))}}} & \textbf{{{n(len(ti))}}} & \textbf{{{n(sum(stats[s]['n_corpus_b'] for s in stats if 'n_corpus_b' in stats[s]))}}} \\",
     r"\midrule",
     r"\multicolumn{10}{@{}l}{\textit{Evaluation-only sets (never used for training or model selection)}} \\",
     row("SAGI-D, OpenImages", "Learned inpainting, five tools", "JPEG", "sagi_oi_sp", area(stats["sagi_oi_sp"]["edited_area_pct_p5_med_p95"]), "--", "--", nb("sagi_oi_sp")),
     row(r"OpenImages originals~\cite{kuznetsova2020openimages}", "Unedited originals of edits", "PNG", "openimages_au", None, "--", "--", nb("openimages_au")),
     row("SAGI-D, HD-Painter", "Inpainting, unseen tool", "JPEG", "sagi_hdpainter", area(stats["sagi_hdpainter"]["edited_area_pct_p5_med_p95"]), "--", "--", nb("sagi_hdpainter")),
     row("SAGI-D, regenerated", "Fully regenerated, four tools", "JPEG", "sagi_fr", area(stats["sagi_fr"]["edited_area_pct_p5_med_p95"]), "--", "--", nb("sagi_fr")),
     r"\bottomrule",
     r"\end{tabularx}",
     "",
     r"\vspace{4pt}",
     r"\begin{minipage}{\textwidth}\scriptsize",
     r"-- : not applicable.",
     (rf"$^{{a}}$In Corpus B, Mfft-real file names indicate Pexels ({n(mf['PEXELS'])}), Pixabay ({n(mf['PIXABAY'])}) and Unsplash ({n(mf['UNSPLASH'])}); "
      rf"Places365 covers all {len(cat)} scene categories with {min(cat.values())} to {max(cat.values())} images each."),
     (rf"$^{{b}}$Mfft-real: ${fs('mfft_real', 'PNG'):.1f}\%$ PNG; CASIA authentic: ${fs('casia_au', 'BMP'):.1f}\%$ BMP; "
      rf"CASIA tampered: ${fs('casia_tp', 'TIFF'):.1f}\%$ TIFF, ${fs('casia_tp', 'JPEG'):.1f}\%$ JPEG."),
     (rf"$^{{c}}$Each DEFACTO and SAGI-D image is made from a different MSCOCO photograph, and the two sets share none; "
      rf"the COCO originals are the photographs of {n(len(cg & dg))} DEFACTO and {n(len(cg & sg))} SAGI-D images."),
     rf"$^{{d}}$The median is ${corpus_a['edited_area_pct_test']['defacto'][1]:.2f}\%$ on the test split of Corpus A.",
     rf"$^{{e}}$Test split of Corpus A: {n(corpus_a['test_synthetic_inpaint'])} simulated inpaintings and {n(corpus_a['test_synthetic_splice'])} splices.",
     r"\end{minipage}"]
(P / "tables/results/corpus.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("written corpus_table.json and tables/results/corpus.tex")
