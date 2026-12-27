"""Table of the splits of Corpus B (tab:corpus_b), from data_v3/manifest_v3.csv of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (the local copy is byte-identical; its SHA-256 is checked against
data_v3/README.json).

Checks: every split equals the group hash of second_study/data_v3_body.py (split_of), each group lies in one split,
the counts equal data_v3/audit_v3.json. Writes corpus_b_splits.json and ../tables/results/corpus_b.tex.
"""
import collections
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
P = H.parent
MAN = P / "results_v3/data_v3/manifest_v3.csv"
README = json.loads((P / "results_v3/data_v3/README.json").read_text())
AUDIT = json.loads((P / "results_v3/data_v3/audit_v3.json").read_text())
assert hashlib.sha256(MAN.read_bytes()).hexdigest() == README["manifest_sha256"], "manifest hash"
rows = [r for r in csv.DictReader(MAN.open(encoding="utf-8")) if r["split"] != "extra"]
SPLITS = ("train", "val", "test")


def split_of(group):  # identical to second_study/data_v3_body.py and first_study/pipeline_v2.py
    u = int(hashlib.sha1((group + "|split42").encode()).hexdigest()[:12], 16) / float(16 ** 12)
    return "train" if u < 0.70 else ("val" if u < 0.85 else "test")


assert all(split_of(r["group"]) == r["split"] for r in rows), "split hash"
gsplit = collections.defaultdict(set)
for r in rows:
    gsplit[r["group"]].add(r["split"])
assert all(len(v) == 1 for v in gsplit.values()), "group in more than one split"

CLASSES = [("Class 0 -- authentic", [("Mfft-real", "mfft_real"), ("Places365", "places365"), ("CASIA v2.0, authentic", "casia_au"), ("COCO originals", "coco_au")]),
           ("Class 1 -- fully AI-generated", [("Stable Diffusion", "stable_diffusion"), ("DALL-E 3", "dalle3"), ("Midjourney", "midjourney")]),
           ("Class 2 -- locally edited", [("CASIA v2.0, tampered", "casia_tp"), ("DEFACTO", "defacto"), ("SAGI-D, spliced", "sagi_sp")])]
cnt = collections.Counter((r["source"], r["split"]) for r in rows)
for (s, sp), n in cnt.items():
    assert AUDIT["counts"][s][sp] == n, (s, sp)
img = collections.Counter(r["split"] for r in rows)
grp = collections.Counter(next(iter(v)) for v in gsplit.values())
casia = collections.Counter(r["group"] for r in rows if r["source"] == "casia_tp")
big, nbig = casia.most_common(1)[0]
out = {"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints", "file": "data_v3/manifest_v3.csv",
                   "manifest_sha256": README["manifest_sha256"]},
       "per_source": {s: {sp: cnt[(s, sp)] for sp in SPLITS} for _, L in CLASSES for _, s in L},
       "images": dict(img), "groups": dict(grp),
       "image_share_pct": {k: round(100 * img[k] / sum(img.values()), 1) for k in SPLITS},
       "group_share_pct": {k: round(100 * grp[k] / sum(grp.values()), 1) for k in SPLITS},
       "casia_tampered_largest_group": {"images": nbig, "of": sum(casia.values()), "split": split_of(big)}}
(H / "corpus_b_splits.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")

n = lambda x: f"{x:,}"
L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l r r r r@{}}", r"\toprule",
     r"\textbf{Source} & \textbf{Train} & \textbf{Val.} & \textbf{Test} & \textbf{Total} \\", r"\midrule"]
for i, (title, srcs) in enumerate(CLASSES):
    if i:
        L.append(r"\addlinespace")
    c = [sum(cnt[(s, sp)] for _, s in srcs) for sp in SPLITS]
    L.append(rf"\textit{{{title}}} & " + " & ".join(rf"\textit{{{n(x)}}}" for x in c + [sum(c)]) + r" \\")
    for name, s in srcs:
        c = [cnt[(s, sp)] for sp in SPLITS]
        L.append(f"{name} & " + " & ".join(n(x) for x in c + [sum(c)]) + r" \\")
L.append(r"\midrule")
L.append(r"\textbf{Total} & " + " & ".join(rf"\textbf{{{n(img[sp])}}}" for sp in SPLITS) + rf" & \textbf{{{n(sum(img.values()))}}} \\")
L.append(r"Share of images (\%) & " + " & ".join(f"{out['image_share_pct'][sp]:.1f}" for sp in SPLITS) + r" & 100 \\")
L.append(rf"Share of groups (\%)$^{{a}}$ & " + " & ".join(f"{out['group_share_pct'][sp]:.1f}" for sp in SPLITS) + r" & 100 \\")
L += [r"\bottomrule", r"\end{tabular*}", "", r"\vspace{3pt}", r"\begin{minipage}{\columnwidth}\scriptsize",
      rf"$^{{a}}${n(sum(grp.values()))} groups of related images; the target proportions are 70/15/15.", r"\end{minipage}"]
(P / "tables/results/corpus_b.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("written corpus_b_splits.json and tables/results/corpus_b.tex")
