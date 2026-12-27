"""Audit of corpus v3. Usage: python audit_v3.py DIR   (DIR holds manifest_v3.csv and spectra_v3.npz)

1. structure: counts, unique files, groups confined to one split, v2 test images still outside v3 train/val
2. masks: edited area, and change inside vs outside the mask against the untouched original
3. shortcuts: can cues that ignore the edit's location separate edited from authentic images?
   metadata probe = file format, size and aspect ratio; spectrum probe = 24-bin radial spectrum of the 384 px JPEG-95 input.
   Trained on the train split, scored on validation with balanced accuracy (50% = no cue).
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

D = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent
M = list(csv.DictReader(open(D / "manifest_v3.csv", encoding="utf-8")))
Z = np.load(D / "spectra_v3.npz"); SPEC = dict(zip(Z["id"].tolist(), Z["spec"]))
core = [r for r in M if r["split"] != "extra"]; out = {}

assert len({r["id"] for r in M}) == len(M), "duplicate image"
g = defaultdict(set)
for r in core: g[r["group"]].add(r["split"])
assert max(map(len, g.values())) == 1, "group crosses splits"
tab = defaultdict(Counter)
for r in M: tab[r["source"]][r["split"]] += 1
out["counts"] = {k: dict(v) for k, v in tab.items()}
out["class_counts"] = {s: dict(Counter(r["label"] for r in core if r["split"] == s)) for s in ("train", "val", "test")}
v2 = {i["id"] for i in json.loads((HERE.parent / "results_v2/pmfft_base_s42/manifest.json").read_text())["test_items"]}
out["v2_test_images_by_v3_split"] = dict(Counter(r["split"] for r in M if r["id"] in v2))
extra_g = {r["group"] for r in M if r["split"] == "extra"}
out["extra_groups_in_train_or_val"] = sum(1 for r in core if r["group"] in extra_g and r["split"] != "test")

def num(L, c): return np.array([float(r[c]) for r in L if r[c] not in ("", "None")])
def q(x): return [round(float(v), 4) for v in np.percentile(x, [5, 50, 95])] if len(x) else None
mk = defaultdict(list)
for r in M:
    if r["label"] == "2": mk[r["source"] + ("/" + r["tool"].split(":")[0] if "sagi" in r["source"] else "")].append(r)
out["masks_5_50_95_percentile"] = {k: {"n": len(L), "area": q(num(L, "area384")), "under_1pct": round(float((num(L, "area384") < .01).mean()), 3),
                                       "change_inside": q(num(L, "d_in")), "change_outside": q(num(L, "d_out")), "width": q(num(L, "w"))} for k, L in sorted(mk.items())}

FMT = {f: i for i, f in enumerate(sorted({r["fmt"] for r in M}))}
def feat(L, kind):
    if kind == "metadata": return np.array([[FMT[r["fmt"]], float(r["w"]), float(r["h"]), float(r["w"]) / float(r["h"])] for r in L])
    return np.stack([SPEC[r["id"]] for r in L])
def probe(a, b, kind):
    tr = [r for r in a + b if r["split"] == "train"]; va = [r for r in a + b if r["split"] == "val"]
    y = lambda L: np.array([r["label"] == "2" for r in L])
    m = HistGradientBoostingClassifier(random_state=0, class_weight="balanced").fit(feat(tr, kind), y(tr))
    return round(100 * balanced_accuracy_score(y(va), m.predict(feat(va, kind))), 1)
by = defaultdict(list)
for r in core: by[r["source"]].append(r)
au_all = [r for r in core if r["label"] == "0"]; coco = by["coco_au"]; old = [r for r in au_all if r["source"] != "coco_au"]
pairs = {"defacto vs COCO originals": (coco, by["defacto"]), "defacto vs other authentic (v2 situation)": (old, by["defacto"]),
         "sagi_sp vs COCO originals": (coco, by["sagi_sp"]), "casia_tp vs casia_au": (by["casia_au"], by["casia_tp"]),
         "all edited vs all authentic": (au_all, [r for r in core if r["label"] == "2"])}
for t in sorted({r["tool"].split(":")[0] for r in by["sagi_sp"]}):
    pairs[f"sagi_sp/{t} vs COCO originals"] = (coco, [r for r in by["sagi_sp"] if r["tool"].startswith(t)])
out["shortcut_probe_balanced_accuracy"] = {k: {kind: probe(a, b, kind) for kind in ("metadata", "spectrum")} for k, (a, b) in pairs.items()}
(D / "audit_v3.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
