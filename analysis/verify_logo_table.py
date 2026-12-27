"""Independent check of the held-out-source table (tables/results/logo.tex) from the per-image predictions of the Hub repository
MohsinElis/patch-mfft-tampering-checkpoints (runs_v2/logo_holdout_*/ and runs_v2/pmfft_base_s{42,123,456,789,999}/:
test_predictions.npz, manifest.json; local copies in results_v2/ are byte-identical).

Recall: share of the held-out source predicted as its true class. In training: mean [min, max] over the five Base seeds trained on
all sources, on the same images. IoU: pooled over the held-out edited images. Also checks that every run has the same test split
and prints the training class sizes quoted in the text. Fails on any mismatch. Writes logo_table_verified.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; V2 = H.parent / "results_v2"
ROWS = [("midjourney", "midjourney", "Midjourney"), ("dalle3", "dalle3", "DALL-E 3"), ("sd", "stable_diffusion", "Stable Diffusion"),
        ("inpainting", "defacto", "DEFACTO$^{a}$"), ("inpainting", "synthetic_inpaint", "Synthetic inpainting$^{a}$")]


def run(j):
    m = json.loads((V2 / j / "manifest.json").read_text()); z = np.load(V2 / j / "test_predictions.npz"); ti = m["test_items"]
    return {"counts": m["counts"], "idx": z["item_index"], "src": np.array([ti[i]["source"] for i in z["item_index"]]), "y": z["labels"],
            "p": z["probs"].argmax(1), "I": z["inter"].astype(float), "U": z["union"].astype(float)}


B = [run(f"pmfft_base_s{s}") for s in (42, 123, 456, 789, 999)]
tab = (H.parent / "tables/results/logo.tex").read_text(encoding="utf-8")
out, bad = {}, []
for j, s, nm in ROWS:
    r = run("logo_holdout_" + j)
    assert all((r["idx"] == b["idx"]).all() for b in B), "test split differs"
    sel = r["src"] == s; c = int(r["y"][sel][0]); x = np.array([100 * (b["p"][sel] == c).mean() for b in B])
    d = {"n": int(sel.sum()), "recall": float(100 * (r["p"][sel] == c).mean()), "pred_share": [float(100 * (r["p"][sel] == k).mean()) for k in range(3)],
         "base_recall": [float(x.mean()), float(x.min()), float(x.max())], "train_counts": r["counts"]["train"]}
    row = f"{nm} & {d['n']:,} & {d['recall']:.1f} & {x.mean():.1f} [{x.min():.1f}, {x.max():.1f}] & " + " & ".join(f"{v:.1f}" for v in d["pred_share"])
    if c == 2:
        q = np.array([100 * b["I"][sel].sum() / b["U"][sel].sum() for b in B]); d["iou"] = float(100 * r["I"][sel].sum() / r["U"][sel].sum())
        d["base_iou"] = [float(q.mean()), float(q.min()), float(q.max())]; row += f" & {d['iou']:.1f} & {q.mean():.1f} [{q.min():.1f}, {q.max():.1f}] \\\\"
    else:
        row += " & -- & -- \\\\"
    if row not in tab: bad.append(row)
    out[f"{j}/{s}"] = d
(H / "logo_table_verified.json").write_text(json.dumps({"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints"}, "rows": out,
                                                        "base_train_counts": B[0]["counts"]["train"]}, indent=1) + "\n", encoding="utf-8", newline="\n")
print(f"{len(ROWS) - len(bad)} of {len(ROWS)} rows of logo.tex reproduced exactly; same test split in all runs")
print("recall loss vs Base mean: " + ", ".join(f"{k.split('/')[1]} {v['base_recall'][0] - v['recall']:.1f}" for k, v in out.items()))
print("training size of the reduced class: " + ", ".join(f"{k.split('/')[0]} {v['train_counts']}" for k, v in out.items() if not k.endswith("synthetic_inpaint")),
      "| Base:", B[0]["counts"]["train"])
if bad:
    print("\n".join(bad)); sys.exit(1)
