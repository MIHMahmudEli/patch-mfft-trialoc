"""Independent check of the training-curve figure (Fig. training) and the statements about it, from the training histories
stored with each run in the Hub repository MohsinElis/patch-mfft-tampering-checkpoints
(runs_v2/<job>/metrics/metrics.csv and runs_v3/s3_<arch>_s<seed>/metrics/metrics.csv; local copies in results_v2/ and
results_v3/runs/ are byte-identical up to line endings).

Checks: (1) every plotted series in figure_data.json equals the stored history; (2) the tested checkpoint is the epoch of the
best validation macro-F1 (results.json best_val_macro_f1 / best_epoch); (3) prints the numbers quoted in the text.
Writes training_curves_verified.json.
"""
import csv
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; P = H.parent
F = json.loads((H / "figure_data.json").read_text())
K = ("train_loss", "train_acc", "val_macro_f1")
ARCH = {"TriaLoc-384": "encoder", "TriaLoc + bands": "bands", "TriaLoc-640": "encoder640"}


def read(p):
    return [{k: float(v) for k, v in r.items() if v not in ("", None)} for r in csv.DictReader(open(p))]


out = {"first": {}, "second": {}}
for n, o in F["first"].items():
    h = read(P / "results_v2" / o["job"] / "metrics" / "metrics.csv"); R = json.loads((P / "results_v2" / o["job"] / "results.json").read_text())
    v = np.array([r["val_macro_f1"] for r in h]); a = [r["train_acc"] for r in h]
    for k in K: assert np.allclose([r[k] for r in h], o["history"][k]), (n, k)
    assert len(h) == 20 and abs(v.max() - R["best_val_macro_f1"]) < 1e-9, n
    out["first"][n] = {"job": o["job"], "final_train_acc": a[-1], "best_epoch": int(v.argmax()) + 1, "best_val_f1": float(v.max()), "drop_to_last": float(v.max() - v[-1])}
for n, o in F["second"].items():
    out["second"][n] = []
    for i, s in enumerate((42, 123, 456)):
        d = P / "results_v3" / "runs" / f"s3_{ARCH[n]}_s{s}"; h = read(d / "metrics" / "metrics.csv"); R = json.loads((d / "results.json").read_text())
        v = np.array([r["val_macro_f1"] for r in h])
        for k in K: assert np.allclose([r[k] for r in h], o["history"][k][i]), (n, s, k)
        assert len(h) == 20 and R["best_epoch"] == int(v.argmax()) + 1, (n, s)
        out["second"][n].append({"seed": s, "final_train_acc": h[-1]["train_acc"], "best_epoch": R["best_epoch"], "best_val_f1": float(v.max()), "drop_to_last": float(v.max() - v[-1])})
(H / "training_curves_verified.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
PM = [n for n in out["first"] if n.startswith("Patch-MFFT")]; BL = [n for n in out["first"] if n not in PM]; f = out["first"]
sec = [r for v in out["second"].values() for r in v]
print("21 runs: plotted series equal the stored histories; tested checkpoint = best validation epoch")
print(f"Patch-MFFT: final train acc >= {min(f[n]['final_train_acc'] for n in PM):.2f}, best epochs {sorted(f[n]['best_epoch'] for n in PM)}, "
      f"drop {min(f[n]['drop_to_last'] for n in PM):.2f}-{max(f[n]['drop_to_last'] for n in PM):.2f}")
print(f"Baselines: max drop {max(f[n]['drop_to_last'] for n in BL):.2f}; above 97% train acc: {sum(f[n]['final_train_acc'] > 97 for n in BL)} of {len(BL)}; "
      f"FreqDetect {f['FreqDetect']['final_train_acc']:.1f}, SimpleCNN {f['SimpleCNN']['final_train_acc']:.1f}")
print(f"TriaLoc: final train acc {min(r['final_train_acc'] for r in sec):.2f}-{max(r['final_train_acc'] for r in sec):.2f}, drop {min(r['drop_to_last'] for r in sec):.2f}-"
      f"{max(r['drop_to_last'] for r in sec):.2f}, seed spread of best val F1 <= {max(max(r['best_val_f1'] for r in v) - min(r['best_val_f1'] for r in v) for v in out['second'].values()):.2f}")
