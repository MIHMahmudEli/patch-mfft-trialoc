"""Flow (Sankey) diagram of the Corpus B test split: source -> predicted class, for TriaLoc-384 and TriaLoc-640.
Input : ../results_v3/runs/s3_encoder{,640}_s{42,123,456}/predictions_test.npz (per-image test predictions; identical to the
        Hugging Face copies under runs_v3/). Predicted class = argmax of the class probabilities, as in compute.py.
Output: ../figures/results/sankey_384.pdf, sankey_640.pdf, and sankey.json (all values shown or cited).
Flow width = images per seed, averaged over the three seeds; percentages = mean over seeds of the per-seed share."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

H = Path(__file__).resolve().parent; RUNS = H.parent / "results_v3" / "runs"; OUT = H.parent / "figures" / "results"
SEEDS = (42, 123, 456); MODELS = {"384": "s3_encoder", "640": "s3_encoder640"}
CLS = ["Authentic", "Generated", "Edited"]
COL = ["#28785c", "#2e68a0", "#c46e34"]          # class colors of Figure 1 (higD, fusD, lowD)
INK, MUTE = "#191919", "#666666"
NODES = [("Mfft-real", ["mfft_real"]), ("Places365", ["places365"]), ("CASIA authentic", ["casia_au"]), ("COCO originals", ["coco_au"]),
         ("Stable Diffusion", ["stable_diffusion"]), ("DALL-E 3", ["dalle3"]), ("Midjourney", ["midjourney"]),
         ("CASIA tampered", ["casia_tp"]), ("DEFACTO", ["defacto"]), ("SAGI-D", ["sagi_sp"])]
TRUE = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "text.color": INK, "pdf.fonttype": 42})

def flows(prefix):
    per = []
    for s in SEEDS:
        z = np.load(RUNS / f"{prefix}_s{s}" / "predictions_test.npz"); pred = z["probs"].argmax(1); src = z["source"]
        per.append(np.array([[np.sum(np.isin(src, ss) & (pred == c)) for c in range(3)] for _, ss in NODES], float))
    per = np.array(per)                                   # seeds x nodes x 3 (counts)
    n = per[0].sum(1); assert all((p.sum(1) == n).all() for p in per)
    pct = 100 * per / n[None, :, None]
    return n, per.mean(0), pct.mean(0), pct.std(0, ddof=1)

D = {}
for k, prefix in MODELS.items():
    n, cnt, m, sd = flows(prefix)
    D[k] = {"nodes": [nm for nm, _ in NODES], "n": n.tolist(), "mean_count": cnt.round(2).tolist(), "pct_mean": m.round(3).tolist(), "pct_sd": sd.round(3).tolist()}
# cross-check: the share predicted as the true class must equal the per-source recall in figure_data.json (compute.py)
F = json.loads((H / "figure_data.json").read_text())["second"]
for k, name in (("384", "TriaLoc-384"), ("640", "TriaLoc-640")):
    R = F[name]["recall"]
    for i, (nm, ss) in enumerate(NODES):
        if len(ss) == 1:
            assert abs(D[k]["pct_mean"][i][TRUE[i]] - R[f"test/{ss[0]}"][0]) < 1e-3, (k, nm)
(H / "sankey.json").write_text(json.dumps(D, indent=1))

def ribbon(a, x0, y0a, y0b, x1, y1a, y1b, color, alpha):
    xm = (x0 + x1) / 2
    v = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    c = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    a.add_patch(PathPatch(MPath(v, c), fc=color, ec="none", alpha=alpha, lw=0))

def draw(k, title):
    d = D[k]; cnt = np.array(d["mean_count"]); pct = np.array(d["pct_mean"]); n = np.array(d["n"])
    f = plt.figure(figsize=(3.4, 3.7)); a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    tot = n.sum(); gapL, gapR = .012, .03; top, bot = .93, .02
    sL = (top - bot - gapL * (len(n) - 1)) / tot
    right = cnt.sum(0); sR = (top - bot - gapR * 2) / tot
    xL, xR, w = .35, .80, .022
    # node positions
    yL, y = [], top
    for v in n: yL.append((y - v * sL, y)); y -= v * sL + gapL
    yR, y = [], top
    for v in right: yR.append((y - v * sR, y)); y -= v * sR + gapR
    offR = [r[1] for r in yR]
    for i in range(len(n)):
        y0 = yL[i][1]
        for c in range(3):
            h0, h1 = cnt[i, c] * sL, cnt[i, c] * sR
            if cnt[i, c] <= 0: continue
            wrong = c != TRUE[i]
            ribbon(a, xL + w, y0, y0 - h0, xR, offR[c], offR[c] - h1, COL[c], .55 if wrong else .28)
            if wrong and pct[i, c] >= 10:
                a.text(xL + w + .012, y0 - h0 / 2, f"{pct[i, c]:.1f}%", va="center", ha="left", fontsize=6.2, color=INK, fontweight="bold")
            y0 -= h0; offR[c] -= h1
        a.add_patch(Rectangle((xL, yL[i][0]), w, yL[i][1] - yL[i][0], fc=COL[TRUE[i]], ec="white", lw=.3))
        a.text(xL - .012, (yL[i][0] + yL[i][1]) / 2, f"{d['nodes'][i]} ({int(n[i]):,})", va="center", ha="right", fontsize=6.2, linespacing=1.1)
    for c in range(3):
        a.add_patch(Rectangle((xR, yR[c][0]), w, yR[c][1] - yR[c][0], fc=COL[c], ec="white", lw=.3))
        a.text(xR + w + .012, (yR[c][0] + yR[c][1]) / 2, f"{CLS[c]}\n{right[c]:,.0f}", va="center", ha="left", fontsize=6.4)
    a.text(xL + w / 2, .975, "Source (true class)", ha="center", fontsize=6.4, color=MUTE)
    a.text(xR + w / 2, .975, "Predicted class", ha="center", fontsize=6.4, color=MUTE)
    f.savefig(OUT / f"sankey_{k}.pdf", bbox_inches="tight", pad_inches=.02); plt.close(f)  # cropped: LaTeX scales each panel to half the text width

draw("384", "TriaLoc-384"); draw("640", "TriaLoc-640")
for k in D:
    i = D[k]["nodes"].index("COCO originals"); print(k, "COCO -> A/G/E %:", np.round(D[k]["pct_mean"][i], 1), "sd", np.round(D[k]["pct_sd"][i], 1))
