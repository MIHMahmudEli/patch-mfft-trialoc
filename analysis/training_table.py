"""Table of training configurations (tab:training), read from the configuration stored with every run in the Hub
repository MohsinElis/patch-mfft-tampering-checkpoints (local copies are byte-identical):

  runs_v2/<job>/config.json, metrics/metrics.csv, results.json      first study  -> results_v2/<job>/
  runs_v3/<job>/config.json, metrics/metrics.csv, results.json      second study -> results_v3/runs/<job>/

Learning rate, batch size, accumulation steps, seeds, epochs, weight decay, minimum learning rate, label smoothing, loss
weight, clipping, mixed precision and warm-up come from config.json. Initialization and input size are not stored there;
they are set in code: first_study/pipeline_v2.py (build_baseline: torchvision weights="DEFAULT", OpenCLIP
pretrained="openai", BaselineWrapper resizes to 224; FreqDetect, SimpleCNN and Patch-MFFT run at 384 from random
initialization) and pilot/pilot_jobs.py (HybridMFFT: ImageNet EfficientNet-B0 encoder at the job's input size).

Checks: all seeds of a model share every setting; every reported run completed all epochs and has results.json.
Writes training_table.json and ../tables/results/training.tex.
"""
import csv
import json
from pathlib import Path

H = Path(__file__).resolve().parent
P = H.parent
DIRS = {"runs_v2": P / "results_v2", "runs_v3": P / "results_v3" / "runs"}


def load(ns, job):
    d = DIRS[ns] / job
    c = json.loads((d / "config.json").read_text())
    ep = len(list(csv.DictReader((d / "metrics" / "metrics.csv").open())))
    r = json.loads((d / "results.json").read_text()) if (d / "results.json").is_file() else None
    return c, ep, r, d


def setting(c):
    j, k = c["job"], c["config"]
    lr = tuple(c["lr_groups"]) if c.get("lr_groups") else (c.get("learning_rate", k["learning_rate"]),)
    return {"lr": lr, "batch": (j["batch_size"], j["accum_steps"]), "size": j.get("size", k["img_size"]),
            "warmup_epochs": int(j.get("warmup_epochs", 0)), "epochs": k["num_epochs"], "weight_decay": k["weight_decay"],
            "min_lr": k["min_lr"], "label_smoothing": k["label_smoothing"], "max_grad_norm": k["max_grad_norm"],
            "mixed_precision": k["mixed_precision"], "split_seed": k["split_seed"], "gpu": c["env"]["gpu"], "torch": c["env"]["torch"]}


# name, namespace, job prefix, seeds, initialization (code), input size override for the pre-trained baselines (code)
ROWS = [("first", "Patch-MFFT Tiny", "runs_v2", "pmfft_tiny_s", (42, 123, 456), "Random", None),
        ("first", "Patch-MFFT Base$^{a}$", "runs_v2", "pmfft_base_s", (42, 123, 456, 789, 999), "Random", None),
        ("first", "Patch-MFFT Large$^{d}$", "runs_v2", "pmfft_large_wu_s", (42, 123, 456), "Random", None),
        ("first", "ResNet-18", "runs_v2", "bl_resnet18", None, "ImageNet", 224),
        ("first", "ResNet-50", "runs_v2", "bl_resnet50", None, "ImageNet", 224),
        ("first", "EfficientNet-B0", "runs_v2", "bl_efficientnet_b0", None, "ImageNet", 224),
        ("first", "Swin-T", "runs_v2", "bl_swin_t", None, "ImageNet", 224),
        ("first", "ViT-B/16", "runs_v2", "bl_vit_b16", None, "ImageNet", 224),
        ("first", "CLIP, fine-tuned", "runs_v2", "bl_clip_vitb32", None, "OpenAI", 224),
        ("first", "CLIP, frozen$^{b}$", "runs_v2", "bl_clip_vitb32_frozen", None, "OpenAI", 224),
        ("first", "FreqDetect", "runs_v2", "bl_freqdetect", None, "Random", None),
        ("first", "SimpleCNN", "runs_v2", "bl_simplecnn", None, "Random", None),
        ("second", "TriaLoc-384", "runs_v3", "s3_encoder_s", (42, 123, 456), "ImageNet", None),
        ("second", "TriaLoc + bands", "runs_v3", "s3_bands_s", (42, 123, 456), "ImageNet", None),
        ("second", "TriaLoc-640", "runs_v3", "s3_encoder640_s", (42, 123, 456), "ImageNet", None)]

out = {"sources": {"hub_repository": "MohsinElis/patch-mfft-tampering-checkpoints", "files": "runs_v2|runs_v3/<job>/config.json, metrics/metrics.csv, results.json"},
       "models": {}}
for study, name, ns, pre, seeds, init, size in ROWS:
    jobs = [f"{pre}{s}" for s in seeds] if seeds else [pre]
    sets, runs = [], []
    for job in jobs:
        c, ep, r, _ = load(ns, job)
        s = setting(c); sets.append({k: v for k, v in s.items()})
        assert ep == s["epochs"] and r is not None, (job, ep)            # completed all epochs and was tested
        assert c["job"]["seed"] == (int(job.rsplit("_s", 1)[1]) if seeds else 42), job
        runs.append({"job": job, "seed": c["job"]["seed"], "epochs_completed": ep, "best_val_macro_f1": r.get("best_val_macro_f1"),
                     "n_params": c.get("n_params"), "n_trainable": r.get("n_trainable")})
    assert all(x == sets[0] for x in sets), name                          # seeds differ in the seed only
    s = sets[0]
    if size: s["size"] = size
    out["models"][name] = {"study": study, "initialization": init, **s, "runs": runs}

# runs that reuse the Base settings with seed 42
base = out["models"]["Patch-MFFT Base$^{a}$"]
other = {}
for d in sorted(DIRS["runs_v2"].iterdir()):
    if d.name.startswith(("abl_", "logo_")) and (d / "config.json").is_file():
        c, ep, r, _ = load("runs_v2", d.name); s = setting(c)
        same = {k: s[k] == base[k] for k in s}
        assert ep == 20 and r is not None and c["job"]["seed"] == 42 and all(same.values()), d.name
        other[d.name] = {"loss_loc_weight": c.get("loss_loc_weight", c["config"]["loss_loc_weight"])}
out["base_setting_runs"] = other
# the Large run without warm-up, stopped early (kept on the Hub)
c, ep, r, d = load("runs_v2", "pmfft_large_s42")
v = [float(x["val_macro_f1"]) for x in csv.DictReader((d / "metrics" / "metrics.csv").open())]
out["large_without_warmup"] = {"job": "pmfft_large_s42", "lr": setting(c)["lr"], "epochs_completed": ep, "tested": r is not None,
                               "val_macro_f1_per_epoch": [round(x, 2) for x in v], "peak_epoch": v.index(max(v)) + 1}
(H / "training_table.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")

# ---------------------------------------------------------------- LaTeX
def lr(m):
    f = lambda x: {1e-4: r"1 \times 10^{-4}", 3e-4: r"3 \times 10^{-4}", 1e-3: r"1 \times 10^{-3}"}[x]
    if len(m["lr"]) == 2:
        return f"${f(m['lr'][0])}$ / ${f(m['lr'][1])}$"
    return f"${f(m['lr'][0])}$"


L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l l c l c c@{}}", r"\toprule",
     r"\textbf{Model} & \textbf{Initialization} & \textbf{Input} & \textbf{Learning rate}$^{c}$ & \textbf{Batch} & \textbf{Seeds} \\", r"\midrule"]
for study, title in (("first", "First study, Corpus A"), ("second", "Second study, Corpus B")):
    if study == "second":
        L.append(r"\addlinespace")
    L.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
    for name, m in out["models"].items():
        if m["study"] == study:
            L.append(f"{name} & {m['initialization']} & {m['size']} & {lr(m)} & ${m['batch'][0]} \\times {m['batch'][1]}$ & {len(m['runs'])} \\\\")
L += [r"\bottomrule", r"\end{tabular*}", "", r"\vspace{3pt}", r"\begin{minipage}{\columnwidth}\scriptsize"]
clip = out["models"]["CLIP, frozen$^{b}$"]["runs"][0]
nb = len(other); nl = sum(k.startswith("logo_") for k in other); na = nb - nl
lam = sorted({v["loss_loc_weight"] for v in other.values()} - {0.5})
L.append(rf"Seeds: 1: 42; 3: 42, 123, 456; 5: 42, 123, 456, 789, 999. "
         rf"$^{{a}}$The {na} ablations and the {nl} leave-one-generator-out runs use these settings with seed 42; "
         rf"the loss-weight ablation sets $\lambda$ to {lam[0]} or {lam[1]}. "
         rf"$^{{b}}$Only the linear head is trained ({clip['n_trainable']:,} of {clip['n_params'] / 1e6:.2f}M parameters). "
         r"$^{c}$Two values: pre-trained encoder / all other layers. $^{d}$Linear warm-up over the first epoch.")
L.append(r"\end{minipage}")
(P / "tables/results/training.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("written training_table.json and tables/results/training.tex")
