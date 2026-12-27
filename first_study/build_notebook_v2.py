"""Build the first-study notebook: model/patch_mfft.py + first_study/pipeline_v2.py in one code cell.

Usage: python build_notebook_v2.py OUT.ipynb [--worker NAME --hf-token-file PATH --hf-repo REPO]
Secrets are substituted only into the per-worker copy that is pushed to Kaggle (never committed).
"""
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_source(worker="__WORKER_NAME__", hf_token="__HF_TOKEN__", hf_repo="__HF_REPO__", budget_h=11.0, claim_margin_h=2.0):
    model = (ROOT / "model" / "patch_mfft.py").read_text(encoding="utf-8")
    pipe = (ROOT / "first_study" / "pipeline_v2.py").read_text(encoding="utf-8")
    setup = (
        "import subprocess, sys\n"
        "try:\n    import open_clip\nexcept ImportError:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open_clip_torch'], check=False)\n"
    )
    pipe = (pipe.replace('"__WORKER_NAME__"', json.dumps(worker))
                .replace('"__HF_TOKEN__"', json.dumps(hf_token))
                .replace('"__HF_REPO__"', json.dumps(hf_repo))
                .replace('"PMFFT_BUDGET_H", "11.0"', '"PMFFT_BUDGET_H", "%.2f"' % budget_h)
                .replace('"PMFFT_CLAIM_MARGIN_H", "2.0"', '"PMFFT_CLAIM_MARGIN_H", "%.2f"' % claim_margin_h))
    return setup + "\n# ===== model/patch_mfft.py =====\n" + model + "\n\n# ===== first_study/pipeline_v2.py =====\n" + pipe


def build_notebook(src):
    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Patch-MFFT v2 worker\n",
                                                                  "Claims a job from the HF lease registry, trains/resumes it, and writes all checkpoints and metrics to `runs_v2/`.\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": [l + "\n" for l in src.split("\n")]},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def build_script(out, **kw):
    """Plain .py variant (used for local smoke tests)."""
    Path(out).write_text(build_source(**kw), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--worker", default="__WORKER_NAME__")
    ap.add_argument("--hf-token-file")
    ap.add_argument("--hf-repo", default="__HF_REPO__")
    a = ap.parse_args()
    tok = Path(a.hf_token_file).read_text().strip() if a.hf_token_file else "__HF_TOKEN__"
    src = build_source(a.worker, tok, a.hf_repo)
    if a.out.endswith(".py"):
        Path(a.out).write_text(src, encoding="utf-8")
    else:
        Path(a.out).write_text(json.dumps(build_notebook(src), indent=1), encoding="utf-8")
    print("wrote", a.out)
