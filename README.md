<div align="center">

# Patch-MFFT &amp; TriaLoc

### Detecting and localizing image edits, and measuring what models learn from their training data

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-TriaLoc%20%26%20Patch--MFFT-FF9D00)](https://huggingface.co/spaces/MohsinElis/patch-mfft-api)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hub-checkpoints%20%26%20predictions-FFD21E)](https://huggingface.co/MohsinElis/patch-mfft-trialoc)
[![Reproducible](https://img.shields.io/badge/results-fully%20reproducible-2ea44f)](#reproduce-every-number-in-the-paper)
[![Paper](https://img.shields.io/badge/paper-under%20review-lightgrey)](#citation)

[Overview](#overview) •
[Demo](#try-the-demo) •
[Key findings](#key-findings) •
[Reproduce](#reproduce-every-number-in-the-paper) •
[Models](#models) •
[Repository layout](#repository-layout) •
[Training](#training) •
[Citation](#citation)

</div>

---

## Overview

A forensic model must decide whether an image is **authentic**, **fully AI-generated** or **locally edited** and, if it is edited, **where**. High scores on such benchmarks can come from cues of the training collections, such as file format and image size, rather than from the edit itself. This is *shortcut learning*.

This repository contains the full code of a two-part study of this problem.

| | First study | Second study |
|---|---|---|
| **Corpus** | Corpus A, 60,000 images | Corpus B, 59,998 images, built to remove the shortcut |
| **Model** | **Patch-MFFT**: a compact network over three radial Fourier bands, trained from scratch | **TriaLoc**: a transfer-learning baseline on a pre-trained EfficientNet-B0 |
| **Compared with** | 9 baselines, 10 ablations, 4 held-out sources | Fourier bands on/off, 384 vs 640 px, 3 seeds, TruFor and PSCC-Net |
| **Controls** | Held-out sources, ablations, degraded test images | Unedited originals of the edited images, shortcut probe, per-source results |

<p align="center">
  <img src="docs/figures/architecture.png" width="88%" alt="Architectures of Patch-MFFT and TriaLoc">
  <br><em>The two evaluated models: (a) Patch-MFFT, (b) TriaLoc and its variant with Fourier bands.</em>
</p>

## Key findings

* **Frequency bands help only without pre-training.** The bands add 2.0 points of macro-F1 to the network trained from scratch. Pre-trained networks still lead by about 10 points, and adding the bands to TriaLoc changes macro-F1 by **−0.1 points** (95% interval [−0.4, 0.2]).
* **The data carry a shortcut.** Using file data alone, without any information about the edit, a probe separates edited from authentic images with **86.4%** balanced accuracy (spectrum alone: 64.4%). Against unedited originals of the same source, the DEFACTO spectrum cue drops from 75.7% to **52.9%**, close to chance.
* **Unedited originals expose false alarms.** TriaLoc reaches 86.2% macro-F1, yet labels **60.1%** of unedited COCO originals as edited.
* **Input size matters.** A 640 × 640 input adds 3.3 points of macro-F1 and reduces these false alarms to **45.2%**.

<table>
<tr>
<td width="50%"><img src="docs/figures/shortcut_probe.png" alt="Shortcut probe"></td>
<td width="50%"><img src="docs/figures/sankey_trialoc384.png" alt="Predictions of TriaLoc-384 by source"></td>
</tr>
<tr>
<td><em>Shortcut probe: balanced accuracy from the spectrum or the file data alone (50% = no cue).</em></td>
<td><em>TriaLoc-384 on the test split of Corpus B, from source to predicted class.</em></td>
</tr>
</table>

## Try the demo

Both models run as a web demo and API on Hugging Face Spaces: **[MohsinElis/patch-mfft-api](https://huggingface.co/spaces/MohsinElis/patch-mfft-api)**. Upload an image, choose a model and see the verdict, the probability of each class and a map of the edited pixels.

| Model | Checkpoint (chosen on validation) | Test macro-F1 |
|---|---|---|
| **TriaLoc**, 640 px (default) | seed 42 of 3 | 89.25% on Corpus B |
| **Patch-MFFT Base**, 384 px | seed 789 of 5 | 84.66% on Corpus A |

The two scores come from different corpora and are not comparable. On test images, the outputs of the Space match the stored predictions of the runs.

```bash
curl -F "file=@photo.jpg" "https://mohsinelis-patch-mfft-api.hf.space/predict?model=trialoc-640"      # or model=patch-mfft-base
```

The demo is a screening tool, not forensic evidence.
* TriaLoc-640 labels 45.2% of unedited COCO photographs as edited.
* Patch-MFFT inherits the shortcut of Corpus A, and its maps of real edits are weak.

## Reproduce every number in the paper

All tables, numbers and figures are recomputed from the per-image predictions stored on the Hugging Face Hub. This needs **no GPU, no token and about 100 MB** of downloads.

```bash
git clone https://github.com/MIHMahmudEli/patch-mfft-trialoc.git
cd patch-mfft-trialoc
pip install -r requirements.txt
python analysis/reproduce.py
```

| Step | Script | What it does |
|---|---|---|
| 1 | `pull_results.py` | Downloads the result files and checks each one against its hash on the Hub |
| 2 | `analyze_v2.py` | Recomputes every stored metric of the first study from the per-image predictions and stops at the first mismatch |
| 3 | `compare_v3.py`, `compare_640_pscc.py` | Recomputes the second-study comparisons, bootstrap intervals and paired differences |
| 4 | `make_tables.py`, `make_figures.py` | Writes the LaTeX tables to `tables/results/` and the figures to `figures/results/`, checking every plotted value against the tables |
| 5 | `corpus_table.py`, `corpus_b_splits.py`, `training_table.py` | Writes the table of corpus characteristics (formats, image sizes, edited areas, image counts) from the per-image manifest; the splits of Corpus B; the training settings from the stored run files |
| 6 | `verify_*.py` | Recompute every value of the result tables and figures independently from the per-image predictions and stop at the first mismatch |

## Models

| Model | Parameters | Training | Corpus | Macro-F1 (%) |
|---|---:|---|---|---:|
| Patch-MFFT Base | 3.28 M | from scratch | A | 84.3 ± 0.6 |
| TriaLoc (384 px) | 5.33 M | ImageNet pre-trained encoder | B | 86.2 ± 0.3 |
| TriaLoc + bands (384 px) | 6.08 M | ImageNet pre-trained encoder | B | 86.1 ± 0.1 |
| TriaLoc (640 px) | 5.33 M | ImageNet pre-trained encoder | B | 89.6 ± 0.3 |

*Mean ± SD over seeds.*

All checkpoints are in the [Hub repository](https://huggingface.co/MohsinElis/patch-mfft-trialoc): best and last epoch, configuration, training log and per-image predictions for every run.

```python
from huggingface_hub import hf_hub_download
import torch

path = hf_hub_download("MohsinElis/patch-mfft-trialoc", "runs_v3/s3_encoder_s42/checkpoints/best.pt")
ckpt = torch.load(path, map_location="cpu", weights_only=False)   # keys: model (state dict), epoch, val_macro_f1
```

## Repository layout

```
patch-mfft-trialoc/
├── model/
│   └── patch_mfft.py            Patch-MFFT: radial Fourier / DCT / Haar-DWT decompositions, encoders, pooling, mask decoder
├── first_study/                 Corpus A
│   ├── pipeline_v2.py           data index and splits, synthetic edits, 9 baselines, training and evaluation
│   ├── build_notebook_v2.py     assembles model + pipeline into one notebook
│   └── settings.py              Hub repository, optional token, image collections
├── pilot/                       TriaLoc design (validation split only)
│   ├── pilot_jobs.py            TriaLoc network (HybridMFFT) and the design search
│   └── build_pilot.py
├── second_study/                Corpus B
│   ├── data_v3_body.py          corpus construction: index, per-image checks, splits
│   ├── audit_v3.py              audit and shortcut probe
│   ├── study_jobs.py            TriaLoc runs: 384 / 640 px, with / without bands, 3 seeds
│   ├── trufor_*.py, pscc_v3_body.py      published localizers (official code and weights)
│   ├── compare_*.py, tables_*.py         comparisons from the per-image predictions
│   └── build_kernels.py         assembles the second-study notebooks
├── analysis/                    reproduce.py and the scripts behind every table and figure
└── docs/figures/                figures used in this README
```

## Training

Each study runs as a single notebook on one NVIDIA T4 GPU (Python 3.13, PyTorch 2.11). The builders write the notebook source:

```bash
python first_study/build_notebook_v2.py first_study.ipynb     # Patch-MFFT, baselines, ablations, held-out sources
python second_study/build_kernels.py study  second_study.py  # TriaLoc
python second_study/build_kernels.py data   corpus_b.py      # build and audit Corpus B
python second_study/build_kernels.py trufor trufor.py        # TruFor on the validation and test images
python second_study/build_kernels.py pscc   pscc.py          # PSCC-Net on CocoGlide and the test images
```

| Variable | Purpose | Default |
|---|---|---|
| `PMFFT_INPUT_ROOT` | folder holding the image collections listed in `first_study/settings.py` | `/kaggle/input` |
| `PMFFT_WORK_DIR` | local output folder | `/kaggle/working` |
| `PMFFT_HF_REPO`, `PMFFT_HF_TOKEN` | Hub repository and write token for checkpoints and results | — |
| `PMFFT_ONLY_JOB` | run one job, e.g. `s3_encoder_s42` | all jobs |

Jobs are claimed through lease files in the Hub repository, so several sessions can share the job list and resume after an interruption. Splits are fixed by hashing source groups, so a test image of the first study stays in the test split of Corpus B.

## Data and third-party code

* **Images.** The images are not redistributed. CASIA v2.0, DEFACTO, SAGI-D, COCO 2017, Places365, OpenImages, CocoGlide and the generated-image collections come from their original providers under their own terms. The Hub repository holds file lists, splits and per-image results.
* **Published localizers.** TruFor and PSCC-Net are cloned from their official repositories at fixed commits, and their released weights are downloaded at run time. Their code is not included here, and their licenses apply (TruFor: non-profit use only).

## Citation

The paper is under review; the reference will be added here on publication. Until then, please cite the software using [`CITATION.cff`](CITATION.cff). GitHub's *Cite this repository* button reads this file.

## License

The code is released under the [MIT License](LICENSE).
