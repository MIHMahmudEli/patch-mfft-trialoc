"""Shared settings of the scripts: Hugging Face repository, optional token and the image collections used.

The result repository is public, so no token is needed to read it. To train, set PMFFT_HF_REPO to a repository
of your own and PMFFT_HF_TOKEN to a token with write access; the pipeline stores checkpoints and results there.
"""
import os

HF_REPO = "MohsinElis/patch-mfft-trialoc"

# Image collections (Kaggle dataset identifiers) mounted by the first study; the second study adds the last two.
DATASET_SOURCES = [
    "divg07/casia-20-image-tampering-detection-dataset",
    "defactodataset/defactoinpainting",
    "studyhub991/mfft-real",
    "benjaminkz/places365",
    "mihmahmud/stable-diffusion",
    "mihmahmud/dall-e3",
    "mihmahmud/midjourney",
]
SECOND_STUDY_EXTRA_SOURCES = ["awsaf49/coco-2017-dataset", "giakop/sagi-d"]


def load_env():
    """Kept for the interface of the original scripts; settings come from environment variables."""
    return {}, []


def hf_settings(_top=None):
    tok = os.environ.get("PMFFT_HF_TOKEN") or os.environ.get("HF_TOKEN") or None
    return tok, os.environ.get("PMFFT_HF_REPO", HF_REPO)
