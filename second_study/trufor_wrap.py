"""Inference wrapper around the official TruFor release (code and weights of the authors, unmodified).

Reproduces TruFor_train_test/test.py: RGB uint8 / 256, batch of one image, softmax channel 1 as the anomaly
map, sigmoid of the detection logit as the integrity score (higher = more likely forged).
Licence: nonprofit use only, reference to the authors required (LICENSE.txt in their repository).
"""
import contextlib, os, sys
import numpy as np
import torch
import torch.nn.functional as F


class TruFor:
    def __init__(self, repo_dir, weights, device):
        root = os.path.join(repo_dir, "TruFor_train_test")
        sys.path.insert(0, root)
        cwd = os.getcwd(); os.chdir(root)          # the config and Noiseprint++ paths are relative to this folder
        try:
            from lib.config import config
            from lib.utils import get_model
            config.defrost(); config.merge_from_file("lib/config/trufor_ph3.yaml"); config.freeze()
            self.model = get_model(config)
            ck = torch.load(weights, map_location="cpu", weights_only=False)   # official file, checksum verified by the caller
            self.model.load_state_dict(ck["state_dict"])                      # strict: every weight must match
        finally:
            os.chdir(cwd)
        self.device = device
        self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, rgb_uint8):
        x = torch.from_numpy(rgb_uint8.transpose(2, 0, 1).astype(np.float32) / 256.0)[None].to(self.device)
        pred, conf, det, _ = self.model(x, save_np=False)
        return F.softmax(pred[0].float(), dim=0)[1].cpu().numpy(), float(torch.sigmoid(det.float()).item())


def trufor_f1(prob, gt):
    """F1 as in the authors' metrics.py: region borders ignored, better of map and inverted map.

    Returns (best threshold, threshold 0.5); NaN when no forged or no pristine pixel is left after border removal.
    """
    from scipy.ndimage import maximum_filter, minimum_filter
    gt = gt.astype(np.uint8)
    g1 = minimum_filter(gt, 15).astype(bool); g0 = ~maximum_filter(gt, 11).astype(bool)
    keep = g0 | g1
    if not g1.any() or not g0.any():
        return float("nan"), float("nan")
    v, t = prob[keep].astype(np.float32), g1[keep]
    def f1(tp, fp, fn):
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-32)
    o = np.argsort(v, kind="stable"); v, t = v[o], t[o]
    tn, fn = np.cumsum(~t).astype(np.float64), np.cumsum(t).astype(np.float64)
    fp, tp = tn[-1] - tn, fn[-1] - fn
    last = np.append(v[1:] > v[:-1], True)
    best = max(f1(tp, fp, fn)[last].max(), f1(fn, tn, tp)[last].max())
    h = v > 0.5
    TP, FP, FN, TN = (h & t).sum(), (h & ~t).sum(), (~h & t).sum(), (~h & ~t).sum()
    return float(best), float(max(f1(TP, FP, FN), f1(FN, TN, TP)))
