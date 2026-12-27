# PSCC-Net (official code and weights) on CocoGlide, then on the authentic and locally edited images of the v3 splits.
#
# Step 1 reproduces the published CocoGlide scores of PSCC-Net (TruFor paper, Tables 1 and 2: pixel F1 .685 best / .515
# fixed, AUC .777). Step 2 runs only if the reproduction is within TOL of the published F1 values.
# Step 2 uses the same two input settings and the same 384 px masks as the TruFor scorer:
#   native : the file as distributed (sides above 2048 px are scaled down)
#   s384   : resized to 384 x 384 and re-encoded as JPEG 95 (exactly the input our models receive)
import os, csv, glob, hashlib, io, json, subprocess, sys, time
import numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

OUT = "/kaggle/working"; S = 384; T0 = time.time(); TOL = 0.03
SPLITS = os.environ.get("V3_SPLITS", "test,extra").split(",")
LIMIT = int(os.environ.get("V3_LIMIT", "0"))
N_COCO = [0]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MANIFEST_URL = "https://huggingface.co/MohsinElis/patch-mfft-trialoc/resolve/main/data_v3/manifest_v3.csv"
REPO, COMMIT = "https://github.com/proteus1991/PSCC-Net.git", "53e5ff77d8dc5feddda060cd085f9b765761f816"
WEIGHTS_MD5 = {"HRNet": "fde7dfbb97a90ef1c1896c1cb5f25775", "NLCDetection": "c9801765dbd8acc903458051cd87b47f", "DetectionHead": "6abe27627562691d2719903ebe4d951c"}
COCOGLIDE_URL = "https://www.grip.unina.it/download/prog/TruFor/CocoGlide.zip"
COCOGLIDE_MD5 = "ab690c8ef66ca2700966a6f5497adbaa"
PUBLISHED = {"f1_best": 0.685, "f1_fixed": 0.515, "auc": 0.777}


def say(*a): print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
def sh(c): subprocess.run(c, shell=True, check=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()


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


class PSCC:
    """test.py of the official repository, as a function: image (H, W, 3, uint8) -> (mask probability, forged probability)."""
    def __init__(self, root):
        sys.path.insert(0, root); cwd = os.getcwd(); os.chdir(root)
        if not hasattr(np, "int"): np.int = int  # alias removed in NumPy 1.24, used by seg_hrnet.py; identical to the builtin
        from models.seg_hrnet import get_seg_model
        from models.seg_hrnet_config import get_hrnet_cfg
        from utils.config import get_pscc_args
        from models.NLCDetection import NLCDetection
        from models.detection_head import DetectionHead
        args = get_pscc_args()
        self.nets = {"HRNet": get_seg_model(get_hrnet_cfg()), "NLCDetection": NLCDetection(args), "DetectionHead": DetectionHead(args)}
        for k, n in self.nets.items():
            p = f"checkpoint/{k}_checkpoint/{k}.pth"; assert md5(p) == WEIGHTS_MD5[k], f"{k} weights differ"
            sd = torch.load(p, map_location="cpu"); sd = {(x[7:] if x.startswith("module.") else x): v for x, v in sd.items()}
            n.load_state_dict(sd, strict=True); n.to(DEV).eval()
        os.chdir(cwd)

    @torch.no_grad()
    def run(self, nets, dev, im):
        x = torch.from_numpy(im.astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
        feat = nets["HRNet"](x)
        m = nets["NLCDetection"](feat)[0]
        m = F.interpolate(m, size=x.shape[2:], mode="bilinear", align_corners=True)
        c = torch.softmax(nets["DetectionHead"](feat), 1)[0, 1]
        return m[0, 0].float().cpu().numpy(), float(c)

    def __call__(self, im):
        """GPU; after an out-of-memory error the cache is cleared and the image retried, then run on a CPU copy of the same weights."""
        self.last_dev = DEV
        for k in range(2):
            try:
                return self.run(self.nets, DEV, im)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if not hasattr(self, "cpu_nets"):
            import copy
            self.cpu_nets = {k: copy.deepcopy(n).cpu().eval() for k, n in self.nets.items()}
        self.last_dev = "cpu"; self.n_cpu = getattr(self, "n_cpu", 0) + 1
        return self.run(self.cpu_nets, "cpu", im)


def load_rgb(path):
    """As the official loader: RGBA is composited on white."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def cocoglide(model):
    sh(f"curl -sfL -o /tmp/g.zip {COCOGLIDE_URL}"); assert md5("/tmp/g.zip") == COCOGLIDE_MD5, "CocoGlide archive differs"
    sh("cd /tmp && unzip -qo g.zip")
    root = os.path.dirname(glob.glob("/tmp/**/fake", recursive=True)[0])
    fk, rl, mk = (sorted(glob.glob(f"{root}/{d}/*")) for d in ("fake", "real", "mask"))
    assert len(fk) == len(rl) == len(mk) == 512, (len(fk), len(rl), len(mk))
    Fs, sf, sr, mf, mr = [], [], [], [], []
    for i, f in enumerate(fk):
        key = os.path.basename(f).split("_")[3]
        q = [x for x in mk if f"_{key}_" in os.path.basename(x) or f"_{key}." in os.path.basename(x)]; assert len(q) == 1, (key, q)
        g = np.array(Image.open(q[0]).convert("L")) > 127
        p, s = model(np.array(load_rgb(f))); assert p.shape == g.shape, (p.shape, g.shape)
        Fs.append(trufor_f1(p, g)); sf.append(s); mf.append(float(p.max()))
        pr, s = model(np.array(load_rgb(rl[i]))); sr.append(s); mr.append(float(pr.max()))
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    y = [1] * len(sf) + [0] * len(sr); A = np.array(Fs)
    r = {"n": len(Fs), "nan": int(np.isnan(A[:, 0]).sum()), "f1_best": float(np.nanmean(A[:, 0])), "f1_fixed": float(np.nanmean(A[:, 1])),
         "auc_cls": float(roc_auc_score(y, sf + sr)), "bacc_cls": float(balanced_accuracy_score(y, np.array(sf + sr) > 0.5)),
         "auc_mapmax": float(roc_auc_score(y, mf + mr)), "published": PUBLISHED}
    r["match"] = abs(r["f1_best"] - PUBLISHED["f1_best"]) <= TOL and abs(r["f1_fixed"] - PUBLISHED["f1_fixed"]) <= TOL
    json.dump(r, open(OUT + "/pscc_cocoglide.json", "w"), indent=1); say("CocoGlide", r)
    return r["match"]


def gt384(path):
    m = np.asarray(Image.open(path).convert("L")); b = (m > 0.5 * max(int(m.max()), 1)).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(b).resize((S, S), Image.Resampling.NEAREST)) > 127


def inputs(path):
    im = load_rgb(path); sc = 2048 / max(im.size)
    nat = im.resize((int(im.width * sc), int(im.height * sc)), Image.Resampling.BILINEAR) if sc < 1 else im
    b = io.BytesIO(); im.resize((S, S), Image.Resampling.BILINEAR).save(b, format="JPEG", quality=95)
    return {"native": np.array(nat), "s384": np.array(Image.open(b).convert("RGB"))}


class Items(torch.utils.data.Dataset):
    def __init__(self, L): self.L = L
    def __len__(self): return len(self.L)
    def __getitem__(self, i):
        it = self.L[i]
        return i, inputs(it["path"]), gt384(it["mask"]) if it["mask"] else np.zeros((S, S), bool)


def corpus(model):
    man = glob.glob("/kaggle/input/**/manifest_v3.csv", recursive=True)
    if not man: sh("curl -sfL -o /tmp/manifest_v3.csv " + MANIFEST_URL); man = ["/tmp/manifest_v3.csv"]
    items = [r for r in csv.DictReader(open(man[0], encoding="utf-8")) if r["split"] in SPLITS and r["label"] in "02"]
    # Every listed file must exist; COCO files missing from this session's mount come from the official server.
    need = sorted({p for r in items for p in (r["path"], r["mask"]) if p})
    with ThreadPoolExecutor(32) as ex: gone = {q for q, ok in zip(need, ex.map(os.path.isfile, need)) if not ok}
    coco = sorted(q for q in gone if "/coco-2017-dataset/" in q); N_COCO[0] = len(coco)
    if coco:
        got = fetch_coco(coco, [q for q in need if "/coco-2017-dataset/" in q and q not in gone]); gone -= set(got)
        for r in items: r["path"] = got.get(r["path"], r["path"])
    assert not gone, f"{len(gone)} files missing, e.g. {sorted(gone)[:3]}"
    say("all files present;", len(coco), "COCO files fetched from the official server")
    if LIMIT:
        by = {}
        for r in items: by.setdefault(r["source"], []).append(r)
        items = [r for v in by.values() for r in v[: max(2, LIMIT // 10)]]
    say("images of", SPLITS, len(items))
    cols = ["id", "source", "tool", "label", "setting", "device", "h", "w", "score", "inter", "union", "gt_px", "pred_px", "f1_best", "f1_fixed"]
    f = open(OUT + "/pscc_" + "_".join(SPLITS) + ".csv", "w", newline=""); w = csv.DictWriter(f, cols); w.writeheader(); bad = []
    dl = torch.utils.data.DataLoader(Items(items), batch_size=None, num_workers=4, prefetch_factor=4)
    for n, (i, xs, g) in enumerate(dl):
        it = items[int(i)]; g = np.asarray(g)
        for k, x in xs.items():
            try:
                p, score = model(np.asarray(x))
            except Exception as e:
                bad.append([it["id"], k, repr(e)[:200]]); continue
            ps = np.asarray(Image.fromarray(p.astype(np.float32), mode="F").resize((S, S), Image.Resampling.BILINEAR)) if p.shape != (S, S) else p
            h = ps > 0.5
            fb, ff = trufor_f1(ps, g) if it["label"] == "2" else (float("nan"),) * 2
            w.writerow(dict(id=it["id"], source=it["source"], tool=it["tool"], label=it["label"], setting=k, device=model.last_dev, h=p.shape[0], w=p.shape[1], score=score,
                            inter=int((h & g).sum()), union=int((h | g).sum()), gt_px=int(g.sum()), pred_px=int(h.sum()), f1_best=fb, f1_fixed=ff))
        if n % 500 == 0: f.flush(); say(n, "of", len(items), "| CPU fallbacks so far:", getattr(model, "n_cpu", 0))
    f.close(); return len(items), bad


def main():
    sh("pip install -q yacs")
    sh(f"git clone -q {REPO} /tmp/pscc && git -C /tmp/pscc checkout -q {COMMIT}")
    model = PSCC("/tmp/pscc"); say("model loaded on", DEV)
    meta = {"commit": COMMIT, "weights_md5": WEIGHTS_MD5, "splits": SPLITS, "limit": LIMIT}
    meta["cocoglide_match"] = ok = cocoglide(model)
    if ok:
        meta["n_items"], meta["failed"] = corpus(model)
        meta["coco_files_from_official_server"] = N_COCO[0]; meta["cpu_fallbacks"] = getattr(model, "n_cpu", 0)
    else:
        say("CocoGlide does not reproduce the published scores; corpus not scored")
    json.dump(meta, open(OUT + "/pscc_meta.json", "w"), indent=1); say("finished", meta.get("n_items"), "failed:", len(meta.get("failed", [])))


if __name__ == "__main__":
    main()
