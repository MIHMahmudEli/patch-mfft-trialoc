# Patch-MFFT v2 training/evaluation pipeline (Kaggle worker).
# The model code (model/patch_mfft.py) is prepended verbatim by build_notebook_v2.py.
# Placeholders replaced at push time: __WORKER_NAME__, __HF_TOKEN__, __HF_REPO__.
import os, sys, io, re, json, time, math, random, hashlib, traceback, subprocess
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

T_START = time.time()
RUN_NS = "runs_v2"
WORKER_NAME = os.environ.get("PMFFT_WORKER", "__WORKER_NAME__")
# Unique per session: two sessions of one account must never both pass the lease ownership checks.
WORKER_NAME += "#" + os.urandom(3).hex()
HF_TOKEN = os.environ.get("PMFFT_HF_TOKEN", "__HF_TOKEN__")
HF_REPO = os.environ.get("PMFFT_HF_REPO", "__HF_REPO__")
DRY_RUN_DIR = os.environ.get("PMFFT_DRY_RUN_DIR")          # local folder instead of HF (smoke tests)
INPUT_ROOT = Path(os.environ.get("PMFFT_INPUT_ROOT", "/kaggle/input"))
WORK_DIR = Path(os.environ.get("PMFFT_WORK_DIR", "/kaggle/working"))
SMOKE = int(os.environ.get("PMFFT_SMOKE", "0"))            # >0: limit steps per epoch (local test)
SESSION_BUDGET_H = float(os.environ.get("PMFFT_BUDGET_H", "11.0"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "img_size": 384, "num_classes": 3, "num_epochs": 20,
    "learning_rate": 3e-4, "min_lr": 1e-6, "weight_decay": 1e-4,
    "label_smoothing": 0.05, "loss_loc_weight": 0.5, "max_grad_norm": 1.0,
    "mixed_precision": True, "per_class": 20000, "split_seed": 42,
    "jpeg_quality": 95, "stale_minutes": 150,
}
CLAIM_MARGIN_H = float(os.environ.get("PMFFT_CLAIM_MARGIN_H", "2.0"))  # do not start a new job this close to the limit
if os.environ.get("PMFFT_EPOCHS"):
    CONFIG["num_epochs"] = int(os.environ["PMFFT_EPOCHS"])
CLASS_NAMES = ["authentic", "fully_generated", "locally_edited"]

# ----------------------------------------------------------------------------------------------
# Job registry (fixed split for all jobs; `seed` controls initialization and data order only)
# ----------------------------------------------------------------------------------------------
def _pm(job_id, variant, prio, **kw):
    bs = {"tiny": (32, 1), "base": (16, 2), "large": (8, 4)}[variant]
    d = {"job_id": job_id, "kind": "patch_mfft", "variant": variant, "seed": 42,
         "batch_size": bs[0], "accum_steps": bs[1], "priority": prio}
    d.update(kw); return d

def _bl(job_id, arch, prio, bs, acc, lr=1e-4):
    return {"job_id": job_id, "kind": "baseline", "variant": arch, "seed": 42,
            "batch_size": bs, "accum_steps": acc, "learning_rate": lr, "priority": prio}

JOBS = [
    _pm("pmfft_base_s42", "base", 1, extended_eval=True),
    # Large: lr 1e-4 + 1-epoch linear warm-up (the shared 3e-4/no-warm-up setting diverged; run kept as pmfft_large_s42, cancelled)
    _pm("pmfft_large_wu_s42", "large", 2, extended_eval=True, learning_rate=1e-4, warmup_epochs=1),
    _pm("pmfft_tiny_s42", "tiny", 3, extended_eval=True),
    _pm("abl_pool_avg", "base", 4, ablation={"pool_mode": "avg"}),
    _pm("abl_pool_max", "base", 5, ablation={"pool_mode": "max"}),
    _pm("abl_pool_gem", "base", 6, ablation={"pool_mode": "gem"}),
    _pm("abl_pool_cls", "base", 7, ablation={"pool_mode": "cls"}),
    _pm("abl_no_fga", "base", 8, ablation={"use_fga": False}),
    _pm("abl_spatial_only", "base", 9, ablation={"spatial_only": True}),
    _pm("abl_transform_dct", "base", 10, ablation={"transform": "dct"}),
    _pm("abl_transform_dwt", "base", 11, ablation={"transform": "dwt"}),
    _pm("abl_loss_w0.2", "base", 12, loss_loc_weight=0.2),
    _pm("abl_loss_w2.0", "base", 13, loss_loc_weight=2.0),
    _pm("logo_holdout_midjourney", "base", 14, holdout_sources=["midjourney"]),
    _pm("logo_holdout_dalle3", "base", 15, holdout_sources=["dalle3"]),
    _pm("logo_holdout_sd", "base", 16, holdout_sources=["stable_diffusion"]),
    _pm("logo_holdout_inpainting", "base", 17, holdout_sources=["defacto", "synthetic_inpaint"]),
    _bl("bl_resnet50", "resnet50", 18, 16, 2),
    _bl("bl_vit_b16", "vit_b16", 19, 8, 4),
    _bl("bl_clip_vitb32", "clip_vitb32", 20, 16, 2),
    _bl("bl_swin_t", "swin_t", 21, 16, 2),
    _bl("bl_efficientnet_b0", "efficientnet_b0", 22, 32, 1),
    _bl("bl_resnet18", "resnet18", 23, 32, 1),
    _bl("bl_freqdetect", "freqdetect", 24, 64, 1, lr=3e-4),
    _bl("bl_simplecnn", "simplecnn", 25, 64, 1, lr=3e-4),
    # CLIP as in UnivFD (Ojha et al. 2023): frozen OpenAI ViT-B/32 image encoder, trained linear head only.
    # Added because full fine-tuning at lr 1e-4 (bl_clip_vitb32) stayed at ~60% val macro-F1.
    _bl("bl_clip_vitb32_frozen", "clip_vitb32_frozen", 25.5, 32, 1, lr=1e-3),
    _pm("pmfft_base_s123", "base", 26, seed=123),
    _pm("pmfft_base_s456", "base", 27, seed=456),
    _pm("pmfft_base_s789", "base", 28, seed=789),
    _pm("pmfft_base_s999", "base", 29, seed=999),
    _pm("pmfft_large_wu_s123", "large", 30, seed=123, learning_rate=1e-4, warmup_epochs=1),
    _pm("pmfft_large_wu_s456", "large", 31, seed=456, learning_rate=1e-4, warmup_epochs=1),
    _pm("pmfft_tiny_s123", "tiny", 32, seed=123),
    _pm("pmfft_tiny_s456", "tiny", 33, seed=456),
]
ONLY_JOB = os.environ.get("PMFFT_ONLY_JOB")
if ONLY_JOB:
    JOBS = [j for j in JOBS if j["job_id"] == ONLY_JOB]

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def log(*a):
    print(f"[{datetime.now().strftime('%H:%M:%S')}]", *a, flush=True)

# ----------------------------------------------------------------------------------------------
# Storage backend: Hugging Face Hub (source of truth) or a local folder for dry runs
# ----------------------------------------------------------------------------------------------
class Store:
    def __init__(self):
        self.local = Path(DRY_RUN_DIR) if DRY_RUN_DIR else None
        if self.local is None:
            from huggingface_hub import HfApi
            self.api = HfApi(token=HF_TOKEN)

    def get(self, path):
        if self.local is not None:
            p = self.local / path
            return p if p.exists() else None
        from huggingface_hub import hf_hub_download
        for attempt in range(4):
            try:
                return Path(hf_hub_download(HF_REPO, path, repo_type="model", token=HF_TOKEN,
                                            force_download=True))
            except Exception as e:
                msg = str(e)
                if "404" in msg or "EntryNotFound" in type(e).__name__ or "not found" in msg.lower():
                    return None
                time.sleep(10 * (attempt + 1))
        return None

    def put(self, pairs, message):
        pairs = [(Path(l), r) for l, r in pairs if Path(l).exists()]
        if not pairs:
            return True
        if self.local is not None:
            for l, r in pairs:
                (self.local / r).parent.mkdir(parents=True, exist_ok=True)
                (self.local / r).write_bytes(l.read_bytes())
            return True
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(l)) for l, r in pairs]
        for attempt in range(8):
            try:
                self.api.create_commit(HF_REPO, operations=ops, commit_message=message, repo_type="model")
                return True
            except Exception as e:
                wait = min(600, 30 * (attempt + 1))
                log(f"HF commit failed ({type(e).__name__}: {str(e)[:120]}); retry in {wait}s")
                time.sleep(wait)
        return False

STORE = Store()

def rp(job_id, rel):
    return f"{RUN_NS}/{job_id}/{rel}"

# ----------------------------------------------------------------------------------------------
# Lease coordination
# ----------------------------------------------------------------------------------------------
def lease_path(job_id):
    return f"{RUN_NS}/_coordinator/leases/{job_id}.json"

def read_lease(job_id):
    p = STORE.get(lease_path(job_id))
    if p is None:
        return None
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None

def write_lease(job_id, lease, extra_pairs=(), message=None):
    tmp = WORK_DIR / f"lease_{job_id}.json"
    tmp.write_text(json.dumps(lease, indent=2), encoding="utf-8")
    return STORE.put([(tmp, lease_path(job_id))] + list(extra_pairs), message or f"[{job_id}] lease {lease['status']}")

class Heartbeat:
    """Refreshes the lease every `every_s` seconds while a job runs (epochs can be longer than the stale window)."""
    def __init__(self, job_id, every_s=1800):
        import threading
        self.job_id, self.every_s, self.stop_ev = job_id, every_s, threading.Event()
        self.state = {"epoch": 0}
        self.t = threading.Thread(target=self._run, daemon=True)
    def start(self):
        self.t.start(); return self
    def stop(self):
        self.stop_ev.set()
    def _run(self):
        while not self.stop_ev.wait(self.every_s):
            try:
                lease = read_lease(self.job_id) or {}
                if lease.get("worker") not in (None, WORKER_NAME) or lease.get("status") != "running":
                    continue
                lease["heartbeat"] = now_iso()
                write_lease(self.job_id, lease, message=f"[{self.job_id}] heartbeat {WORKER_NAME}")
            except Exception as e:
                log("heartbeat error", type(e).__name__)


def claim_job():
    for job in sorted(JOBS, key=lambda j: j["priority"]):
        jid = job["job_id"]
        lease = read_lease(jid)
        take = False
        if lease is None or lease.get("status") in ("paused", "failed_retry"):
            take = True
        elif lease.get("status") == "running":
            if lease.get("worker") == WORKER_NAME:
                take = True
            else:
                try:
                    age = (datetime.now(timezone.utc) - datetime.fromisoformat(lease["heartbeat"])).total_seconds()
                except Exception:
                    age = 1e9
                take = age > CONFIG["stale_minutes"] * 60
        if not take:
            continue
        new = {"job_id": jid, "status": "running", "worker": WORKER_NAME, "claimed_at": now_iso(),
               "heartbeat": now_iso(), "epoch": (lease or {}).get("epoch", 0),
               "sessions": (lease or {}).get("sessions", 0) + 1,
               "failures": (lease or {}).get("failures", 0)}  # kept, so that three crashes end the job
        if not write_lease(jid, new, message=f"[{jid}] claimed by {WORKER_NAME}"):
            continue
        time.sleep(random.uniform(4, 9))
        check = read_lease(jid)
        if check and check.get("worker") == WORKER_NAME:
            log(f"Claimed job {jid}")
            return job
    return None

# ----------------------------------------------------------------------------------------------
# Data index: explicit sources, verified file conventions, group-aware fixed split
# ----------------------------------------------------------------------------------------------
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def find_dataset_dir(slug):
    cands = [INPUT_ROOT / slug] + list(INPUT_ROOT.glob(f"datasets/*/{slug}")) + list(INPUT_ROOT.glob(f"*/{slug}"))
    for c in cands:
        if c.is_dir():
            return c
    for root, dirs, _ in os.walk(INPUT_ROOT):
        if Path(root).relative_to(INPUT_ROOT).parts.__len__() > 3:
            dirs[:] = []
            continue
        if slug in dirs:
            return Path(root) / slug
    raise FileNotFoundError(f"dataset {slug} not mounted under {INPUT_ROOT}")

def list_images(d):
    out = []
    for root, dirs, files in os.walk(d):
        dirs.sort()
        for f in sorted(files):
            if Path(f).suffix.lower() in IMG_EXT:
                out.append(Path(root) / f)
    return out

def find_subdir(root, name):
    for r, dirs, _ in os.walk(root):
        if name in dirs:
            return Path(r) / name
    return None

class UnionFind:
    def __init__(self):
        self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)

def build_index():
    items = []  # dict(path, label, source, group, mask, edit)
    # --- class 0: authentic -------------------------------------------------------------------
    mfft = find_dataset_dir("mfft-real")
    for p in list_images(mfft):
        if "_aug_" in p.stem:
            continue  # augmented copies of the same photograph are excluded
        items.append({"path": str(p), "label": 0, "source": "mfft_real", "group": "pexels:" + p.stem})
    places = find_dataset_dir("places365")
    ptrain = find_subdir(places, "train") or places
    cats = sorted([c for c in ptrain.iterdir() if c.is_dir()])
    places_items = []
    for c in cats:
        files = sorted([f for f in c.iterdir() if f.suffix.lower() in IMG_EXT])[:90]
        for f in files:
            places_items.append({"path": str(f), "label": 0, "source": "places365", "group": f"places:{c.name}/{f.stem}"})
    casia = find_dataset_dir("casia-20-image-tampering-detection-dataset")
    au_dir, tp_dir, gt_dir = find_subdir(casia, "Au"), find_subdir(casia, "Tp"), find_subdir(casia, "CASIA 2 Groundtruth")
    uf = UnionFind()
    def casia_ids(stem):
        return re.findall(r"([a-z]{3})_?(\d{5})", stem.lower())
    au_items = []
    for p in list_images(au_dir):
        ids = casia_ids(p.stem)
        key = "casia:" + (ids[0][0] + ids[0][1] if ids else p.stem)
        uf.find(key)
        au_items.append({"path": str(p), "label": 0, "source": "casia_au", "group": key})
    # --- class 2 (real): CASIA tampered with ground truth -------------------------------------
    casia_tp = []
    gt_names = {g.name for g in gt_dir.iterdir()} if gt_dir else set()
    for p in list_images(tp_dir):
        gt = f"{p.stem}_gt.png"
        if gt not in gt_names:
            continue
        ids = ["casia:" + a + b for a, b in casia_ids(p.stem)] or ["casia:" + p.stem]
        for i in ids[1:]:
            uf.union(ids[0], i)
        casia_tp.append({"path": str(p), "label": 2, "source": "casia_tp", "group": ids[0],
                         "mask": str(gt_dir / gt), "edit": "real"})
    for it in au_items + casia_tp:
        it["group"] = uf.find(it["group"])
    # --- class 2 (real): DEFACTO object removal with probe masks ------------------------------
    defacto = find_dataset_dir("defactoinpainting")
    img_dir, pm_dir = find_subdir(defacto, "img"), find_subdir(defacto, "probe_mask")
    pm_names = {m.name for m in pm_dir.iterdir()} if pm_dir else set()
    defacto_items = []
    for p in list_images(img_dir):
        if p.name not in pm_names:
            continue
        coco = p.stem.split("_")[-1]
        defacto_items.append({"path": str(p), "label": 2, "source": "defacto", "group": "coco:" + coco,
                              "mask": str(pm_dir / p.name), "edit": "real"})
    # --- class 1: generators --------------------------------------------------------------------
    gen = {
        "stable_diffusion": [p for p in list_images(find_dataset_dir("stable-diffusion"))],
        "dalle3": list_images(find_dataset_dir("dall-e3")),
        "midjourney": list_images(find_dataset_dir("midjourney")),
    }
    gen_items = {k: [{"path": str(p), "label": 1, "source": k, "group": f"{k}:" + (re.sub(r"_\d+$", "", p.stem) if k == "stable_diffusion" else p.stem)} for p in v]
                 for k, v in gen.items()}
    # --- balanced sampling per class (water-filling across sources) ----------------------------
    rng = random.Random(CONFIG["split_seed"])
    def take(pools, total):
        for v in pools.values():
            rng.shuffle(v)
        quota = {k: 0 for k in pools}
        left, active = total, [k for k in pools if pools[k]]
        while left > 0 and active:
            share = max(1, left // len(active))
            for k in list(active):
                add = min(share, len(pools[k]) - quota[k], left)
                quota[k] += add; left -= add
                if quota[k] >= len(pools[k]):
                    active.remove(k)
                if left == 0:
                    break
        return {k: pools[k][:quota[k]] for k in pools}, quota
    N = CONFIG["per_class"]
    rng.shuffle(places_items)
    n_places = len(places_items)
    places_c0, places_hosts = places_items[: n_places // 2], places_items[n_places // 2:]
    c0, q0 = take({"mfft_real": [i for i in items if i["source"] == "mfft_real"],
                   "places365": places_c0, "casia_au": au_items}, N)
    c1, q1 = take(gen_items, N)
    hosts = [dict(h, label=2, source="synthetic", edit="synthetic") for h in places_hosts]
    c2, q2 = take({"casia_tp": casia_tp, "defacto": defacto_items, "synthetic": hosts}, N)
    selected = [x for d in (c0, c1, c2) for v in d.values() for x in v]
    # synthetic edit type fixed per sample
    for x in selected:
        if x.get("edit") == "synthetic":
            h = int(hashlib.sha1(x["path"].encode()).hexdigest(), 16)
            x["edit_type"] = "splice" if h % 2 == 0 else "inpaint"
            x["source"] = "synthetic_splice" if h % 2 == 0 else "synthetic_inpaint"
    # dedupe by path
    seen, uniq = set(), []
    for x in selected:
        if x["path"] not in seen:
            seen.add(x["path"]); uniq.append(x)
    # group-level split 70/15/15 (fixed)
    for x in uniq:
        u = int(hashlib.sha1((x["group"] + "|split42").encode()).hexdigest()[:12], 16) / float(16 ** 12)
        x["split"] = "train" if u < 0.70 else ("val" if u < 0.85 else "test")
        x["id"] = hashlib.sha1(x["path"].encode()).hexdigest()[:16]
    quotas = {"class0": q0, "class1": q1, "class2": q2}
    return uniq, quotas

# ----------------------------------------------------------------------------------------------
# Synthetic local edits (deterministic for val/test via per-sample RNG)
# ----------------------------------------------------------------------------------------------
def ellipse_mask(size, r):
    w = h = size
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    cx, cy = r.randint(w // 4, 3 * w // 4), r.randint(h // 4, 3 * h // 4)
    rx, ry = r.randint(w // 8, w // 3), r.randint(h // 8, h // 3)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    if r.random() < 0.7:
        m = m.filter(ImageFilter.GaussianBlur(radius=r.uniform(1.0, 3.0)))
    return m

def apply_synthetic(img, donor, edit_type, r, size):
    m = ellipse_mask(size, r)
    a = np.asarray(m, dtype=np.float32) / 255.0
    if edit_type == "splice":
        out = Image.composite(donor, img, m)
    else:
        sm = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=r.uniform(2.0, 4.0))), dtype=np.float32)
        yy, xx = np.indices((size, size))
        cb = (((xx // 2) + (yy // 2)) % 2).astype(np.float32) * 12.0
        sim = np.clip(sm + cb[..., None], 0, 255)
        out = Image.fromarray((np.asarray(img, dtype=np.float32) * (1 - a[..., None]) + sim * a[..., None]).astype(np.uint8))
    return out, (a > 0.1).astype(np.float32)

def jpeg_roundtrip(img, q):
    b = io.BytesIO(); img.save(b, format="JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def degrade(img, deg):
    if deg is None:
        return img
    kind, val = deg
    if kind == "jpeg":
        return jpeg_roundtrip(img, int(val))
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(val)))
    if kind == "rescale":
        s = img.size[0]; t = max(16, int(round(s * float(val))))
        return img.resize((t, t), Image.Resampling.BILINEAR).resize((s, s), Image.Resampling.BILINEAR)
    raise ValueError(kind)

class ForensicDataset(torch.utils.data.Dataset):
    def __init__(self, items, donors, train, size, deg=None):
        self.items, self.donors, self.train, self.size, self.deg = items, donors, train, size, deg

    def __len__(self):
        return len(self.items)

    def _load(self, path):
        try:
            return Image.open(path).convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        except Exception:
            return Image.new("RGB", (self.size, self.size), (128, 128, 128))

    def __getitem__(self, i):
        it = self.items[i]
        img = self._load(it["path"])
        s = self.size
        if it["label"] == 0:
            mask = np.zeros((s, s), np.float32)
        elif it["label"] == 1:
            mask = np.ones((s, s), np.float32)
        elif it.get("edit") == "real":
            try:
                m = Image.open(it["mask"]).convert("L").resize((s, s), Image.Resampling.NEAREST)
                ma = np.asarray(m, dtype=np.float32)
                mask = (ma > 0.5 * max(float(ma.max()), 1e-6)).astype(np.float32) if ma.max() > 0 else np.zeros((s, s), np.float32)
            except Exception:
                mask = np.zeros((s, s), np.float32)
        else:
            r = random.Random() if self.train else random.Random(int(it["id"], 16))
            donor = self._load(self.donors[r.randrange(len(self.donors))]["path"])
            img, mask = apply_synthetic(img, donor, it["edit_type"], r, s)
        img = jpeg_roundtrip(img, CONFIG["jpeg_quality"])  # uniform re-encoding removes file-format cues
        img = degrade(img, self.deg)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), it["label"], torch.from_numpy(mask)[None], i

# ----------------------------------------------------------------------------------------------
# Baselines (pre-trained weights, classification only)
# ----------------------------------------------------------------------------------------------
class BaselineWrapper(nn.Module):
    def __init__(self, net, size=224, renorm=None):
        super().__init__()
        self.net, self.size, self.renorm = net, size, renorm

    def forward(self, x, return_mask=False):
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        if self.renorm is not None:
            m0 = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1); s0 = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
            m1 = torch.tensor(self.renorm[0], device=x.device).view(1, 3, 1, 1); s1 = torch.tensor(self.renorm[1], device=x.device).view(1, 3, 1, 1)
            x = ((x * s0 + m0) - m1) / s1
        return self.net(x)

class FreqDetect(nn.Module):
    def __init__(self, nc=3, bins=64):
        super().__init__()
        self.bins = bins
        self.mlp = nn.Sequential(nn.Linear(bins * 3, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, nc))
    def forward(self, x, return_mask=False):
        mag = torch.log(torch.fft.fftshift(torch.fft.fft2(x.float(), norm="ortho"), dim=(-2, -1)).abs() + 1e-8)
        return self.mlp(F.adaptive_avg_pool2d(mag, (self.bins, 1)).flatten(1))

class SimpleCNN(nn.Module):
    def __init__(self, nc=3):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 256), nn.AdaptiveAvgPool2d(1))
        self.h = nn.Linear(256, nc)
    def forward(self, x, return_mask=False):
        return self.h(self.f(x).flatten(1))

def build_baseline(arch, nc=3):
    import torchvision.models as tvm
    if arch == "resnet18":
        m = tvm.resnet18(weights="DEFAULT"); m.fc = nn.Linear(m.fc.in_features, nc); return BaselineWrapper(m)
    if arch == "resnet50":
        m = tvm.resnet50(weights="DEFAULT"); m.fc = nn.Linear(m.fc.in_features, nc); return BaselineWrapper(m)
    if arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights="DEFAULT"); m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc); return BaselineWrapper(m)
    if arch == "swin_t":
        m = tvm.swin_t(weights="DEFAULT"); m.head = nn.Linear(m.head.in_features, nc); return BaselineWrapper(m)
    if arch == "vit_b16":
        m = tvm.vit_b_16(weights="DEFAULT"); m.heads.head = nn.Linear(m.heads.head.in_features, nc); return BaselineWrapper(m)
    if arch in ("clip_vitb32", "clip_vitb32_frozen"):
        import open_clip
        cm, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        vis = cm.visual
        frozen = arch.endswith("_frozen")
        if frozen:
            for p_ in vis.parameters():
                p_.requires_grad_(False)
        class ClipCls(nn.Module):
            def __init__(self):
                super().__init__(); self.v = vis; self.h = nn.Linear(vis.output_dim, nc)
            def train(self, mode=True):
                super().train(mode)
                if frozen:
                    self.v.eval()  # the frozen encoder always runs in inference mode
                return self
            def forward(self, x):
                if frozen:
                    with torch.no_grad():
                        f = self.v(x)
                else:
                    f = self.v(x)
                return self.h(f.float())
        return BaselineWrapper(ClipCls(), 224, renorm=((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)))
    if arch == "freqdetect":
        return FreqDetect(nc)
    if arch == "simplecnn":
        return SimpleCNN(nc)
    raise ValueError(arch)

# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, has_loc, max_steps=0):
    model.eval()
    probs, labels, idxs, inter_l, union_l, area_l = [], [], [], [], [], []
    for step, (x, y, m, i) in enumerate(loader):
        x, m = x.to(device, non_blocking=True), m.to(device)
        with torch.autocast("cuda", enabled=device.type == "cuda" and CONFIG["mixed_precision"]):
            if has_loc:
                logits, ml = model(x, return_mask=True)
            else:
                logits, ml = model(x), None
        probs.append(torch.softmax(logits.float(), -1).cpu()); labels.append(y); idxs.append(i)
        g = (m > 0.5).float()
        if ml is not None:
            p = (torch.sigmoid(ml.float()) > 0.5).float()
            inter_l.append((p * g).flatten(1).sum(1).cpu()); union_l.append(((p + g) > 0).float().flatten(1).sum(1).cpu())
        else:
            inter_l.append(torch.zeros(len(y))); union_l.append(torch.zeros(len(y)))
        area_l.append(g.flatten(1).mean(1).cpu())
        if max_steps and step + 1 >= max_steps:
            break
    P = torch.cat(probs).numpy(); Y = torch.cat(labels).numpy(); I = torch.cat(idxs).numpy()
    inter = torch.cat(inter_l).numpy(); union = torch.cat(union_l).numpy(); area = torch.cat(area_l).numpy()
    return {"probs": P, "labels": Y, "idx": I, "inter": inter, "union": union, "area": area}

def summarize(ev, items, has_loc):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
    P, Y = ev["probs"], ev["labels"]; pred = P.argmax(1)
    out = {"n": int(len(Y)), "accuracy": float(accuracy_score(Y, pred) * 100),
           "macro_f1": float(f1_score(Y, pred, average="macro", labels=[0, 1, 2], zero_division=0) * 100),
           "confusion_matrix": confusion_matrix(Y, pred, labels=[0, 1, 2]).tolist()}
    pr, rc, f1, sup = precision_recall_fscore_support(Y, pred, labels=[0, 1, 2], zero_division=0)
    out["per_class"] = {CLASS_NAMES[k]: {"precision": float(pr[k] * 100), "recall": float(rc[k] * 100),
                                         "f1": float(f1[k] * 100), "support": int(sup[k])} for k in range(3)}
    conf = P.max(1); correct = (pred == Y).astype(np.float64); bins = np.linspace(0, 1, 16); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    out["ece_15bins"] = float(ece * 100)
    if has_loc:
        t = Y == 2
        out["iou_pooled_class2"] = float(ev["inter"][t].sum() / max(ev["union"][t].sum(), 1e-8) * 100) if t.any() else None
        per = ev["inter"][t] / np.maximum(ev["union"][t], 1e-8)
        out["iou_mean_per_image_class2"] = float(per.mean() * 100) if t.any() else None
    by_src = {}
    srcs = np.array([items[i]["source"] for i in ev["idx"]])
    for s in sorted(set(srcs)):
        sel = srcs == s
        d = {"n": int(sel.sum()), "accuracy": float((pred[sel] == Y[sel]).mean() * 100)}
        if has_loc and (Y[sel] == 2).any():
            tt = sel & (Y == 2)
            d["iou_pooled"] = float(ev["inter"][tt].sum() / max(ev["union"][tt].sum(), 1e-8) * 100)
        by_src[s] = d
    out["by_source"] = by_src
    return out

# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def run_job(job):
    """Returns True if the job finished (or failed) and the worker may take another; False if paused."""
    hb = Heartbeat(job["job_id"]).start()
    try:
        return _run_job(job)
    finally:
        hb.stop()


def _run_job(job):
    jid = job["job_id"]
    seed = job["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = WORK_DIR / jid; run_dir.mkdir(parents=True, exist_ok=True)
    env = {"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "torch": torch.__version__, "python": sys.version.split()[0]}
    try:
        items, quotas = build_index()
        holdout = set(job.get("holdout_sources", []))
        train = [x for x in items if x["split"] == "train" and x["source"] not in holdout]
        val = [x for x in items if x["split"] == "val" and x["source"] not in holdout]
        test = [x for x in items if x["split"] == "test"]
        donors = {s: [x for x in items if x["split"] == s and x["label"] == 0] for s in ("train", "val", "test")}
        manifest = {"job": job, "quotas": quotas, "counts": {
            s: {CLASS_NAMES[c]: sum(1 for x in L if x["label"] == c) for c in range(3)} for s, L in (("train", train), ("val", val), ("test", test))},
            "test_items": [{k: x[k] for k in ("id", "source", "label")} for x in test]}
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        log("Counts:", json.dumps(manifest["counts"]))

        size, nw = CONFIG["img_size"], 4 if device.type == "cuda" else 0
        dl = lambda ds, sh, bs: torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=sh, num_workers=nw,
                                                            pin_memory=device.type == "cuda", drop_last=False,
                                                            persistent_workers=nw > 0)
        bs, acc = job["batch_size"], job["accum_steps"]
        if os.environ.get("PMFFT_BS"):
            bs = int(os.environ["PMFFT_BS"])  # local smoke tests only
        g = torch.Generator(); g.manual_seed(seed)
        train_loader = torch.utils.data.DataLoader(ForensicDataset(train, donors["train"], True, size), batch_size=bs,
                                                   shuffle=True, generator=g, num_workers=nw, pin_memory=device.type == "cuda",
                                                   drop_last=True, persistent_workers=nw > 0)
        val_loader = dl(ForensicDataset(val, donors["val"], False, size), False, bs * 2)
        test_loader = dl(ForensicDataset(test, donors["test"], False, size), False, bs * 2)

        if job["kind"] == "patch_mfft":
            model = build_patch_mfft(job["variant"], img_size=size, num_classes=3, ablation=job.get("ablation"))
            has_loc = True
        else:
            model = build_baseline(job["variant"]); has_loc = False
        model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        lr = job.get("learning_rate", CONFIG["learning_rate"])
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=CONFIG["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG["num_epochs"], eta_min=CONFIG["min_lr"])
        warm = int(job.get("warmup_epochs", 0))
        E, eta_min = CONFIG["num_epochs"], CONFIG["min_lr"]
        def lr_at(epoch, frac):
            """Warm-up jobs only: lr for 0-based `epoch` at fraction `frac` through it."""
            if epoch < warm:
                return lr * min(1.0, (epoch + frac) / warm)
            t = (epoch - warm) / max(1, E - warm)
            return eta_min + (lr - eta_min) * 0.5 * (1 + math.cos(math.pi * t))
        def set_lr(v):
            for g in opt.param_groups:
                g["lr"] = v
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and CONFIG["mixed_precision"])
        ce = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"]); bce = nn.BCEWithLogitsLoss()
        lam = job.get("loss_loc_weight", CONFIG["loss_loc_weight"])

        start_ep, best_f1, history = 0, -1.0, []
        lp = STORE.get(rp(jid, "checkpoints/last.pt"))
        if lp is not None:
            ck = torch.load(lp, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"]); start_ep, best_f1, history = ck["epoch"], ck["best_val_f1"], ck["history"]
            random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"])
            log(f"Resumed {jid} at epoch {start_ep} (best val F1 {best_f1:.2f})")
        (run_dir / "config.json").write_text(json.dumps({"job": job, "config": CONFIG, "env": env, "n_params": n_params,
                                                         "learning_rate": lr, "loss_loc_weight": lam}, indent=1), encoding="utf-8")

        for ep in range(start_ep, CONFIG["num_epochs"]):
            t0 = time.time(); model.train(); tl, tc, tn = 0.0, 0, 0
            opt.zero_grad(set_to_none=True)
            n_steps = max(1, len(train_loader))
            for step, (x, y, m, _) in enumerate(train_loader):
                if warm:
                    set_lr(lr_at(ep, (step + 1) / n_steps))
                x, y, m = x.to(device, non_blocking=True), y.to(device), m.to(device)
                with torch.autocast("cuda", enabled=device.type == "cuda" and CONFIG["mixed_precision"]):
                    if has_loc:
                        logits, ml = model(x, return_mask=True)
                        loss = ce(logits, y) + lam * bce(ml.float(), m)
                    else:
                        logits = model(x); loss = ce(logits, y)
                scaler.scale(loss / acc).backward()
                if (step + 1) % acc == 0 or (step + 1) == len(train_loader):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                tl += loss.item() * len(y); tc += (logits.argmax(-1) == y).sum().item(); tn += len(y)
                if SMOKE and step + 1 >= SMOKE:
                    break
            if warm:
                set_lr(lr_at(ep + 1, 0.0))  # lr for the next epoch's first step (cosine phase)
            else:
                sched.step()
            ev = evaluate(model, val_loader, device, has_loc, max_steps=SMOKE)
            vs = summarize(ev, val, has_loc)
            row = {"epoch": ep + 1, "train_loss": tl / max(tn, 1), "train_acc": tc / max(tn, 1) * 100,
                   "val_acc": vs["accuracy"], "val_macro_f1": vs["macro_f1"], "val_iou_pooled": vs.get("iou_pooled_class2"),
                   "lr": opt.param_groups[0]["lr"], "epoch_seconds": time.time() - t0}
            history.append(row); log(json.dumps(row))
            improved = vs["macro_f1"] > best_f1
            if improved:
                best_f1 = vs["macro_f1"]
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": ep + 1, "best_val_f1": best_f1, "history": history,
                     "py_rng": random.getstate(), "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}
            torch.save(state, run_dir / "last.pt")
            pairs = [(run_dir / "last.pt", rp(jid, "checkpoints/last.pt"))]
            if improved:
                torch.save({"model": model.state_dict(), "epoch": ep + 1, "val_macro_f1": best_f1}, run_dir / "best.pt")
                pairs.append((run_dir / "best.pt", rp(jid, "checkpoints/best.pt")))
            import csv
            with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
            pairs += [(run_dir / "metrics.csv", rp(jid, "metrics/metrics.csv")), (run_dir / "config.json", rp(jid, "config.json")),
                      (run_dir / "manifest.json", rp(jid, "manifest.json"))]
            lease = read_lease(jid) or {}
            if lease.get("worker") not in (None, WORKER_NAME):
                log("Lease taken by another worker; stopping duplicate run."); return True
            lease.update({"job_id": jid, "status": "running", "worker": WORKER_NAME, "heartbeat": now_iso(), "epoch": ep + 1,
                          "best_val_macro_f1": best_f1})
            write_lease(jid, lease, pairs, f"[{jid}] epoch {ep + 1}/{CONFIG['num_epochs']} by {WORKER_NAME}")
            elapsed_h = (time.time() - T_START) / 3600
            per_ep_h = (time.time() - t0) / 3600
            if ep + 1 < CONFIG["num_epochs"] and elapsed_h + per_ep_h * 1.15 > SESSION_BUDGET_H:
                lease.update({"status": "paused", "heartbeat": now_iso()})
                write_lease(jid, lease, message=f"[{jid}] paused at epoch {ep + 1} (session budget)")
                log(f"Session budget reached; paused {jid} at epoch {ep + 1}."); return False

        # ---------------- final test evaluation with best checkpoint ----------------
        bp = run_dir / "best.pt"
        if not bp.exists():
            bpp = STORE.get(rp(jid, "checkpoints/best.pt")); bp = bpp
        model.load_state_dict(torch.load(bp, map_location="cpu", weights_only=False)["model"])
        model.to(device)
        ev = evaluate(model, test_loader, device, has_loc, max_steps=SMOKE)
        res = {"job_id": jid, "n_params": n_params, "n_trainable": n_trainable, "env": env, "best_val_macro_f1": best_f1,
               "test": summarize(ev, test, has_loc), "finished_at": now_iso()}
        np.savez_compressed(run_dir / "test_predictions.npz", probs=ev["probs"], labels=ev["labels"],
                            item_index=ev["idx"], inter=ev["inter"], union=ev["union"], mask_area=ev["area"])
        if job.get("extended_eval"):
            rob = {}
            for deg in [("jpeg", 90), ("jpeg", 75), ("jpeg", 50), ("blur", 1.0), ("blur", 2.0), ("rescale", 0.5)]:
                ldr = dl(ForensicDataset(test, donors["test"], False, size, deg=deg), False, bs * 2)
                rob[f"{deg[0]}_{deg[1]}"] = summarize(evaluate(model, ldr, device, has_loc, max_steps=SMOKE), test, has_loc)
                rob[f"{deg[0]}_{deg[1]}"].pop("by_source", None)
            res["robustness"] = rob
        if device.type == "cuda":
            model.eval(); xb = torch.randn(1, 3, size, size, device=device); xB = torch.randn(32, 3, size, size, device=device)
            with torch.no_grad():
                for _ in range(10): model(xb)
                torch.cuda.synchronize(); t = time.time()
                for _ in range(50): model(xb)
                torch.cuda.synchronize(); lat = (time.time() - t) / 50 * 1000
                for _ in range(3): model(xB)
                torch.cuda.synchronize(); t = time.time()
                for _ in range(10): model(xB)
                torch.cuda.synchronize(); thr = 320 / (time.time() - t)
            res["efficiency"] = {"gpu": env["gpu"], "latency_ms_bs1_fp32": lat, "throughput_img_s_bs32_fp32": thr}
        (run_dir / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        pairs = [(run_dir / "results.json", rp(jid, "results.json")), (run_dir / "test_predictions.npz", rp(jid, "test_predictions.npz"))]
        lease = read_lease(jid) or {}
        lease.update({"status": "completed", "worker": WORKER_NAME, "heartbeat": now_iso(), "completed_at": now_iso(),
                      "test_accuracy": res["test"]["accuracy"], "test_macro_f1": res["test"]["macro_f1"],
                      "test_iou_pooled": res["test"].get("iou_pooled_class2")})
        write_lease(jid, lease, pairs, f"[{jid}] completed")
        log("Completed", jid, json.dumps({k: res["test"][k] for k in ("accuracy", "macro_f1")}))
        return True
    except Exception:
        tb = traceback.format_exc(); log(tb)
        (run_dir / "crash.log").write_text(tb, encoding="utf-8")
        lease = read_lease(jid) or {}
        lease.update({"status": "failed_retry" if lease.get("failures", 0) < 2 else "failed", "worker": WORKER_NAME,
                      "heartbeat": now_iso(), "failures": lease.get("failures", 0) + 1, "last_error": tb[-500:]})
        write_lease(jid, lease, [(run_dir / "crash.log", rp(jid, f"logs/crash_{int(time.time())}.log"))], f"[{jid}] crash")
        return True

def main():
    while (time.time() - T_START) / 3600 < SESSION_BUDGET_H - CLAIM_MARGIN_H:
        job = claim_job()
        if job is None:
            log("No claimable job. Exiting.")
            return
        if not run_job(job):
            return

if __name__ == "__main__" or "ipykernel" in sys.modules:
    main()
