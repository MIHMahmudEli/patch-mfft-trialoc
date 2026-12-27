# Patch-MFFT pilot (design search). build_pilot.py splices this file into first_study/pipeline_v2.py in place of
# `_run_job`, so the data index, split, synthetic edits, metrics and lease logic are exactly those of the v2 study.
# RULE: the pilot selects a design, so it only ever evaluates on the VALIDATION split. The test split is not touched.

# ----------------------------------------------------------------------------------------------
# Pilot registry
# ----------------------------------------------------------------------------------------------
def _pj(job_id, prio, **kw):
    d = {"job_id": job_id, "kind": "pilot", "priority": prio, "seed": 42, "size": 384, "batch_size": 16, "accum_steps": 2,
         "arch": "hybrid", "streams": "bands", "augment": True, "mask_loss": "bce_dice_nogen"}
    d.update(kw); return d

JOBS = [
    # Key comparison: frequency bands vs the same network whose three side encoders see the raw image instead
    _pj("p_hybrid_bands", 1),
    _pj("p_hybrid_raw_control", 2, streams="raw"),
    _pj("p_hybrid_rgb_only", 3, streams="none"),
    _pj("p_hybrid_bands_noaug", 4, augment=False),
    _pj("p_hybrid_bands_640", 5, size=640, batch_size=8, accum_steps=4),
    # Existing from-scratch Base: each training change alone, then combined with GeM pooling
    _pj("p_base_aug", 6, arch="base_v2", mask_loss="bce"),
    _pj("p_base_maskloss", 7, arch="base_v2", augment=False),
    _pj("p_base_aug_maskloss_gem", 8, arch="base_v2", ablation={"pool_mode": "gem"}),
    # No training: finished v2 checkpoints scored on validation, as reference values for the pilot
    {"job_id": "p_ref_eval", "kind": "ref_eval", "priority": 9, "seed": 42, "size": 384,
     "ref_jobs": ["pmfft_base_s42", "bl_efficientnet_b0", "bl_swin_t"]},
    # Extra seeds for the key comparison (one seed each could not separate bands from control)
    _pj("p_hybrid_bands_s123", 10, seed=123),
    _pj("p_hybrid_raw_control_s123", 11, seed=123, streams="raw"),
    _pj("p_hybrid_bands_s456", 12, seed=456),
    _pj("p_hybrid_raw_control_s456", 13, seed=456, streams="raw"),
]
if os.environ.get("PMFFT_ONLY_JOB"):
    JOBS = [j for j in JOBS if j["job_id"] == os.environ["PMFFT_ONLY_JOB"]]

# ----------------------------------------------------------------------------------------------
# Augmentation (identical distribution for all classes, so it adds no class cue)
# ----------------------------------------------------------------------------------------------
_degrade_v2 = degrade
def degrade(img, deg):
    """v2 degradations plus additive noise, which is never used in training (unseen-corruption check)."""
    if deg is not None and deg[0] == "noise":
        import zlib
        a = np.asarray(img, dtype=np.float32)
        n = np.random.RandomState(zlib.crc32(a.tobytes()) & 0xFFFFFFFF).normal(0, float(deg[1]), a.shape)
        return Image.fromarray(np.clip(a + n, 0, 255).astype(np.uint8))
    return _degrade_v2(img, deg)

def random_crop(img, mask, label, r):
    """Crop size is drawn without looking at the class; an edited image's window must contain an edited pixel."""
    s = img.size[0]; c = int(round(s * r.uniform(0.6, 1.0)))
    ys, xs = np.nonzero(mask > 0.5) if label == 2 else ((), ())
    if len(ys):
        k = r.randrange(len(ys)); y, x = int(ys[k]), int(xs[k])
        y0 = r.randint(max(0, y - c + 1), min(y, s - c)); x0 = r.randint(max(0, x - c + 1), min(x, s - c))
    else:
        y0, x0 = r.randint(0, s - c), r.randint(0, s - c)
    img = img.crop((x0, y0, x0 + c, y0 + c)).resize((s, s), Image.Resampling.BILINEAR)
    m = Image.fromarray((mask[y0:y0 + c, x0:x0 + c] > 0.5).astype(np.uint8) * 255).resize((s, s), Image.Resampling.NEAREST)
    return img, (np.asarray(m) > 127).astype(np.float32)

class AugmentedTrainDataset(ForensicDataset):
    def __getitem__(self, i):
        it, s, r = self.items[i], self.size, random.Random()
        img = self._load(it["path"])
        if it["label"] == 0:
            mask = np.zeros((s, s), np.float32)
        elif it["label"] == 1:
            mask = np.ones((s, s), np.float32)
        elif it.get("edit") == "real":
            try:
                ma = np.asarray(Image.open(it["mask"]).convert("L").resize((s, s), Image.Resampling.NEAREST), dtype=np.float32)
                mask = (ma > 0.5 * max(float(ma.max()), 1e-6)).astype(np.float32) if ma.max() > 0 else np.zeros((s, s), np.float32)
            except Exception:
                mask = np.zeros((s, s), np.float32)
        else:
            donor = self._load(self.donors[r.randrange(len(self.donors))]["path"])
            img, mask = apply_synthetic(img, donor, it["edit_type"], r, s)
        if r.random() < 0.5:
            img, mask = random_crop(img, mask, it["label"], r)
        if r.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT); mask = mask[:, ::-1]
        img = jpeg_roundtrip(img, CONFIG["jpeg_quality"])
        if r.random() < 0.3:
            img = degrade(img, ("blur", r.uniform(0.2, 2.0)))
        if r.random() < 0.3:
            img = degrade(img, ("rescale", r.uniform(0.5, 1.0)))
        if r.random() < 0.5:
            img = degrade(img, ("jpeg", r.randint(50, 95)))
        x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), it["label"], torch.from_numpy(mask.copy())[None], i

# ----------------------------------------------------------------------------------------------
# Hybrid model: ImageNet EfficientNet-B0 image stream + three side encoders + cross-stream attention
# ----------------------------------------------------------------------------------------------
class HybridMFFT(nn.Module):
    """streams='bands': side encoders see the low/mid/high radial FFT bands (the Patch-MFFT idea).
    streams='raw'  : side encoders see the raw image; same parameters and compute (control).
    streams='none' : image stream only."""
    def __init__(self, size=384, streams="bands", dim=256, heads=8, depth=2, nc=3):
        super().__init__()
        import torchvision.models as tvm
        self.backbone = tvm.efficientnet_b0(weights="DEFAULT").features
        self.streams, self.dim = streams, dim
        self.n_side = 0 if streams == "none" else 3
        if streams == "bands":
            self.decomposer = RadialFourierDecomposition(size, 3)
        self.side = nn.ModuleList([nn.Sequential(
            DepthwiseSeparableConvBlock(3, 32, 2), DepthwiseSeparableConvBlock(32, 64, 2),
            DepthwiseSeparableConvBlock(64, 128, 2), DepthwiseSeparableConvBlock(128, dim, 2)) for _ in range(self.n_side)])
        self.proj = nn.Sequential(nn.Conv2d(112, dim, 1, bias=False), nn.BatchNorm2d(dim))
        self.stream_embed = nn.Parameter(torch.zeros(1 + self.n_side, 1, dim)); nn.init.trunc_normal_(self.stream_embed, std=0.02)
        self.mha = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        def cbg(i, o, k=3): return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.GELU())
        self.merge = cbg(dim * (1 + self.n_side), dim, 1)
        self.dec8, self.dec4 = cbg(dim + 40, 96), cbg(96 + 24, 48)
        self.mask_out = nn.Conv2d(48, 1, 1)
        self.head = nn.Sequential(nn.Linear(1280 + dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, nc))

    def new_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]

    def forward(self, x, return_mask=False):
        B, _, H, W = x.shape
        h, f = x, {}
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            if i in (2, 3, 5):
                f[i] = h
        feats = [self.proj(f[5])]
        if self.n_side:
            inp = self.decomposer(x) if self.streams == "bands" else [x] * 3
            feats += [enc(b) for enc, b in zip(self.side, inp)]
        gh, gw = feats[0].shape[-2:]
        t = torch.cat([z.flatten(2).transpose(1, 2) + self.stream_embed[k] for k, z in enumerate(feats)], dim=1)
        for mha, norm in zip(self.mha, self.norms):
            t = norm(t + mha(t, t, t, need_weights=False)[0])
        fused = self.merge(t.reshape(B, len(feats), gh, gw, self.dim).permute(0, 1, 4, 2, 3).reshape(B, -1, gh, gw))
        gem = fused.float().clamp(min=1e-4).pow(3).mean((-2, -1)).pow(1 / 3)
        logits = self.head(torch.cat([h.mean((-2, -1)), gem.to(h.dtype)], 1))
        if not return_mask:
            return logits
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec8(torch.cat([up(fused, f[3]), f[3]], 1))
        d = self.dec4(torch.cat([up(d, f[2]), f[2]], 1))
        return logits, F.interpolate(self.mask_out(d), size=(H, W), mode="bilinear", align_corners=False)

def mask_loss_fn(kind, ml, m, y):
    """'bce': v2 loss (generated images count as all-edited). 'bce_dice_nogen': generated images are left out of the
    mask loss, and a per-image soft Dice term is added for edited images with a non-empty mask."""
    ml = ml.float()
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(ml, m)
    keep = y != 1
    if not keep.any():
        return ml.sum() * 0.0
    ml, m, y = ml[keep], m[keep], y[keep]
    loss = F.binary_cross_entropy_with_logits(ml, m)
    e = (y == 2) & (m.flatten(1).sum(1) > 0)
    if e.any():
        p, g = torch.sigmoid(ml[e]).flatten(1), m[e].flatten(1)
        loss = loss + (1 - (2 * (p * g).sum(1) + 1) / (p.sum(1) + g.sum(1) + 1)).mean()
    return loss

# ----------------------------------------------------------------------------------------------
# Validation-only evaluation
# ----------------------------------------------------------------------------------------------
REAL_EDITS, SYN_EDITS = ("casia_tp", "defacto"), ("synthetic_splice", "synthetic_inpaint")
DEGRADATIONS = [("jpeg", 75), ("jpeg", 50), ("blur", 1.0), ("blur", 2.0), ("rescale", 0.5), ("noise", 8.0)]

def loc_detail(ev, items, size):
    src = np.array([items[i]["source"] for i in ev["idx"]]); gt = ev["area"] * size * size
    pred = ev["union"] - gt + ev["inter"]; out = {}
    for name, group in (("real", REAL_EDITS), ("synthetic", SYN_EDITS)):
        s = np.isin(src, group)
        if s.any():
            out[f"iou_{name}"] = float(ev["inter"][s].sum() / max(ev["union"][s].sum(), 1e-8) * 100)
            out[f"iou_{name}_mean_per_image"] = float((ev["inter"][s] / np.maximum(ev["union"][s], 1e-8)).mean() * 100)
            out[f"area_ratio_{name}"] = float(pred[s].sum() / max(gt[s].sum(), 1e-8))
    a = ev["labels"] == 0
    if a.any():
        out["false_mask_area_authentic_pct"] = float(pred[a].mean() / size ** 2 * 100)
    return out

def full_validation(model, val, donors, size, bs, nw, device, has_loc, run_dir, tag=""):
    def run(deg=None):
        dl = torch.utils.data.DataLoader(ForensicDataset(val, donors, False, size, deg=deg), batch_size=bs, shuffle=False,
                                         num_workers=nw, pin_memory=device.type == "cuda")
        ev = evaluate(model, dl, device, has_loc, max_steps=SMOKE)
        s = summarize(ev, val, has_loc)
        if has_loc:
            s["localization"] = loc_detail(ev, val, size)
        return ev, s
    ev, clean = run()
    np.savez_compressed(run_dir / f"val_predictions{tag}.npz", probs=ev["probs"], labels=ev["labels"], item_index=ev["idx"],
                        item_id=np.array([val[i]["id"] for i in ev["idx"]]), source=np.array([val[i]["source"] for i in ev["idx"]]),
                        inter=ev["inter"], union=ev["union"], mask_area=ev["area"])
    rob = {}
    for d in DEGRADATIONS:
        rob[f"{d[0]}_{d[1]}"] = run(d)[1]; log(tag or "model", d, f"macro-F1 {rob[f'{d[0]}_{d[1]}']['macro_f1']:.2f}")
    return {"clean": clean, "degraded": rob}

# ----------------------------------------------------------------------------------------------
# Pilot job runner (checkpoint / lease protocol as in v2)
# ----------------------------------------------------------------------------------------------
def _finish(jid, run_dir, res, extra):
    (run_dir / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pairs = [(run_dir / "results.json", rp(jid, "results.json"))]
    pairs += [(p, rp(jid, p.name)) for p in sorted(run_dir.glob("val_predictions*.npz"))]
    lease = read_lease(jid) or {}
    lease.update({"status": "completed", "worker": WORKER_NAME, "heartbeat": now_iso(), "completed_at": now_iso(), **extra})
    write_lease(jid, lease, pairs, f"[{jid}] completed"); log("Completed", jid, json.dumps(extra))

def _run_job(job):
    jid, seed, size = job["job_id"], job["seed"], job["size"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = WORK_DIR / jid; run_dir.mkdir(parents=True, exist_ok=True)
    env = {"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "torch": torch.__version__}
    nw = 4 if device.type == "cuda" else 0
    try:
        items, quotas = build_index()
        train, val = ([x for x in items if x["split"] == s] for s in ("train", "val"))
        donors = {s: [x for x in items if x["split"] == s and x["label"] == 0] for s in ("train", "val")}
        counts = {s: {CLASS_NAMES[c]: sum(1 for x in L if x["label"] == c) for c in range(3)} for s, L in (("train", train), ("val", val))}
        (run_dir / "manifest.json").write_text(json.dumps({"job": job, "quotas": quotas, "counts": counts, "evaluated_on": "val",
            "val_items": [{k: x[k] for k in ("id", "source", "label")} for x in val]}), encoding="utf-8")
        log("Counts:", json.dumps(counts))

        if job["kind"] == "ref_eval":
            res = {"job_id": jid, "env": env, "evaluated_on": "val", "refs": {}}
            for ref in job["ref_jobs"]:
                cp = STORE.get(f"runs_v2/{ref}/checkpoints/best.pt")
                if cp is None:
                    raise FileNotFoundError(f"no v2 checkpoint for {ref}")
                has_loc = ref.startswith("pmfft_")
                model = build_patch_mfft("base", img_size=size) if has_loc else build_baseline(ref[3:])
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                model.load_state_dict(ck["model"]); model.to(device)
                r = full_validation(model, val, donors["val"], size, 32, nw, device, has_loc, run_dir, tag="_" + ref)
                # integrity check: the recomputed clean score must reproduce the one stored during v2 training
                r["stored_val_macro_f1"], r["epoch"] = ck["val_macro_f1"], ck["epoch"]
                res["refs"][ref] = r; log(ref, "val F1 recomputed", r["clean"]["macro_f1"], "stored", ck["val_macro_f1"])
            _finish(jid, run_dir, res, {"val_macro_f1": {k: v["clean"]["macro_f1"] for k, v in res["refs"].items()}})
            return True

        bs, acc = int(os.environ.get("PMFFT_BS", job["batch_size"])), job["accum_steps"]
        g = torch.Generator(); g.manual_seed(seed)
        ds = (AugmentedTrainDataset if job["augment"] else ForensicDataset)(train, donors["train"], True, size)
        train_loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, generator=g, num_workers=nw, drop_last=True,
                                                   pin_memory=device.type == "cuda", persistent_workers=nw > 0)
        val_loader = torch.utils.data.DataLoader(ForensicDataset(val, donors["val"], False, size), batch_size=bs * 2, shuffle=False,
                                                 num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0)
        E, wd, lr = CONFIG["num_epochs"], CONFIG["weight_decay"], CONFIG["learning_rate"]
        if job["arch"] == "hybrid":
            model = HybridMFFT(size, job["streams"]).to(device)
            groups = [{"params": list(model.backbone.parameters()), "lr": 1e-4}, {"params": model.new_parameters(), "lr": lr}]
        else:
            model = build_patch_mfft("base", img_size=size, num_classes=3, ablation=job.get("ablation")).to(device)
            groups = [{"params": list(model.parameters()), "lr": lr}]
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E, eta_min=CONFIG["min_lr"])
        amp = device.type == "cuda" and CONFIG["mixed_precision"]
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
        ce = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"]); lam = CONFIG["loss_loc_weight"]

        start_ep, best_f1, history = 0, -1.0, []
        lp = STORE.get(rp(jid, "checkpoints/last.pt"))
        if lp is not None:
            ck = torch.load(lp, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"]); start_ep, best_f1, history = ck["epoch"], ck["best_val_f1"], ck["history"]
            g.manual_seed(seed + 1000 * start_ep)  # continue with a new shuffle order, not a repeat of epoch 1
            log(f"Resumed {jid} at epoch {start_ep} (best val F1 {best_f1:.2f})")
        (run_dir / "config.json").write_text(json.dumps({"job": job, "config": CONFIG, "env": env, "n_params": n_params,
            "lr_groups": [x["initial_lr"] for x in opt.param_groups], "degradations": DEGRADATIONS}, indent=1), encoding="utf-8")

        for ep in range(start_ep, E):
            t0 = time.time(); model.train(); tl = tm = 0.0; tc = tn = 0
            opt.zero_grad(set_to_none=True)
            for step, (x, y, m, _) in enumerate(train_loader):
                x, y, m = x.to(device, non_blocking=True), y.to(device), m.to(device)
                with torch.autocast("cuda", enabled=amp):
                    logits, ml = model(x, return_mask=True)
                lm = mask_loss_fn(job["mask_loss"], ml, m, y); loss = ce(logits.float(), y) + lam * lm
                scaler.scale(loss / acc).backward()
                if (step + 1) % acc == 0 or (step + 1) == len(train_loader):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                tl += loss.item() * len(y); tm += lm.item() * len(y); tc += (logits.argmax(-1) == y).sum().item(); tn += len(y)
                if SMOKE and step + 1 >= SMOKE:
                    break
            train_s = time.time() - t0
            sched.step()
            ev = evaluate(model, val_loader, device, True, max_steps=SMOKE)
            vs, ld = summarize(ev, val, True), loc_detail(ev, val, size)
            row = {"epoch": ep + 1, "train_loss": tl / max(tn, 1), "train_mask_loss": tm / max(tn, 1), "train_acc": tc / max(tn, 1) * 100,
                   "val_acc": vs["accuracy"], "val_macro_f1": vs["macro_f1"], "val_iou_real": ld.get("iou_real"),
                   "val_iou_synthetic": ld.get("iou_synthetic"), "val_area_ratio_real": ld.get("area_ratio_real"),
                   "lr": opt.param_groups[-1]["lr"], "train_seconds": train_s, "epoch_seconds": time.time() - t0}
            history.append(row); log(json.dumps(row))
            improved = vs["macro_f1"] > best_f1
            best_f1 = max(best_f1, vs["macro_f1"])
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": ep + 1, "best_val_f1": best_f1, "history": history}, run_dir / "last.pt")
            pairs = [(run_dir / "last.pt", rp(jid, "checkpoints/last.pt"))]
            if improved:  # same selection rule as v2: best validation macro-F1
                torch.save({"model": model.state_dict(), "epoch": ep + 1, "val_macro_f1": best_f1}, run_dir / "best.pt")
                pairs.append((run_dir / "best.pt", rp(jid, "checkpoints/best.pt")))
            import csv
            with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
            pairs += [(run_dir / n, rp(jid, r)) for n, r in (("metrics.csv", "metrics/metrics.csv"), ("config.json", "config.json"), ("manifest.json", "manifest.json"))]
            lease = read_lease(jid) or {}
            if lease.get("worker") not in (None, WORKER_NAME):
                log("Lease taken by another worker; stopping duplicate run."); return True
            lease.update({"job_id": jid, "status": "running", "worker": WORKER_NAME, "heartbeat": now_iso(), "epoch": ep + 1,
                          "best_val_macro_f1": best_f1, "val_iou_real": ld.get("iou_real")})
            write_lease(jid, lease, pairs, f"[{jid}] epoch {ep + 1}/{E} by {WORKER_NAME}")
            if ep + 1 < E and (time.time() - T_START) / 3600 + (time.time() - t0) / 3600 * 1.15 > SESSION_BUDGET_H:
                lease.update({"status": "paused", "heartbeat": now_iso()})
                write_lease(jid, lease, message=f"[{jid}] paused at epoch {ep + 1} (session budget)")
                log(f"Session budget reached; paused {jid} at epoch {ep + 1}."); return False

        bp = run_dir / "best.pt"
        if not bp.exists():
            bp = STORE.get(rp(jid, "checkpoints/best.pt"))
        ck = torch.load(bp, map_location="cpu", weights_only=False); model.load_state_dict(ck["model"])
        val_res = full_validation(model, val, donors["val"], size, bs * 2, nw, device, True, run_dir)
        _finish(jid, run_dir, {"job_id": jid, "job": job, "n_params": n_params, "env": env, "evaluated_on": "val", "best_epoch": ck["epoch"],
                               "val": val_res, "finished_at": now_iso()},
                {"val_macro_f1": val_res["clean"]["macro_f1"], "val_iou_real": val_res["clean"]["localization"].get("iou_real")})
        return True
    except Exception:
        tb = traceback.format_exc(); log(tb)
        (run_dir / "crash.log").write_text(tb, encoding="utf-8")
        lease = read_lease(jid) or {}
        lease.update({"status": "failed_retry" if lease.get("failures", 0) < 2 else "failed", "worker": WORKER_NAME,
                      "heartbeat": now_iso(), "failures": lease.get("failures", 0) + 1, "last_error": tb[-500:]})
        write_lease(jid, lease, [(run_dir / "crash.log", rp(jid, f"logs/crash_{int(time.time())}.log"))], f"[{jid}] crash")
        return True

