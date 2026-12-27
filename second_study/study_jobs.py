# v3 study. build_study() places this after pilot/pilot_jobs.py; the definitions below replace the pilot's.
# Model selection uses the validation split only (best macro-F1). The selected checkpoint is then scored once on the
# frozen test split and on the extra sets. The two arms differ only in `streams`.
STUDY_SEEDS = (42, 123, 456)
JOBS = []
for _s in STUDY_SEEDS:
    for _name, _st in (("bands", "bands"), ("encoder", "none")):
        JOBS.append(_pj(f"s3_{_name}_s{_s}", len(JOBS) + 1, streams=_st, seed=_s, kind="study"))
# Larger input: 640 px is the median width of the edited images, so most of them are no longer shrunk
for _s in STUDY_SEEDS:
    JOBS.append(_pj(f"s3_encoder640_s{_s}", len(JOBS) + 1, streams="none", seed=_s, kind="study", size=640, batch_size=8, accum_steps=4))
if os.environ.get("PMFFT_ONLY_JOB"):
    JOBS = [j for j in JOBS if j["job_id"] in os.environ["PMFFT_ONLY_JOB"].split(",")]

MANIFEST_SHA256 = "408012566d09b078860e37420b26ae983314cefa5e390c00723d0abd2c05a3d9"
REAL_EDITS, SYN_EDITS = ("casia_tp", "defacto", "sagi_sp"), ()

def fetch_coco(paths, present, out="/tmp/coco_official", base="http://images.cocodataset.org"):
    """Some Kaggle sessions mount an incomplete copy of COCO 2017. Missing photographs come from the official server,
    after a check that it serves the same bytes as the mounted copy. Returns {mounted path: local path}."""
    import io, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    def get(q):
        for k in range(5):
            try:
                with urllib.request.urlopen(base + "/" + "/".join(q.split("/")[-2:]), timeout=60) as r:
                    b = r.read()
                Image.open(io.BytesIO(b)).convert("RGB"); return b
            except Exception:
                if k == 4: raise
                time.sleep(2 * (k + 1))
    def save(q):
        d = Path(out) / Path(q).parent.name / Path(q).name; d.parent.mkdir(parents=True, exist_ok=True)
        if not d.is_file():
            t = d.with_suffix(".part"); t.write_bytes(get(q)); os.replace(t, d)
        return str(d)
    ref = sorted(present)[:: max(1, len(present) // 40)][:40]
    with ThreadPoolExecutor(16) as ex:
        assert ref and all(b == Path(q).read_bytes() for q, b in zip(ref, ex.map(get, ref))), "official COCO files differ from the mounted copy"
        return dict(zip(paths, ex.map(save, paths)))

def build_index():
    """Frozen v3 image list instead of a new sampling; every file must be present."""
    import csv
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(HF_REPO, "data_v3/manifest_v3.csv", token=None if HF_TOKEN.startswith("__") else HF_TOKEN)
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == MANIFEST_SHA256, "manifest_v3.csv is not the frozen version"
    roots = {}
    def local(q):  # /kaggle/input/datasets/<owner>/<dataset>/... -> where this session mounted the dataset
        if not q: return q
        parts = q.split("/"); slug = parts[5]
        if slug not in roots: roots[slug] = str(find_dataset_dir(slug))
        return "/".join([roots[slug]] + parts[6:])
    items = []
    for r in csv.DictReader(open(p, encoding="utf-8")):
        it = {"id": r["id"], "split": r["split"], "label": int(r["label"]), "source": r["source"], "group": r["group"], "path": local(r["path"])}
        if it["label"] == 2:
            it["mask"], it["edit"] = local(r["mask"]), "real"
        items.append(it)
    with ThreadPoolExecutor(32) as ex:
        need = [q for x in items for q in (x["path"], x.get("mask")) if q]
        missing = [q for q, ok in zip(need, ex.map(os.path.isfile, need)) if not ok]
    coco = sorted({q for q in missing if "/coco-2017-dataset/" in q})
    if coco:
        log(f"{len(coco)} COCO files are not mounted in this session; fetching them from the official server")
        gone = set(missing); got = fetch_coco(coco, [q for q in need if "/coco-2017-dataset/" in q and q not in gone])
        for x in items: x["path"] = got.get(x["path"], x["path"])
        missing = [q for q in missing if q not in got]; log(f"Fetched {len(got)} COCO files")
    assert not missing, f"{len(missing)} files missing, e.g. {missing[:3]}"
    random.Random(CONFIG["split_seed"]).shuffle(items)
    return items, {"manifest_sha256": MANIFEST_SHA256, "coco_files_from_official_server": len(coco), "counts": {f"{s}/{sp}": n for (s, sp), n in sorted(Counter((x["source"], x["split"]) for x in items).items())}}

def _strict_load(self, path):
    """An unreadable image stops the run; the v2 loader replaced it by a grey image without notice."""
    for k in range(3):
        try:
            return Image.open(path).convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        except Exception:
            if k == 2: raise
            time.sleep(2)
ForensicDataset._load = _strict_load

GRID = 384  # every model is scored against the same 384 px masks, whatever its input size

class GridDataset(ForensicDataset):
    """Image at the model's input size, mask at GRID."""
    def __getitem__(self, i):
        x, y, m, i = super().__getitem__(i)
        if y != 2:
            return x, y, torch.full((1, GRID, GRID), float(y == 1)), i
        a = np.asarray(Image.open(self.items[i]["mask"]).convert("L").resize((GRID, GRID), Image.Resampling.NEAREST), dtype=np.float32)
        return x, y, torch.from_numpy((a > 0.5 * max(float(a.max()), 1e-6)).astype(np.float32))[None], i

class GridModel(nn.Module):
    """Resizes the probability map to GRID before it is thresholded (as done for TruFor)."""
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x, return_mask=False):
        logits, ml = self.net(x, return_mask=True)
        p = F.interpolate(torch.sigmoid(ml.float()), size=(GRID, GRID), mode="bilinear", align_corners=False)
        return logits, torch.logit(p, eps=1e-6)

def study_evaluation(model, items, size, bs, nw, device, run_dir):
    DS = ForensicDataset
    if size != GRID:
        DS, model = GridDataset, GridModel(model).to(device)
    def run(split, deg=None):
        L = [x for x in items if x["split"] == split]
        dl = torch.utils.data.DataLoader(DS(L, [], False, size, deg=deg), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=device.type == "cuda")
        ev = evaluate(model, dl, device, True, max_steps=SMOKE); s = summarize(ev, L, True); s["localization"] = loc_detail(ev, L, GRID)
        tag = split + ("" if deg is None else f"_{deg[0]}_{deg[1]}")
        np.savez_compressed(run_dir / f"predictions_{tag}.npz", probs=ev["probs"], labels=ev["labels"], item_id=np.array([L[i]["id"] for i in ev["idx"]]),
                            source=np.array([L[i]["source"] for i in ev["idx"]]), inter=ev["inter"], union=ev["union"], mask_area=ev["area"])
        log(tag, f"macro-F1 {s['macro_f1']:.2f}"); return s
    return {"clean": run("val"), "test": {"clean": run("test"), "degraded": {f"{d[0]}_{d[1]}": run("test", d) for d in DEGRADATIONS}}, "extra": run("extra")}
