# Corpus v3: index, per-image checks and shortcut audit (CPU, no secrets, writes only to /kaggle/working).
# build_kernels.py prepends the v2 helper functions, so group names and the split hash are those of v2:
# an image that was in the v2 test split can only be in the v3 test split.
#
# Changes against v2
#  * authentic COCO originals of the DEFACTO and SAGI-D images are added to class 0, in the same split as the edit
#  * the checkerboard "simulated inpainting" and the synthetic splices are replaced by SAGI-D inpaintings
#    (spliced variants only: pixels outside the mask come from the photograph)
#  * HD-Painter is not used for training: its files are upscaled to 2048 px, and the first build showed that the
#    spectrum of the 384 px input alone separated them from authentic COCO images (68.6% balanced accuracy)
#  * extra sets, never used for training: SAGI-D fully regenerated images and HD-Painter edits (COCO, test groups),
#    and SAGI-D OpenImages
import csv, multiprocessing as mp
from collections import Counter, defaultdict

OUT = Path("/kaggle/working"); SIZE = 384; PER_CLASS = 20000; MARGIN = 1.12
LIMIT = int(os.environ.get("V3_LIMIT", "0"))      # >0: tiny run for testing
if LIMIT:
    PER_CLASS = LIMIT
T0 = time.time()
def say(*a): print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)

def split_of(group):
    u = int(hashlib.sha1((group + "|split42").encode()).hexdigest()[:12], 16) / float(16 ** 12)
    return "train" if u < 0.70 else ("val" if u < 0.85 else "test")

def water_fill(sizes, total):
    quota, left, active = {k: 0 for k in sizes}, total, [k for k in sizes if sizes[k]]
    while left > 0 and active:
        share = max(1, left // len(active))
        for k in list(active):
            add = min(share, sizes[k] - quota[k], left); quota[k] += add; left -= add
            if quota[k] >= sizes[k]: active.remove(k)
            if left == 0: break
    return quota

# ------------------------------------------------------------------ candidates
def candidates():
    C = defaultdict(list)
    mfft = find_dataset_dir("mfft-real")
    for p in list_images(mfft):
        if "_aug_" not in p.stem:
            C["mfft_real"].append(dict(path=str(p), label=0, group="pexels:" + p.stem))
    places = find_dataset_dir("places365"); ptrain = find_subdir(places, "train") or places
    for c in sorted(x for x in ptrain.iterdir() if x.is_dir()):
        for f in sorted(x for x in c.iterdir() if x.suffix.lower() in IMG_EXT)[:90]:
            C["places365"].append(dict(path=str(f), label=0, group=f"places:{c.name}/{f.stem}"))
    say("photographs listed")
    casia = find_dataset_dir("casia-20-image-tampering-detection-dataset")
    au, tp, gt = find_subdir(casia, "Au"), find_subdir(casia, "Tp"), find_subdir(casia, "CASIA 2 Groundtruth")
    uf = UnionFind(); ids_of = lambda s: re.findall(r"([a-z]{3})_?(\d{5})", s.lower())
    for p in list_images(au):
        ids = ids_of(p.stem); key = "casia:" + (ids[0][0] + ids[0][1] if ids else p.stem); uf.find(key)
        C["casia_au"].append(dict(path=str(p), label=0, group=key))
    gt_names = {g.name for g in gt.iterdir()}
    for p in list_images(tp):
        if f"{p.stem}_gt.png" not in gt_names: continue
        ids = ["casia:" + a + b for a, b in ids_of(p.stem)] or ["casia:" + p.stem]
        for i in ids[1:]: uf.union(ids[0], i)
        C["casia_tp"].append(dict(path=str(p), label=2, group=ids[0], mask=str(gt / f"{p.stem}_gt.png"), tool="casia"))
    for it in C["casia_au"] + C["casia_tp"]: it["group"] = uf.find(it["group"])
    coco = find_dataset_dir("coco-2017-dataset"); cpath = {}
    for sub in ("train2017", "val2017", "test2017"):
        d = find_subdir(coco, sub)
        for e in os.scandir(d): cpath[e.name.split(".")[0]] = e.path
    say("COCO images:", len(cpath))
    df = find_dataset_dir("defactoinpainting"); im, pm = find_subdir(df, "img"), find_subdir(df, "probe_mask")
    pmn = {m.name for m in pm.iterdir()}
    for p in list_images(im):
        if p.name in pmn:
            k = p.stem.split("_")[-1]
            C["defacto"].append(dict(path=str(p), label=2, group="coco:" + k, mask=str(pm / p.name), tool="defacto", orig=cpath.get(k, "")))
    sg = find_dataset_dir("sagi-d")
    with open(next(sg.rglob("sagid.csv")), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    root = next(x for x in (sg, sg / "sagid") if (x / "train").is_dir())
    for r in rows:
        ip, mk, sr = (root.joinpath(*r[k].split("\\")[1:]) for k in ("img_path", "mask_path", "src_path"))
        base, tool = r["img_path"].split("\\")[2:4]
        if tool == "mixed": continue
        it = dict(path=str(ip), label=2, mask=str(mk), orig=str(sr), tool=tool + ":" + r["diffusion_model"])
        if base == "coco":
            it["group"] = "coco:" + sr.stem
            C["sagi_sp" if r["type"] == "sp" else "sagi_fr"].append(it)
        elif base == "openimages" and r["type"] == "sp":
            it["group"] = "openimages:" + sr.stem; C["sagi_oi_sp"].append(it)
    gen = {"stable_diffusion": "stable-diffusion", "dalle3": "dall-e3", "midjourney": "midjourney"}
    for k, slug in gen.items():
        for p in list_images(find_dataset_dir(slug)):
            C[k].append(dict(path=str(p), label=1, group=f"{k}:" + (re.sub(r"_\d+$", "", p.stem) if k == "stable_diffusion" else p.stem)))
    for s, L in C.items():
        for it in L: it["source"] = s; it["split"] = split_of(it["group"]); it["id"] = hashlib.sha1(it["path"].encode()).hexdigest()[:16]
    return C, cpath

# ------------------------------------------------------------------ per-image check
def spectrum(g):
    """Log radial power spectrum of the 384 px grey image, 24 bins."""
    P = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    return np.log(np.bincount(BIN, P.ravel(), 25)[:24] / np.bincount(BIN, minlength=25)[:24] + 1e-6)
_y, _x = np.indices((SIZE, SIZE)) - SIZE // 2
BIN = np.minimum((np.hypot(_x, _y) / (SIZE / 2) * 24).astype(int), 24).ravel()

def check(it):
    out = dict(it, ok=False)
    try:
        raw = Image.open(it["path"]); out["fmt"] = raw.format; out["w"], out["h"] = raw.size
        img = raw.convert("RGB"); out["bytes"] = os.path.getsize(it["path"])
        small = img.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        b = io.BytesIO(); small.save(b, format="JPEG", quality=95)
        out["spec"] = spectrum(np.asarray(Image.open(b).convert("L"), np.float32)).tolist()
        if it.get("mask"):
            m = np.asarray(Image.open(it["mask"]).convert("L")); out["mw"], out["mh"] = m.shape[1], m.shape[0]
            mb = m > 0.5 * max(int(m.max()), 1); out["area"] = float(mb.mean())
            m384 = np.asarray(Image.fromarray(mb.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 127
            out["area384"] = float(m384.mean())
            if it.get("orig"):
                o = Image.open(it["orig"]).convert("RGB"); out["ow"], out["oh"] = o.size
                # compared at 384 px; a band around the mask border is excluded from "outside"
                d = np.abs(np.asarray(small, np.float32) - np.asarray(o.resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.float32)).mean(2)
                near = np.asarray(Image.fromarray(m384.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(15))) > 0
                out["d_in"] = float(d[m384].mean()) if m384.any() else None
                out["d_out"] = float(d[~near].mean()) if (~near).any() else None
            if not (0 < out["area384"] < 0.95): out["why"] = "mask empty at 384 px or covers the image"; return out
        out["ok"] = True
    except Exception as e:
        out["why"] = f"{type(e).__name__}: {str(e)[:80]}"
    return out

def run_checks(L, tag):
    with mp.Pool(min(8, (os.cpu_count() or 4) * 2)) as pool:
        res = pool.map(check, L, chunksize=32)
    say(tag, "checked", len(res), "rejected", sum(not r["ok"] for r in res)); return res

# ------------------------------------------------------------------ build
def main():
    rng = random.Random(42); C, cpath = candidates()
    say("candidates", {k: len(v) for k, v in C.items()})
    v2_edit = [k for k in C["defacto"] if k["orig"]]; say("DEFACTO images with a COCO 2017 original:", len(v2_edit), "of", len(C["defacto"]))
    C["defacto"] = v2_edit
    for v in C.values(): rng.shuffle(v)
    # one edit per COCO photograph: DEFACTO and SAGI-D never share a host
    seen, dedup = set(), []
    for it in C["defacto"]:
        if it["group"] not in seen: seen.add(it["group"]); dedup.append(it)
    say("DEFACTO one per host:", len(dedup)); C["defacto"] = dedup
    by_tool = defaultdict(list)
    for it in C["sagi_sp"]:
        if it["group"] not in seen: by_tool[it["tool"].split(":")[0]].append(it)
    unseen_tool = [dict(it, source="sagi_hdpainter") for it in by_tool.pop("hdpainter") if it["split"] == "test"]
    say("SAGI-D spliced by tool:", {k: len(v) for k, v in by_tool.items()})
    stats, chosen = [], []
    def take(pools, total):
        q = water_fill({k: len(v) for k, v in pools.items()}, total); got = {}
        for k, v in pools.items():
            res = run_checks(v[: int(math.ceil(q[k] * MARGIN)) + 5], k); stats.extend(r for r in res if not r["ok"])
            got[k] = [r for r in res if r["ok"]][: q[k]]
        return got
    # class 2
    qe = water_fill({"casia_tp": len(C["casia_tp"]), "defacto": len(C["defacto"]), "sagi_sp": sum(map(len, by_tool.values()))}, PER_CLASS)
    say("class 2 quotas", qe)
    ed = take({"casia_tp": C["casia_tp"]}, qe["casia_tp"]); ed.update(take({"defacto": C["defacto"]}, qe["defacto"]))
    ed["sagi_sp"] = [x for v in take(by_tool, qe["sagi_sp"]).values() for x in v]
    # class 0: COCO originals are the untouched hosts of selected edits, half from each edit source
    qa = water_fill({"mfft_real": len(C["mfft_real"]), "places365": len(C["places365"]), "casia_au": len(C["casia_au"]), "coco_au": 10 ** 6}, PER_CLASS)
    hosts = []
    for s, n in (("defacto", qa["coco_au"] // 2), ("sagi_sp", qa["coco_au"] - qa["coco_au"] // 2)):
        L = list(ed[s]); rng.shuffle(L)
        for it in L[:n]:
            k = it["group"].split(":")[1]; p = cpath.get(k) or it["orig"]
            hosts.append(dict(path=p, label=0, group=it["group"], split=it["split"], source="coco_au", tool="host:" + s,
                              id=hashlib.sha1(p.encode()).hexdigest()[:16]))
    au = take({k: C[k] for k in ("mfft_real", "places365", "casia_au")}, PER_CLASS - len(hosts)); au["coco_au"] = [r for r in run_checks(hosts, "coco_au") if r["ok"]]
    ge = take({k: C[k] for k in ("stable_diffusion", "dalle3", "midjourney")}, PER_CLASS)
    chosen = [x for d in (au, ge, ed) for v in d.values() for x in v]
    # extra evaluation-only sets
    nx = 1500 if not LIMIT else LIMIT
    fr = [it for it in C["sagi_fr"] if it["split"] == "test" and it["group"] not in seen]
    oi = C["sagi_oi_sp"]
    extra = []
    for k, v in (("sagi_fr", fr), ("sagi_hdpainter", unseen_tool), ("sagi_oi_sp", oi)):
        extra += [dict(r, split="extra") for r in run_checks(v[: int(nx * MARGIN)], k) if r["ok"]][:nx]
    oih = [dict(path=r["orig"], label=0, group=r["group"], split="extra", source="openimages_au", id=hashlib.sha1(r["orig"].encode()).hexdigest()[:16])
           for r in extra if r["source"] == "sagi_oi_sp"]
    extra += [r for r in run_checks(oih, "openimages_au") if r["ok"]]
    allx = chosen + extra
    assert len({x["path"] for x in allx}) == len(allx), "duplicate path"
    gs = defaultdict(set)
    for x in chosen: gs[x["group"]].add(x["split"])
    assert all(len(v) == 1 for v in gs.values()), "a group crosses splits"
    cols = ["id", "split", "label", "source", "tool", "group", "path", "mask", "orig", "fmt", "w", "h", "bytes", "area", "area384", "mw", "mh", "ow", "oh", "d_in", "d_out"]
    with open(OUT / "manifest_v3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(allx)
    np.savez_compressed(OUT / "spectra_v3.npz", id=np.array([x["id"] for x in allx]), spec=np.array([x["spec"] for x in allx], np.float32))
    (OUT / "rejected_v3.json").write_text(json.dumps([{k: r.get(k) for k in ("path", "source", "why", "area384")} for r in stats], indent=0))
    say("counts", {f"{s}/{sp}": n for (s, sp), n in sorted(Counter((x["source"], x["split"]) for x in allx).items())})
    sheet(allx); say("done", len(chosen), "corpus images and", len(extra), "extra images")

def sheet(allx):
    """Contact sheet: 6 random edits per edited source (edited | mask | original), for checking by eye."""
    r = random.Random(1); T = 150
    for s in ("casia_tp", "defacto", "sagi_sp", "sagi_fr", "sagi_hdpainter", "sagi_oi_sp"):
        L = [x for x in allx if x["source"] == s]; L = r.sample(L, min(6, len(L)))
        im = Image.new("RGB", (3 * T, T * len(L)))
        for i, x in enumerate(L):
            for j, p in enumerate((x["path"], x["mask"], x.get("orig"))):
                if p:
                    t = Image.open(p).convert("L" if j == 1 else "RGB")
                    if j == 1: t = t.point(lambda v, h=max(t.getextrema()[1], 1) / 2: 255 * (v > h))
                    im.paste(t.convert("RGB").resize((T, T)), (j * T, i * T))
        im.save(OUT / f"sheet_{s}.jpg", quality=88)

main()
