# TruFor (official weights) on the authentic and locally edited images of the v3 splits in V3_SPLITS (default: validation).
#
# Two input settings per image:
#   native : the file as distributed (how TruFor is meant to be used; sides above 2048 px are scaled down)
#   s384   : resized to 384 x 384 and re-encoded as JPEG 95 (exactly the input our models receive)
# For both, the map is resized to 384 px and scored at threshold 0.5 against the same 384 px mask as our models.
import csv, glob, hashlib, io, json, re, subprocess, time
from PIL import Image

OUT = "/kaggle/working"; S = 384; T0 = time.time()
SPLITS = os.environ.get("V3_SPLITS", "val").split(",")   # "test,extra" for the final comparison
LIMIT = int(os.environ.get("V3_LIMIT", "0"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MANIFEST_URL = "https://huggingface.co/MohsinElis/patch-mfft-trialoc/resolve/main/data_v3/manifest_v3.csv"
WEIGHTS_MD5 = "7bee48f3476c75616c3c5721ab256ff8"           # published in the authors' README
COMMIT = "ae54475df6f41a491d7615100feb19263dec13f7"


def say(*a): print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
def sh(c): subprocess.run(c, shell=True, check=True)


def load_rgb(path): return Image.open(path).convert("RGB")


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


def main():
    sh("pip install -q yacs timm")
    os.chdir("/tmp"); sh("git clone -q https://github.com/grip-unina/TruFor.git repo && git -C repo checkout -q " + COMMIT)
    sh("curl -sL -o w.zip https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip")
    assert hashlib.md5(open("w.zip", "rb").read()).hexdigest() == WEIGHTS_MD5, "weight file differs from the published checksum"
    sh("unzip -qo w.zip")
    model = TruFor("/tmp/repo", "/tmp/weights/trufor.pth.tar", DEV); say("model loaded on", DEV)

    # images that TruFor was trained on (the authors' own lists)
    D = "/tmp/repo/TruFor_train_test/dataset/data/"
    casia = {re.split(r"[/,]", l)[1].rsplit(".", 1)[0] for f in glob.glob(D + "CASIA_v2*") for l in open(f) if "/" in l}
    coco = {i for f in glob.glob(D + "*_COCO_*") for l in open(f) for i in re.findall(r"\d{12}", l)}
    man = glob.glob("/kaggle/input/**/manifest_v3.csv", recursive=True)
    if not man: sh("curl -sfL -o /tmp/manifest_v3.csv " + MANIFEST_URL); man = ["/tmp/manifest_v3.csv"]
    assert len(man) == 1, man
    items = [r for r in csv.DictReader(open(man[0], encoding="utf-8")) if r["split"] in SPLITS and r["label"] in "02"]
    if LIMIT:
        by = {}
        for r in items: by.setdefault(r["source"], []).append(r)
        items = [r for v in by.values() for r in v[: max(2, LIMIT // 10)]]
    say("images of", SPLITS, len(items), "| TruFor training lists: CASIA files", len(casia), "COCO ids", len(coco))

    cols = ["id", "source", "tool", "label", "seen_in_training", "setting", "h", "w", "score", "inter", "union", "gt_px", "pred_px", "f1_best", "f1_fixed"]
    f = open(OUT + "/trufor_" + "_".join(SPLITS) + ".csv", "w", newline=""); w = csv.DictWriter(f, cols); w.writeheader(); bad = []
    dl = torch.utils.data.DataLoader(Items(items), batch_size=None, num_workers=4, prefetch_factor=4)
    for n, (i, xs, g) in enumerate(dl):
        it = items[int(i)]; g = np.asarray(g)
        stem = os.path.basename(it["path"]).rsplit(".", 1)[0]
        seen = ("exact" if stem in casia else "") if it["source"].startswith("casia") else ("host" if it["group"].split(":")[-1] in coco else "")
        for k, x in xs.items():
            try:
                p, score = model(np.asarray(x))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); bad.append([it["id"], k, "out of memory"]); continue
            ps = np.asarray(Image.fromarray(p.astype(np.float32), mode="F").resize((S, S), Image.Resampling.BILINEAR)) if p.shape != (S, S) else p
            h = ps > 0.5
            fb, ff = trufor_f1(ps, g) if it["label"] == "2" else (float("nan"),) * 2
            w.writerow(dict(id=it["id"], source=it["source"], tool=it["tool"], label=it["label"], seen_in_training=seen, setting=k, h=p.shape[0], w=p.shape[1],
                            score=score, inter=int((h & g).sum()), union=int((h | g).sum()), gt_px=int(g.sum()), pred_px=int(h.sum()), f1_best=fb, f1_fixed=ff))
        if n % 500 == 0: f.flush(); say(n, "of", len(items))
    f.close(); json.dump({"n_items": len(items), "failed": bad, "commit": COMMIT, "weights_md5": WEIGHTS_MD5}, open(OUT + "/trufor_meta.json", "w"))
    say("finished; failed inputs:", len(bad))


if __name__ == "__main__":
    main()
