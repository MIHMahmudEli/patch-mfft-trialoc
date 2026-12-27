"""Copies all results except checkpoints and crash logs from the Hugging Face repository and verifies every file by hash.

  python pull_results.py       # existing identical files are kept; a differing local file is reported, never overwritten
"""
import hashlib, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from huggingface_hub import HfApi
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "first_study"))
import settings as L
tok, repo = L.hf_settings(L.load_env()[0]); R = HERE.parent
DEST = {"runs_v2/": R / "results_v2", "runs_v3/": R / "results_v3" / "runs", "runs_pilot/": R / "results_v3" / "pilot", "data_v3/": R / "results_v3" / "data_v3"}

def same(b, f):
    if f.lfs: return hashlib.sha256(b).hexdigest() == f.lfs.sha256
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == f.blob_id

def one(f):
    d = next(k for k in DEST if f.path.startswith(k)); p = DEST[d] / f.path[len(d):]
    if p.is_file(): return ("identical" if same(p.read_bytes(), f) or same(p.read_bytes().replace(b"\r\n", b"\n"), f) else "DIFFERS"), f.path
    for k in range(4):
        try:
            r = requests.get(f"https://huggingface.co/{repo}/resolve/main/{f.path}", headers={"Authorization": "Bearer " + tok} if tok else {}, timeout=60); r.raise_for_status()
            if not same(r.content, f): raise IOError("hash")
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(r.content); return "pulled", f.path
        except Exception as e:
            err = type(e).__name__; time.sleep(2 * (k + 1))
    return "FAILED " + err, f.path

F = [f for f in HfApi(token=tok).list_repo_tree(repo, recursive=True) if getattr(f, "size", None) is not None and f.path.startswith(tuple(DEST))
     and not f.path.endswith(".pt") and "crash_" not in f.path and "/_coordinator/" not in f.path]
res = {}
with ThreadPoolExecutor(6) as ex:
    for s, p in ex.map(one, F): res.setdefault((s, p.split("/")[0]), []).append(p)
for (s, d), v in sorted(res.items()): print(s, d, len(v), v[:8] if s[0] in "DF" else "")
print("files", len(F))

# The analysis of the first study reads results_v2/<job>/metrics.csv and the job list results_v2/index.json.
V2 = R / "results_v2"; jobs = sorted(p.name for p in V2.iterdir() if (p / "results.json").is_file())
for j in jobs:
    if (V2 / j / "metrics" / "metrics.csv").is_file(): (V2 / j / "metrics.csv").write_bytes((V2 / j / "metrics" / "metrics.csv").read_bytes())
import json
(V2 / "index.json").write_text(json.dumps({"hf_repo": repo, "namespace": "runs_v2", "jobs": {j: {} for j in jobs}}, indent=1))
print("first-study jobs", len(jobs))
