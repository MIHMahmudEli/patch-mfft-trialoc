"""Independent rerun of the shortcut probe (Fig. probe, supplementary Table S2). Copies the published image manifest and spectra
(data_v3/manifest_v3.csv and spectra_v3.npz of the Hub repository MohsinElis/patch-mfft-tampering-checkpoints; local copies in
results_v3/data_v3/ are byte-identical) to a temporary folder, runs audit_v3.py (second_study/ in the public repository) there (so the stored audit_v3.json is not
touched) and compares all 18 balanced accuracies with the stored audit_v3.json and with tables/results/probe.tex.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

H = Path(__file__).resolve().parent; P = H.parent; D = P / "results_v3" / "data_v3"
stored = json.loads((D / "audit_v3.json").read_text())["shortcut_probe_balanced_accuracy"]
with tempfile.TemporaryDirectory() as t:
    for f in ("manifest_v3.csv", "spectra_v3.npz"): shutil.copy(D / f, t)
    AUDIT = next(q for q in (P / "second_study" / "audit_v3.py", P.parent / "kaggle_v3" / "audit_v3.py") if q.is_file())  # public repository / project layout
    subprocess.run([sys.executable, "-E", str(AUDIT), t], check=True, stdout=subprocess.DEVNULL)
    rerun = json.loads((Path(t) / "audit_v3.json").read_text())["shortcut_probe_balanced_accuracy"]
tab = (P / "tables/results/probe.tex").read_text(encoding="utf-8")
diff = [k for k in stored if stored[k] != rerun[k]]
miss = [f"{v:.1f}" for k in stored for v in stored[k].values() if f"{v:.1f}" not in tab]
print(f"{2 * (len(stored) - len(diff))} of {2 * len(stored)} probe values reproduced by the rerun; all in probe.tex: {not miss}")
if diff or miss: print(diff, miss); sys.exit(1)
