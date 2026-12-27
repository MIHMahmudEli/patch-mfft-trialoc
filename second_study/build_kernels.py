"""Source code of the second-study notebooks (functions as used for the experiments).

  python build_kernels.py study OUT.py     # training and evaluation of TriaLoc (jobs in study_jobs.py)
  python build_kernels.py data  OUT.py     # Corpus B: index, per-image checks and shortcut audit
  python build_kernels.py trufor OUT.py    # TruFor on the validation/test images
  python build_kernels.py pscc  OUT.py     # PSCC-Net on CocoGlide and the test images
"""
import ast, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot")); sys.path.insert(0, str(HERE.parent / "first_study"))
import build_pilot as B  # noqa: E402

SEEDS = (42, 123, 456)
JOBS = [f"s3_{a}_s{s}" for s in SEEDS for a in ("bands", "encoder")] + [f"s3_encoder640_s{s}" for s in SEEDS]


def build_study(**kw):
    src = B.build_pilot_source(**kw)
    def rep(a, b):
        nonlocal src
        assert src.count(a) == 1, f"marker found {src.count(a)} times: {a!r}"; src = src.replace(a, b)
    rep('RUN_NS = "runs_pilot"', 'RUN_NS = "runs_v3"')
    rep('full_validation(model, val, donors["val"], size, bs * 2, nw, device, True, run_dir)', "study_evaluation(model, items, size, bs * 2, nw, device, run_dir)")
    rep('"env": env, "evaluated_on": "val", "best_epoch"', '"env": env, "selected_on": "val", "best_epoch"')
    rep('"val": val_res, "finished_at"', '"val": val_res["clean"], "test": val_res["test"], "extra": val_res["extra"], "finished_at"')
    rep('glob("val_predictions*.npz")', 'glob("predictions_*.npz")')
    rep("\ndef main():\n", "\n" + (HERE / "study_jobs.py").read_text(encoding="utf-8") + "\ndef main():\n")
    ast.parse(src); return src


def data_source():
    pipe = (HERE.parent / "first_study" / "pipeline_v2.py").read_text(encoding="utf-8")
    helpers = pipe[pipe.index("IMG_EXT = {"):pipe.index("def build_index():")]
    head = ("import os, io, re, json, time, math, random, hashlib\nfrom pathlib import Path\nimport numpy as np\n"
            "from PIL import Image, ImageFilter\nINPUT_ROOT = Path('/kaggle/input')\n\n")
    return head + helpers + "\n" + (HERE / "data_v3_body.py").read_text(encoding="utf-8")


def trufor_source():
    return (HERE / "trufor_wrap.py").read_text(encoding="utf-8") + "\n\n" + (HERE / "trufor_v3_body.py").read_text(encoding="utf-8")


def pscc_source():
    """The scorer plus fetch_coco of the training study (one definition, inserted before main)."""
    st = (HERE / "study_jobs.py").read_text(encoding="utf-8"); fc = st[st.index("def fetch_coco("):st.index("def build_index():")]
    src = (HERE / "pscc_v3_body.py").read_text(encoding="utf-8"); assert src.count("\ndef corpus(model):") == 1
    return src.replace("\ndef corpus(model):", "\n" + fc + "\n\ndef corpus(model):")


if __name__ == "__main__":
    what, out = sys.argv[1], sys.argv[2]
    Path(out).write_text({"study": build_study, "data": data_source, "trufor": trufor_source, "pscc": pscc_source}[what](), encoding="utf-8")
