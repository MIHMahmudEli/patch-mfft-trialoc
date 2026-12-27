"""Build the pilot notebook source: model.py + pipeline_v2.py with `_run_job` and the job list replaced by pilot_jobs.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "first_study"))
from build_notebook_v2 import build_source  # noqa: E402

NAMESPACE = "runs_pilot"


def build_pilot_source(**kw):
    src = build_source(**kw)
    for marker in ('RUN_NS = "runs_v2"', "\ndef _run_job(job):\n", "\ndef main():\n"):
        assert src.count(marker) == 1, f"marker not unique in pipeline_v2.py: {marker!r}"
    src = src.replace('RUN_NS = "runs_v2"', f'RUN_NS = "{NAMESPACE}"')
    head, rest = src.split("\ndef _run_job(job):\n")
    tail = rest.split("\ndef main():\n")[1]
    return head + "\n" + (HERE / "pilot_jobs.py").read_text(encoding="utf-8") + "\ndef main():\n" + tail


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(build_pilot_source(), encoding="utf-8")
