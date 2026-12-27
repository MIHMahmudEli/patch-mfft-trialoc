"""Recompute every result of the paper from the public Hugging Face repository.

  python analysis/reproduce.py          # from the repository root; needs no token

1. pull_results.py downloads all result files except checkpoints and checks each against its hash.
2. analyze_v2.py recomputes the stored metrics of the first study from the per-image predictions (stops on any
   mismatch) and adds intervals and paired tests.
3. The second_study scripts recompute the comparisons of the second study from the per-image predictions.
4. compute.py, auc_ci.py and area_ci.py derive the plotted quantities; make_tables.py and make_figures.py write the
   LaTeX tables (tables/results) and figures (figures/results).
5. corpus_table.py, corpus_b_splits.py and training_table.py write the tables of corpus characteristics, of the splits of
   Corpus B and of the training settings (tables/results/) from the image manifest and the stored run files.
6. The verify_*.py scripts recompute every value of the result tables and figures independently from the per-image predictions
   and run files and stop at the first mismatch (each writes its recomputed values to analysis/*_verified.json).
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = "results_v3/data_v3/"
MAN, TRU = D + "manifest_v3.csv", D + "trufor/trufor_test_extra.csv"
STEPS = [
    ["analysis/pull_results.py"],
    ["analysis/analyze_v2.py"],
    ["second_study/compare_v3.py", MAN, TRU, "results_v3/comparison.json"],
    ["second_study/compare_640_pscc.py", MAN, D + "pscc/pscc_test.csv", D + "pscc/pscc_extra.csv", "results_v3/comparison_640_pscc.json"],
    ["second_study/tables_v3.py", MAN, TRU, "results_v3/comparison.json", "tables/second_study"],
    ["second_study/tables_640_pscc.py", MAN, TRU, "results_v3/comparison.json", "results_v3/comparison_640_pscc.json", "tables/second_study"],
    ["analysis/compute.py"], ["analysis/auc_ci.py"], ["analysis/area_ci.py"],
    ["analysis/make_tables.py"], ["analysis/make_figures.py"], ["analysis/corpus_table.py"],
    ["analysis/corpus_b_splits.py"], ["analysis/training_table.py"],
] + [["analysis/" + p.name] for p in sorted((ROOT / "analysis").glob("verify_*.py"))]
for s in STEPS:
    print("\n>>", " ".join(s), flush=True)
    subprocess.run([sys.executable, *s], cwd=ROOT, check=True)
print("\nAll results recomputed.")
