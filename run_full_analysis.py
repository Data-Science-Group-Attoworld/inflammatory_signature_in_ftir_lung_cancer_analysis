"""
Runs the whole analysis in order. Every script can also be run on its own, from the
repository root, e.g.  python -m analysis.survival_model

  data_preparation/   raw data -> preprocessed data -> matched cohorts (data_processed/)
  analysis/           numbers for the text, printed to the console (some also save a figure)
  table_generation/   tables, in output/tables/
  data_plotting/      figures, in output/manuscript_figures/ and output/individual_figures/
  utils/              functions shared by the scripts

    python run_full_analysis.py                          all steps
    python run_full_analysis.py analysis.survival_model  from that step on
"""

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    "data_preparation.preprocess_data",
    "data_preparation.build_cohorts",

    "analysis.cohort_numbers",
    "analysis.survival_model",              # writes risk_scores.csv, needed below
    "analysis.risk_vs_crp_by_window",
    "analysis.imf_vs_clinical_markers",
    "analysis.fingerprints_vs_crp",
    "analysis.classifier_vs_crp",
    "analysis.crp_albumin_cross_matching",
    "analysis.surgery_vs_inflammation",
    "analysis.smoking_fingerprint",

    "table_generation.cohort_tables",
    "table_generation.fingerprint_similarity",
    "table_generation.h4h_marker_table",

    "data_plotting.manuscript_figures",
    "data_plotting.individual_figures",
]

if __name__ == "__main__":
    steps = STEPS[STEPS.index(sys.argv[1]):] if len(sys.argv) > 1 else STEPS

    for step in steps:
        print(f"\n{'=' * 70}\n{step}\n{'=' * 70}", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "-m", step], check=True, cwd=ROOT)
        print(f"  {step} finished in {time.time() - t0:.0f}s", flush=True)

    print(f"\n{'=' * 70}\nAll steps completed")
