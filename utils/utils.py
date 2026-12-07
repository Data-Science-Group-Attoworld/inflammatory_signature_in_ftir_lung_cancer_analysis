"""
Loading and saving of the preprocessed data and the pre-built cohorts, and small
helpers shared by the scripts.
"""

import contextlib
import io
import os

import numpy as np
import pandas as pd

from config import DATA_DIR, COHORT_DIR


def load_preprocessed(name):
    """Preprocessed data set, "h4h" or "l4l" (output of data_preparation/preprocess_data.py)."""
    return pd.read_parquet(os.path.join(DATA_DIR, f"{name}_preprocessed.parquet"))


def load_cohort(name):
    """
    Pre-built cohort (output of data_preparation/build_cohorts.py): "luca", "crp",
    "albumin", "surgery_acute", "surgery_resolved" or "survival".
    """
    path = os.path.join(COHORT_DIR, f"{name}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found, run data_preparation/build_cohorts.py first.")
    return pd.read_parquet(path)


def save_cohort(cohort, name):
    """Write a cohort to data_processed/cohorts/<name>.parquet."""
    os.makedirs(COHORT_DIR, exist_ok=True)
    cohort = cohort.reset_index(drop=True)
    cohort.to_parquet(os.path.join(COHORT_DIR, f"{name}.parquet"), index=False)

    counts = cohort["group"].value_counts().to_dict() if "group" in cohort else len(cohort)
    print(f"saved {name}.parquet: {counts}")


def get_group(cohort, group):
    """Rows of one group of a cohort: "case", "control", "pre" or "post"."""
    return cohort[cohort["group"] == group]


def paired_log_crp(surgery):
    """log(CRP) before ("pre") and after ("post") surgery, patients with CRP at both visits."""
    paired = (surgery[surgery["group"] != "control"]
              .pivot(index="patient_id", columns="group", values="crp"))
    return np.log(paired).dropna()


def quiet(func, *args, **kwargs):
    """Call func without its console output (e.g. match, marker_groups and pymatchit print)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def interval(values, fmt="+.2f", scale=1.0):
    """95% percentile interval of bootstrap values as text, e.g. "[+0.12, +0.34]"."""
    lo, hi = np.percentile(values, [2.5, 97.5]) * scale
    return f"[{lo:{fmt}}, {hi:{fmt}}]"


def with_ci(estimate, replicates):
    """Estimate [95% CI], marked * when the estimate lies outside its own interval."""
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return f"{estimate:+.3f} [{lo:+.2f}, {hi:+.2f}]" + ("*" if not lo <= estimate <= hi else "")
