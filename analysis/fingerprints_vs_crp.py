"""
Does the lung cancer fingerprint need elevated CRP? The therapy-naive L4L patients are
split by CRP (STRATA); every group is matched 1:1 to L4L healthy controls as in the
main analysis, and all patients with CRP are the reference.

Fingerprint size: area under |fingerprint| in cm-1. Noise alone gives a positive area,
so every size is compared with its noise level, the area after permuting the patient
and control labels (permutation p-value). Prints the table; Figure 2 is drawn by
data_plotting/manuscript_figures.py with crp_groups().

Run: python -m analysis.fingerprints_vs_crp
"""

import numpy as np
import pandas as pd

from config import SEED, L4L_COVARIATES
from utils.utils import load_preprocessed, get_group, quiet, interval
from utils.cohort_utils import case_control_frame, match
from utils.fingerprint_utils import WN, N_BOOT, spectra, bootstrap_fingerprint

# patient groups by CRP in mg/L: (name, lower bound included, upper bound excluded)
STRATA = [("< 3 mg/L", 0, 3), ("3-10 mg/L", 3, 10), (">= 10 mg/L", 10, np.inf)]
N_PERM = N_BOOT                       # label permutations for the noise level


def se_interval(estimate, replicates):
    """
    Estimate +- 1.96 bootstrap standard errors. A percentile interval is not used: the
    absolute value turns resampling noise into extra area, so replicates lie above the estimate.
    """
    half = 1.96 * np.std(replicates, ddof=1)
    return estimate - half, estimate + half


def area_abs(fp, x=WN):
    """
    Area under |fp| in cm-1 (trapezoidal rule), for one fingerprint or row by row for a
    stack of replicates. Steps across the cut silent region are left out.
    """
    a, dx = np.abs(fp), np.abs(np.diff(x))
    within = dx < 1.5 * np.median(dx)
    return ((a[..., 1:] + a[..., :-1]) / 2 * np.where(within, dx, 0)).sum(axis=-1)


def null_areas(cohort, rng, n_perm=N_PERM):
    """Area under |fingerprint| after randomly permuting the patient and control labels."""
    case = spectra(cohort, "case").to_numpy(float)
    control = spectra(cohort, "control").to_numpy(float)
    X = np.vstack([case, control])
    n_case, total = len(case), X.sum(axis=0)
    # every row draws n_case of all participants as "patients"
    drawn = rng.random((n_perm, len(X))).argsort(axis=1)[:, :n_case]
    indicator = np.zeros((n_perm, len(X)))
    np.put_along_axis(indicator, drawn, 1, axis=1)
    s_case = indicator @ X
    fp_null = s_case / n_case - (total - s_case) / len(control)
    return area_abs(fp_null)


def matched_group(name, patients, pool, rng):
    """Match a patient group to the control pool; fingerprint, size and noise level."""
    cohort, balance = quiet(match, case_control_frame(patients, pool), L4L_COVARIATES, label=name)
    fp, boot = bootstrap_fingerprint(cohort, rng)
    cases = get_group(cohort, "case")
    return {"name": name, "pairs": len(cases), "fp": fp, "cohort": cohort,
            "area": area_abs(fp), "area_boot": area_abs(boot),
            "area_null": null_areas(cohort, rng),
            "crp_patients": cases["crp"].median(),
            "smd": float(balance["smd_after"].abs().max())}


def crp_groups(rng):
    """All patients with CRP (reference) and every CRP group, each matched to controls."""
    l4l = load_preprocessed("l4l")
    patients = l4l[l4l["naive_baseline"]].assign(
        crp=lambda d: pd.to_numeric(d["crp"], errors="coerce"))
    patients = patients[patients["crp"].notna()]
    pool = l4l[l4l["patient_category"] == "Healthy"]
    print(f"L4L: {l4l['naive_baseline'].sum()} therapy-naive patients, {len(patients)} with "
          f"CRP; control pool {len(pool)} healthy participants")

    ref = matched_group("all with CRP", patients, pool, rng)
    groups = [matched_group(name, patients[(patients["crp"] >= lo) & (patients["crp"] < hi)],
                            pool, rng)
              for name, lo, hi in STRATA]
    return ref, groups


if __name__ == "__main__":

    pd.set_option("display.width", 250, "display.max_columns", 30)
    ref, groups = crp_groups(np.random.default_rng(SEED))

    corrected = lambda g: g["area"] - np.median(g["area_null"])
    rows = []
    for g in [ref] + groups:
        lo, hi = se_interval(g["area"], g["area_boot"])
        p_perm = (1 + np.sum(g["area_null"] >= g["area"])) / (1 + len(g["area_null"]))
        rows.append({
            "group": g["name"], "pairs": g["pairs"], "CRP patients": f"{g['crp_patients']:.1f}",
            "max |SMD|": f"{g['smd']:.2f}",
            "area [cm-1, 95% CI]": f"{g['area']:.2f} [{lo:.2f}, {hi:.2f}]",
            "noise level [median, 95% range]": f"{np.median(g['area_null']):.2f} "
                                               f"{interval(g['area_null'], '.2f')}",
            "p vs noise": f"{p_perm:.3f}",
            "noise-corrected area": f"{corrected(g):+.2f}",
            "% of all (noise-corr.)": f"{corrected(g) / corrected(ref):.0%}",
        })
    print(f"\n## Fingerprint size of each CRP group vs its matched L4L controls "
          f"({N_BOOT} bootstrap replicates, {N_PERM} label permutations)\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nCRP: median of the patients in mg/L. area: under |dA| over 1000-1800 and "
          "2800-3000 cm-1, +- 1.96 bootstrap SE. noise level: area after permuting the "
          "patient and control labels within the group. p vs noise: share of permuted areas "
          "at least as large (permutation test). noise-corrected area: area minus the median "
          "noise level; % of all: noise-corrected, relative to all patients with CRP "
          "(approximate: the correction is slightly too large where the fingerprint is "
          "strong).")
