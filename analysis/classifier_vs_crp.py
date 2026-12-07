"""
Does the IMF separate low-CRP lung cancer patients from controls as well as high-CRP
patients? Same CRP groups and matching as analysis/fingerprints_vs_crp.py.

Per group, an L2 logistic regression on the standardized spectra separates patients
from their matched controls; its strength is chosen by an inner CV in every training
fold. AUC from the out-of-fold predictions of a repeated, stratified CV, with folds and
participant order drawn at random in every repeat. Smaller groups give lower AUCs on
their own, so the groups are compared at equal size: subsamples of as many pairs as the
smallest CRP group. AUC: mean over the repeats [2.5th, 97.5th percentile].

Prints the results and writes classifier_vs_crp.pdf (bar plot of the equal-size AUC).

Run: python -m analysis.classifier_vs_crp
"""

import os
import time
import warnings

# scikit-learn announces changes to LogisticRegressionCV; silence them here and in the
# worker processes of the parallel cross-validation
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import WAVENUMBERS, FIG_DIR, SEED, L4L_COVARIATES
from utils.utils import load_preprocessed, get_group, quiet
from utils.cohort_utils import case_control_frame, match
from utils.plotting_utils import FS_LABEL, FS_STATS, FS_TITLE
from analysis.fingerprints_vs_crp import STRATA

OUTER_FOLDS = 5                       # cross-validation for the AUC
INNER_FOLDS = 3                       # cross-validation for the regularization strength
C_GRID = np.logspace(-4, 0, 5)        # inverse regularization strengths tried
REPEATS = 10                          # repeats with new splits (and new subsamples)

# bar colours as in Figure 2: all patients grey, CRP groups light to dark red
COLORS = ["grey"] + [plt.cm.Reds(v) for v in np.linspace(0.4, 0.95, len(STRATA))]


def classifier(seed):
    """Standardization and L2 logistic regression, its strength chosen by shuffled inner CV."""
    inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=C_GRID, cv=inner, scoring="roc_auc",
                                              max_iter=5000))


def cv_auc(cohort, rng, n_pairs=None):
    """
    AUC of the out-of-fold predictions, one per repeat. Every repeat draws n_pairs
    patients and n_pairs controls without replacement (all of them if n_pairs is None),
    in random order, and uses new random folds.
    """
    cases = get_group(cohort, "case")[WAVENUMBERS].to_numpy(float)
    controls = get_group(cohort, "control")[WAVENUMBERS].to_numpy(float)
    aucs = []
    for _ in range(REPEATS):
        X = np.vstack([group[rng.choice(len(group), n_pairs or len(group), replace=False)]
                       for group in (cases, controls)])
        y = np.r_[np.ones(n_pairs or len(cases)), np.zeros(n_pairs or len(controls))]
        order = rng.permutation(len(y))
        X, y = X[order], y[order]
        seed = int(rng.integers(2**31))
        cv = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=seed)
        p = cross_val_predict(classifier(seed), X, y, cv=cv, method="predict_proba",
                              n_jobs=-1)[:, 1]
        aucs.append(roc_auc_score(y, p))
    return np.array(aucs)


def summary(aucs):
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return f"{aucs.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def draw_auc_bars(results, n_equal, fig_name):
    """Equal-size AUC of every group: mean over the repeats, spread of the repeats as error bar."""
    fig, ax = plt.subplots(figsize=(7, 4.8))
    x = np.arange(len(results))
    means = [aucs.mean() for _, _, _, aucs in results]
    lo, hi = zip(*(np.percentile(aucs, [2.5, 97.5]) for _, _, _, aucs in results))
    ax.bar(x, means, color=COLORS, width=0.65, zorder=2,
           yerr=[np.subtract(means, lo), np.subtract(hi, means)], capsize=5,
           error_kw=dict(lw=1.5, zorder=3))
    for xi, m, h in zip(x, means, hi):
        ax.text(xi, h + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=FS_STATS,
                fontweight="bold")
    ax.axhline(0.5, color="black", ls="--", lw=1, zorder=3, label="chance (AUC = 0.5)")
    ax.set_xticks(x, [f"{name}\nmedian {crp:.1f} mg/L\ngroup: {pairs} pairs"
                      for name, pairs, crp, _ in results])
    ax.set_xlabel("patient CRP", fontsize=FS_LABEL)
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper left", fontsize=FS_STATS)
    ax.set_ylabel(f"AUC (subsamples of {n_equal} pairs)", fontsize=FS_LABEL)
    ax.set_title("Lung cancer vs. matched controls, by patient CRP", fontsize=FS_TITLE)
    ax.grid(True, axis="y", alpha=0.3, zorder=1)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, fig_name), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":

    pd.set_option("display.width", 250, "display.max_columns", 30)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    l4l = load_preprocessed("l4l")
    patients = l4l[l4l["naive_baseline"]].assign(
        crp=lambda d: pd.to_numeric(d["crp"], errors="coerce"))
    patients = patients[patients["crp"].notna()]
    pool = l4l[l4l["patient_category"] == "Healthy"]
    print(f"L4L: {l4l['naive_baseline'].sum()} therapy-naive patients, {len(patients)} with "
          f"CRP; control pool {len(pool)} healthy participants")

    groups = [("all with CRP", patients)] + [
        (name, patients[(patients["crp"] >= lo) & (patients["crp"] < hi)]) for name, lo, hi in STRATA]
    cohorts = {name: quiet(match, case_control_frame(group, pool), L4L_COVARIATES, label=name)
               for name, group in groups}
    n_equal = min(int((cohorts[name][0]["group"] == "case").sum()) for name, _, _ in STRATA)
    print(f"logistic regression, {OUTER_FOLDS}-fold CV x {REPEATS} repeats, regularization by "
          f"{INNER_FOLDS}-fold inner CV; equal size: {n_equal} pairs per group\n")

    rows, results = [], []
    for name, _ in groups:
        cohort, balance = cohorts[name]
        cases = get_group(cohort, "case")
        auc_equal = cv_auc(cohort, rng, n_equal)
        rows.append({"group": name, "pairs": len(cases),
                     "CRP patients": f"{cases['crp'].median():.1f}",
                     "max |SMD|": f"{balance['smd_after'].abs().max():.2f}",
                     "AUC, all pairs": summary(cv_auc(cohort, rng)),
                     f"AUC, {n_equal} pairs": summary(auc_equal)})
        results.append((name, len(cases), cases["crp"].median(), auc_equal))
        print(f"  {name} done ({time.time() - t0:.0f}s)", flush=True)

    print("\n## Classification of each CRP group vs its matched L4L controls\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nCRP: median of the patients in mg/L. AUC: mean over {REPEATS} repeats [2.5th, "
          f"97.5th percentile of the repeats]; the spread reflects splits and subsamples, not "
          f"a confidence interval. Compare the groups on the equal-size column only;\na group whose size equals the "
          f"equal size runs on the same data in both columns, so its two AUCs must agree.")

    draw_auc_bars(results, n_equal, "classifier_vs_crp.pdf")
    print(f"\nFigure written to {FIG_DIR}/classifier_vs_crp.pdf")