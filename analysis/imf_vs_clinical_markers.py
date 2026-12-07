"""
Does the IMF risk score add prognostic information beyond CRP, albumin and stage?
Patients of the survival training set.

The IMF score is the Cox model of analysis/survival_model.py, cross-validated: each
patient is scored by models fitted without them (REPEATS x FOLDS-fold CV), so the
comparison with the markers, which need no fitting, is fair. Prints:
  1. Spearman correlation of the IMF score with log CRP, albumin and stage
  2. C-index of each marker on its own and of the IMF score on the same patients
  3. Cox models of the markers without and with the IMF score (likelihood-ratio test,
     hazard ratio per SD, apparent C-index); stage enters as a number (1-4)

Run: python -m analysis.imf_vs_clinical_markers
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

from config import WAVENUMBERS, SEED, ALPHA
from utils.utils import load_cohort, interval

warnings.filterwarnings("ignore")

FOLDS, REPEATS = 5, 5                 # as the cross-validation of analysis/survival_model.py
N_BOOT = 1000
MARKERS = {"log CRP": +1, "albumin": -1, "stage": +1}   # +1: higher is worse
MODELS = [["log CRP"], ["log CRP", "albumin"], ["log CRP", "albumin", "stage"]]


########## IMF score ##########

def cross_validated_scores(df):
    """IMF risk score of every patient from models fitted without them, averaged over repeats."""
    X = df[WAVENUMBERS].to_numpy(float)
    event = df["Status"].astype(bool).to_numpy()
    y = Surv.from_arrays(event=event, time=df["Time"].astype(float).to_numpy())
    scores = np.zeros((REPEATS, len(df)))
    for r in range(REPEATS):
        for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=r).split(X, event):
            model = Pipeline([("scale", StandardScaler()),
                              ("cox", CoxPHSurvivalAnalysis(alpha=ALPHA))]).fit(X[train], y[train])
            scores[r, test] = model.predict(X[test])
    return scores.mean(axis=0)


########## Cox model with few covariates ##########

def cox_fit(X, time, event, iterations=50):
    """
    Unpenalized Cox model, Breslow ties, Newton-Raphson. Returns the coefficients,
    their standard errors and the log partial likelihood (and that of beta = 0).
    """
    order = np.argsort(-time, kind="stable")
    X, time, event = X[order], time[order], event[order].astype(bool)
    # risk set of every patient: all with time >= own time, i.e. the first n_at_risk rows
    n_at_risk = np.searchsorted(-time, -time, side="right")

    def loglik_grad_hess(beta):
        eta = X @ beta
        w = np.exp(eta - eta.max())
        s0 = np.cumsum(w)[n_at_risk - 1]
        s1 = np.cumsum(w[:, None] * X, axis=0)[n_at_risk - 1]
        s2 = np.cumsum(w[:, None, None] * X[:, :, None] * X[:, None, :], axis=0)[n_at_risk - 1]
        e = event
        ll = np.sum(eta[e] - eta.max() - np.log(s0[e]))
        mean = s1[e] / s0[e, None]
        grad = (X[e] - mean).sum(axis=0)
        hess = -(s2[e] / s0[e, None, None] - mean[:, :, None] * mean[:, None, :]).sum(axis=0)
        return ll, grad, hess

    beta = np.zeros(X.shape[1])
    ll0 = loglik_grad_hess(beta)[0]
    for _ in range(iterations):
        ll, grad, hess = loglik_grad_hess(beta)
        step = np.linalg.solve(hess, grad)
        beta = beta - step
        if np.abs(step).max() < 1e-9:
            break
    ll, _, hess = loglik_grad_hess(beta)
    return beta, np.sqrt(np.diag(np.linalg.inv(-hess))), ll, ll0


########## C-index ##########

def c_index(time, event, estimate):
    return concordance_index_censored(event.astype(bool), time, estimate)[0]


def bootstrap_c(time, event, estimates, rng):
    """C-index of every estimate (rows) in each bootstrap replicate of the patients."""
    n = len(time)
    out = []
    for _ in range(N_BOOT):
        idx = rng.choice(n, n)
        out.append([c_index(time[idx], event[idx], e[idx]) for e in estimates])
    return np.array(out)


if __name__ == "__main__":

    pd.set_option("display.width", 250, "display.max_columns", 30)
    rng = np.random.default_rng(SEED)

    df = load_cohort("survival").reset_index(drop=True)
    df["log CRP"] = np.log(pd.to_numeric(df["crp"], errors="coerce").clip(lower=0.1))
    df["albumin"] = pd.to_numeric(df["albumin"], errors="coerce")
    df["stage"] = pd.to_numeric(df["stage"], errors="coerce")
    df["IMF score"] = cross_validated_scores(df)
    df["IMF score"] = (df["IMF score"] - df["IMF score"].mean()) / df["IMF score"].std()
    time, event = df["Time"].astype(float).to_numpy(), df["Status"].astype(int).to_numpy()

    print(f"survival training set: {len(df)} patients, {event.sum()} deaths | available: "
          + ", ".join(f"{m} {df[m].notna().sum()}" for m in MARKERS))
    print(f"IMF score: cross-validated ({REPEATS} x {FOLDS}-fold), C-index "
          f"{c_index(time, event, df['IMF score'].to_numpy()):.3f} on all {len(df)} patients")

    ########## 1. correlations ##########
    print("\n## 1. IMF score vs the markers (Spearman)\n")
    for m in MARKERS:
        sub = df.dropna(subset=[m])
        rho, p = spearmanr(sub["IMF score"], sub[m])
        print(f"  {m:<8} n = {len(sub):>3}   rho = {rho:+.2f}   p = {p:.1e}")

    ########## 2. C-index on its own ##########
    rows = []
    for m, direction in MARKERS.items():
        sub = df.dropna(subset=[m])
        t, e = sub["Time"].astype(float).to_numpy(), sub["Status"].astype(int).to_numpy()
        marker, imf = direction * sub[m].to_numpy(float), sub["IMF score"].to_numpy()
        boot = bootstrap_c(t, e, [marker, imf], rng)
        c_m, c_imf = c_index(t, e, marker), c_index(t, e, imf)
        rows.append({"marker": m, "patients": len(sub), "deaths": int(e.sum()),
                     "C marker [95% CI]": f"{c_m:.3f} {interval(boot[:, 0], '.3f')}",
                     "C IMF same patients": f"{c_imf:.3f} {interval(boot[:, 1], '.3f')}",
                     "IMF - marker": f"{c_imf - c_m:+.3f} "
                                     f"{interval(boot[:, 1] - boot[:, 0], '+.3f')}"})
    print("\n## 2. C-index of each predictor on its own, and of the IMF score on the same patients\n")
    print(pd.DataFrame(rows).to_string(index=False))

    ########## 3. added value of the IMF score ##########
    rows = []
    for markers in MODELS:
        sub = df.dropna(subset=markers)
        t, e = sub["Time"].astype(float).to_numpy(), sub["Status"].astype(int).to_numpy()
        X0 = sub[markers].to_numpy(float)
        X1 = sub[markers + ["IMF score"]].to_numpy(float)
        b0, _, ll0, _ = cox_fit(X0, t, e)
        b1, se1, ll1, _ = cox_fit(X1, t, e)
        lr = 2 * (ll1 - ll0)
        hr, lo, hi = np.exp(b1[-1]), np.exp(b1[-1] - 1.96 * se1[-1]), np.exp(b1[-1] + 1.96 * se1[-1])
        rows.append({"markers": " + ".join(markers), "patients": len(sub), "deaths": int(e.sum()),
                     "LR chi2 (1 df)": f"{lr:.2f}", "p": f"{chi2.sf(lr, 1):.1e}",
                     "HR IMF per SD [95% CI]": f"{hr:.2f} [{lo:.2f}, {hi:.2f}]",
                     "C markers": f"{c_index(t, e, X0 @ b0):.3f}",
                     "C markers + IMF": f"{c_index(t, e, X1 @ b1):.3f}"})
    print("\n## 3. Does the IMF score add to the markers? Cox models without and with it\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nLR: likelihood-ratio test of adding the IMF score. HR: hazard ratio per SD of the "
          "IMF score, adjusted for the markers. C: apparent C-index of the fitted models "
          "(few coefficients, so little optimism).")