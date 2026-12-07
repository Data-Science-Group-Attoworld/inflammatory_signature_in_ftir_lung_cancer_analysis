"""
Survival: does surgery move a frozen prognostic model?

A ridge-penalised Cox model is trained on the survival cohort (patients of the
surgical analysis excluded), then frozen and applied to the paired before/after
samples, so every surgical risk score is out of sample. Writes:
  data_processed/risk_scores.csv   risk scores of the paired patients (used by Figure 3)
  fig3c_risk_vs_crp.pdf            change in risk score vs change in log(CRP)
  fig3d_risk_windows.pdf           paired risk scores, acute and resolved window

Run: python -m analysis.survival_model
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
from scipy.stats import wilcoxon, spearmanr, rankdata, mannwhitneyu

from sksurv.util import Surv
from sksurv.linear_model import CoxPHSurvivalAnalysis

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from config import WAVENUMBERS, DATA_DIR, FIG_DIR, ACUTE_MAX, RESOLVED_MIN, ALPHA
from utils.utils import load_cohort, get_group
from utils.plotting_utils import draw_risk_vs_crp, draw_risk_windows

warnings.filterwarnings("ignore")

# figure style, as in the survival notebook
mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.5,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "axes.titlesize": 9,
    "axes.titleweight": "semibold", "axes.titlecolor": "#0b0b0b",
    "xtick.color": "#898781", "ytick.color": "#898781",
    "xtick.labelcolor": "#52514e", "ytick.labelcolor": "#52514e",
    "axes.linewidth": 0.8, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "figure.dpi": 130})


def partial_spearman(x, y, *controls):
    """Spearman of x and y after linearly removing the ranks of the controls."""
    R = np.column_stack([rankdata(v) for v in controls])
    Z = np.column_stack([np.ones(len(R)), R])
    resid = lambda v: rankdata(v) - Z @ np.linalg.lstsq(Z, rankdata(v), rcond=None)[0]
    return spearmanr(resid(x), resid(y))


def score_pairs(model, window):
    """Frozen-model risk scores before and after surgery, one row per patient."""
    surgery = load_cohort(f"surgery_{window}")
    pre = get_group(surgery, "pre").set_index("patient_id").sort_index()
    post = get_group(surgery, "post").set_index("patient_id").loc[pre.index]

    scores = pd.DataFrame(index=pre.index)
    scores["window"] = window
    scores["risk_pre"] = model.predict(pre[WAVENUMBERS].to_numpy(float))
    scores["risk_post"] = model.predict(post[WAVENUMBERS].to_numpy(float))
    scores["delta"] = scores["risk_post"] - scores["risk_pre"]
    scores["days"] = post["days_since_surgery"].astype(float)
    scores["dcrp"] = np.log(post["crp"].astype(float)) - np.log(pre["crp"].astype(float))
    return scores.replace([np.inf, -np.inf], np.nan)


if __name__ == "__main__":

    ########## train the frozen model ##########

    train = load_cohort("survival")
    X = train[WAVENUMBERS].to_numpy(float)
    y = Surv.from_arrays(event=train["Status"].astype(bool).to_numpy(),
                         time=train["Time"].astype(float).to_numpy())

    model = Pipeline([("scale", StandardScaler()),
                      ("cox", CoxPHSurvivalAnalysis(alpha=ALPHA))])
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    c_index = cross_val_score(model, X, y, cv=cv.split(X, y["event"]))
    model.fit(X, y)

    ########## score the paired patients ##########

    res = pd.concat([score_pairs(model, window) for window in ("acute", "resolved")])
    assert not set(res.index) & set(train["patient_id"]), "surgical patient in training set"
    res.to_csv(os.path.join(DATA_DIR, "risk_scores.csv"))
    acute, resolved = res[res["window"] == "acute"], res[res["window"] == "resolved"]
    r = res.dropna(subset=["dcrp"])                      # CRP at both visits

    ########## statistics ##########

    pooled = wilcoxon(res.delta)
    rho_days = spearmanr(res.delta, res.days)
    rho_crp_days = spearmanr(r.dcrp, r.days)
    rho_crp = spearmanr(r.delta, r.dcrp)
    rho_partial = partial_spearman(r.delta, r.dcrp, r.days, r.risk_pre)

    print("MODEL")
    print(f"  training set               : {len(train)} patients, "
          f"{int(train['Status'].sum())} events")
    print(f"  C-index, 5x5-fold CV       : {c_index.mean():.3f} +/- {c_index.std():.3f}")

    print("\nPAIRED PATIENTS")
    print(f"  scored                     : {len(res)} (CRP at both visits: {len(r)})")
    print(f"  pooled median delta        : {res.delta.median():+.2f} "
          f"(up in {(res.delta > 0).sum()}/{len(res)}, Wilcoxon p = {pooled.pvalue:.3f})")
    for name, g in [(f"acute (<= {ACUTE_MAX} d)", acute), (f"resolved (>= {RESOLVED_MIN} d)", resolved)]:
        p = wilcoxon(g.delta).pvalue if len(g) >= 6 else np.nan
        print(f"  {name:<27}: n = {len(g)}, median delta {g.delta.median():+.2f}, "
              f"up in {(g.delta > 0).sum()}/{len(g)}, Wilcoxon p = {p:.1e}")
    print(f"  delta_risk vs days         : rho = {rho_days[0]:+.2f}, p = {rho_days[1]:.1e}")
    print(f"  delta_logCRP vs days       : rho = {rho_crp_days[0]:+.2f}, p = {rho_crp_days[1]:.1e}")
    print(f"  delta_risk vs delta_logCRP : rho = {rho_crp[0]:+.2f}, p = {rho_crp[1]:.1e}")
    print(f"    partial (days, baseline) : rho = {rho_partial[0]:+.2f}, p = {rho_partial[1]:.1e}")

    print("\nCHECKS")
    rtm = spearmanr(r.delta, r.risk_pre)
    base = mannwhitneyu(acute.risk_pre, resolved.risk_pre)
    print(f"  delta vs baseline risk (regression to the mean): "
          f"rho = {rtm[0]:+.2f}, p = {rtm[1]:.1e}")
    print(f"  baseline risk, acute vs resolved: median {acute.risk_pre.median():+.2f} vs "
          f"{resolved.risk_pre.median():+.2f}, Mann-Whitney p = {base.pvalue:.2f}")

    ########## figures ##########

    draw_risk_vs_crp(r.dcrp, r.delta, r.days, partial_rho=rho_partial[0],
                     fig_dir=FIG_DIR, fig_name="fig3c_risk_vs_crp.pdf", show=False)

    windows = [(f"Acute ($\\leq$ {ACUTE_MAX} days)", acute),
               (f"Resolved ($\\geq$ {RESOLVED_MIN} days)", resolved)]
    draw_risk_windows(windows, show_violins=True,
                      fig_dir=FIG_DIR, fig_name="fig3d_risk_windows.pdf", show=False)

    print(f"\nFigures written to {FIG_DIR}/")