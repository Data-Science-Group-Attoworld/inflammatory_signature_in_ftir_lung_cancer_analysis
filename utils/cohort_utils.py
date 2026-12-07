"""
Matching helpers for data_preparation/build_cohorts.py and for the analyses that
match their own groups.
"""

import numpy as np
import pandas as pd
from pymatchit import MatchIt

from config import LOW_Q, HIGH_Q, SEED


def case_control_frame(cases, controls):
    """Stack cases and candidate controls with the 0/1 column "case" used for matching."""
    return pd.concat([cases.assign(case=1), controls.assign(case=0)], ignore_index=True)


def match(data, covariates, label, caliper=None):
    """
    1:1 matching without replacement with pymatchit; data needs the 0/1 column "case".

    caliper=None  optimal matching on the Mahalanobis distance of the covariates,
                  every case is kept (lung cancer, surgery windows)
    caliper=c     nearest-neighbour matching on a logistic-regression propensity
                  score; cases without a control within c SD of the score are
                  dropped (H4H deciles)

    Returns the matched rows with a "group" column ("case" / "control") and a
    covariate balance table.
    """
    data = data.dropna(subset=covariates + ["case"]).reset_index(drop=True)
    if caliper is None:
        m = MatchIt(data, method="optimal", distance="mahalanobis",
                    ratio=1, random_state=SEED)
    else:
        m = MatchIt(data, method="nearest", distance="glm", caliper=caliper,
                    ratio=1, random_state=SEED)
    m.fit(f"case ~ {' + '.join(covariates)}")

    matched = data.loc[m.matched_data.index]
    cases = matched[matched["case"] == 1].assign(group="case")
    controls = matched[matched["case"] == 0].assign(group="control")

    balance = balance_table(data, cases, controls, covariates, label)
    print(f"{label}: kept {len(cases)} of {int(data['case'].sum())} cases "
          f"and {len(controls)} of {int((data['case'] == 0).sum())} controls")
    print(balance[["covariate", "mean_case", "mean_control", "smd_before", "smd_after"]]
          .round(3).to_string(index=False))

    matched = pd.concat([cases, controls], ignore_index=True).drop(columns="case")
    return matched, balance


def balance_table(data, cases, controls, covariates, label):
    """
    Covariate means and standardised mean differences (SMD) before and after matching.
    The SMD denominator is the pooled SD of the unmatched groups, so both SMDs share
    one scale.
    """
    all_cases, all_controls = data[data["case"] == 1], data[data["case"] == 0]
    rows = []
    for cov in covariates:
        sd = np.sqrt((all_cases[cov].var() + all_controls[cov].var()) / 2)
        rows.append({
            "cohort": label,
            "covariate": cov,
            "n_case_before": len(all_cases),
            "n_control_before": len(all_controls),
            "n_case_after": len(cases),
            "n_control_after": len(controls),
            "mean_case": cases[cov].mean(),
            "mean_control": controls[cov].mean(),
            "smd_before": (all_cases[cov].mean() - all_controls[cov].mean()) / sd,
            "smd_after": (cases[cov].mean() - controls[cov].mean()) / sd,
        })
    return pd.DataFrame(rows)


def marker_groups(df, marker, inflamed_side):
    """
    Lowest and highest decile of a blood marker in H4H, with the 0/1 column "case".
    The inflamed end is the case group ("high" for CRP, "low" for the negative
    acute-phase reactant albumin), so every fingerprint reads inflamed minus
    non-inflamed. Values tied at a cut-off belong to the group, so a group can hold
    more than a tenth of the cohort.
    """
    low, high = df[marker].quantile([LOW_Q, HIGH_Q])
    is_low, is_high = df[marker] <= low, df[marker] >= high

    groups = df[is_low | is_high].copy()
    groups["case"] = (is_high if inflamed_side == "high" else is_low)[groups.index].astype(int)

    print(f"{marker}: low n = {is_low.sum()} (<= {low:.2f}), "
          f"high n = {is_high.sum()} (>= {high:.2f}), cases = {inflamed_side} end")
    return groups