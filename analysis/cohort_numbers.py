"""
Numbers for the cohort descriptions in the Methods and Results. The numbers of
removed H4H participants and of unused post-surgical visits are printed by
data_preparation/preprocess_data.py.

Run: python -m analysis.cohort_numbers
"""

import numpy as np
from sksurv.nonparametric import kaplan_meier_estimator

from config import MARKERS, LOW_Q, HIGH_Q
from utils.utils import load_preprocessed, load_cohort, get_group


def mean_sd(values, digits=1):
    return f"{values.mean():.{digits}f} +- {values.std():.{digits}f}"


def median_iqr(values, digits=1):
    """Median (IQR), with the number of available values; for skewed markers like CRP."""
    v = values.dropna()
    q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
    return f"{med:.{digits}f} ({q1:.{digits}f}-{q3:.{digits}f}), n = {len(v)}"


def survival_summary(df):
    """Patients, events and censored; median follow-up by reverse Kaplan-Meier."""
    events = int((df["Status"] == 1).sum())
    # reverse Kaplan-Meier: censoring is the "event", death ends follow-up early
    time, prob = kaplan_meier_estimator((df["Status"] == 0).to_numpy(),
                                        df["Time"].to_numpy(float))
    follow_up = time[prob <= 0.5][0] if (prob <= 0.5).any() else np.nan
    return (f"{len(df)} patients, {events} events, {len(df) - events} censored, "
            f"median follow-up {follow_up:.0f} days")


if __name__ == "__main__":

    ########## H4H ##########

    h4h = load_preprocessed("h4h")
    print("## H4H")
    print(f"participants {len(h4h)} | age {mean_sd(h4h['age'])} years | "
          f"BMI {mean_sd(h4h['bmi'])} kg/m2 | female {(h4h['sex'] == 1).mean():.0%}")
    print(f"CRP median {median_iqr(h4h['crp'])} mg/L | albumin {mean_sd(h4h['albumin'])} g/L")

    for marker, inflamed_side in MARKERS.items():
        low, high = h4h[marker].quantile([LOW_Q, HIGH_Q])
        pairs = len(get_group(load_cohort(marker), "case"))
        print(f"{marker}: low <= {low:g} (n = {(h4h[marker] <= low).sum()}), "
              f"high >= {high:g} (n = {(h4h[marker] >= high).sum()}), "
              f"inflamed = {inflamed_side} | {pairs} matched pairs")

    ########## L4L ##########

    l4l = load_preprocessed("l4l")
    baseline = l4l[l4l["naive_baseline"]]
    post = l4l[l4l["surgical_pair"] & l4l["after_surgery"]]
    print("\n## L4L")
    print(f"healthy controls {(l4l['patient_category'] == 'Healthy').sum()} | "
          f"lung cancer patients {len(baseline)} | "
          f"post-surgical samples {len(post)} "
          f"(acute {(post['surgery_window'] == 'acute').sum()}, "
          f"resolved {(post['surgery_window'] == 'resolved').sum()}) | "
          f"lung cancer samples {len(baseline) + len(post)}")
    print(f"CRP of the lung cancer patients at baseline: median {median_iqr(baseline['crp'])} mg/L")
    print(f"matched lung cancer / control pairs {len(get_group(load_cohort('luca'), 'case'))}")

    ########## survival ##########

    followed = baseline.dropna(subset=["Status", "Time"])
    train = load_cohort("survival")
    print("\n## Survival")
    print(f"survival data available : {survival_summary(followed)}")
    print(f"Cox training set        : {survival_summary(train)}")
    print(f"surgical patients with survival data, excluded from training: "
          f"{len(followed) - len(train)}")