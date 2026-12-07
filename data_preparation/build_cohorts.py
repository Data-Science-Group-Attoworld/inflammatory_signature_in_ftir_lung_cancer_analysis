"""
Step 2: build the main cohorts once and save them to data_processed/cohorts/.
The main analyses only load these files (utils.utils.load_cohort).

Five matchings, one file each ("group" labels the rows):
    luca.parquet              therapy-naive lung cancer vs L4L controls      case / control
    crp.parquet               H4H highest vs lowest CRP decile               case / control
    albumin.parquet           H4H lowest vs highest albumin decile           case / control
    surgery_acute.parquet     pairs sampled <= 30 days after surgery         pre / post / control
    surgery_resolved.parquet  pairs sampled >= 90 days after surgery         pre / post / control

plus
    survival.parquet          Cox training set: therapy-naive patients with follow-up,
                              patients of the surgical analysis excluded (not matched)
    matching_balance.csv      covariate balance before and after every matching

The case group is always the diseased or inflamed one, so a differential
fingerprint is mean(case) - mean(control), or mean(pre / post) - mean(control).

Run: python -m data_preparation.build_cohorts
"""

import os

import numpy as np
import pandas as pd

from config import COHORT_DIR, MARKERS, H4H_COVARIATES, L4L_COVARIATES, CALIPER
from utils.utils import load_preprocessed, save_cohort, get_group
from utils.cohort_utils import case_control_frame, match, marker_groups

if __name__ == "__main__":

    h4h = load_preprocessed("h4h")
    l4l = load_preprocessed("l4l")
    healthy = l4l[l4l["patient_category"] == "Healthy"]
    balance = []

    ########## 1. Lung cancer vs healthy controls ##########
    print("\n## Lung cancer (therapy-naive baseline) vs healthy controls")
    luca, bal = match(case_control_frame(l4l[l4l["naive_baseline"]], healthy),
                      L4L_COVARIATES, label="luca")
    save_cohort(luca, "luca")
    balance.append(bal)

    ########## 2. H4H inflammation contrasts: CRP and albumin ##########
    for marker, inflamed_side in MARKERS.items():
        print(f"\n## H4H {marker}: {inflamed_side} decile vs opposite decile")
        cohort, bal = match(marker_groups(h4h, marker, inflamed_side),
                            H4H_COVARIATES, label=marker, caliper=CALIPER)
        save_cohort(cohort, marker)
        balance.append(bal)

    ########## 3. Surgical pairs: acute and resolved window ##########
    # pairs and windows are set in preprocess_data.py; controls are matched to
    # the pre-surgical visits and serve for the pre- and post-surgical fingerprint
    for window in ["acute", "resolved"]:
        print(f"\n## Surgery, {window} window vs healthy controls")
        pairs = l4l[l4l["surgical_pair"] & (l4l["surgery_window"] == window)]
        pairs = pairs.assign(group=np.where(pairs["after_surgery"], "post", "pre"))

        matched, bal = match(case_control_frame(get_group(pairs, "pre"), healthy),
                             L4L_COVARIATES, label=f"surgery_{window}")
        save_cohort(pd.concat([pairs, get_group(matched, "control")]), f"surgery_{window}")
        balance.append(bal)

    ########## 4. Survival training set ##########
    # patients of the surgical analysis are excluded, so their risk scores are
    # out of sample
    print("\n## Survival training set")
    surgical_patients = l4l.loc[l4l["surgical_pair"], "patient_id"]
    survival = l4l[l4l["naive_baseline"]
                   & l4l["Status"].notna() & l4l["Time"].notna()
                   & ~l4l["patient_id"].isin(surgical_patients)]
    save_cohort(survival, "survival")

    pd.concat(balance, ignore_index=True).to_csv(
        os.path.join(COHORT_DIR, "matching_balance.csv"), index=False)
    print(f"\nsaved matching_balance.csv to {COHORT_DIR}")