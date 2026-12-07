"""
Step 1: raw data -> data_processed/{h4h,l4l}_preprocessed.parquet

H4H  first visit of every participant without a verified cancer diagnosis
L4L  healthy controls, the therapy-naive baseline of every lung cancer patient and,
     for patients whose first treatment was surgery alone, the post-surgical visit
     in the acute or the resolved window

The complete spectrum (WAVENUMBERS_FULL) is kept for the sliding-window correlation
of Figure 1; all other analyses use WAVENUMBERS.

Run: python -m data_preparation.preprocess_data
"""

import os

import numpy as np
import pandas as pd

from attokit.h4h.data import load
from attokit.ftir.preprocessing import preprocess_FTIR
from attokit.ftir.utils import load_ftir_wavenumbers

from config import (RAW_DIR, DATA_DIR, ACUTE_MAX, RESOLVED_MIN,
                    WAVENUMBERS, WAVENUMBERS_FULL, H4H_COPD)
from utils.preprocessing_functions import parse_measurements, parse_stage

H4H_RAW = os.path.join(RAW_DIR, "h4h")
L4L_RAW = os.path.join(RAW_DIR, "l4l")

# patients with a therapy recorded after the visit it belongs to
TREATED_AT_BASELINE = {"L4LC_0358", "L4LC_0546", "L4LC_0634"}


########## H4H ##########

def preprocess_h4h():
    """First visit of every H4H participant without a verified cancer diagnosis."""
    h4h = load(
        file_path_ftir_szeged=os.path.join(H4H_RAW, "szeged_FTIR_raw_latest_per_sample.parquet"),
        file_path_ftir_garching=os.path.join(H4H_RAW, "garching_FTIR_raw_latest_per_sample.parquet"),
        file_path_hematology=os.path.join(H4H_RAW, "hematology_cleaned.parquet"),
        preprocess=True,
    )

    cases = pd.read_excel(os.path.join(
        H4H_RAW, "2026-06 Select CASES for spectral analysis campaign 1.xlsx"))
    is_cancer = cases["CARDIOMETABOLIC DISEASE TYPE"].str.contains("cancer", case=False, na=False)
    cancer = h4h["subject_id"].isin(cases.loc[is_cancer, "subject_id"])
    print(f"Removed {h4h.loc[cancer, 'subject_id'].nunique()} participants "
          f"({cancer.sum()} samples) with a verified cancer diagnosis.")
    copd = h4h["subject_id"].isin(H4H_COPD)
    print(f"Removed {h4h.loc[copd, 'subject_id'].nunique()} participants "
          f"({copd.sum()} samples) with COPD.")

    h4h = h4h[~cancer & ~copd].drop_duplicates(subset="subject_id", keep="first")
    n_first_visits = len(h4h)
    h4h.columns = h4h.columns.astype(str)          # spectral columns are numbers

    # complete records over every column except the spectral points outside
    # WAVENUMBERS, so keeping them never changes which participants are included
    extra = set(WAVENUMBERS_FULL) - set(WAVENUMBERS)
    h4h = h4h.dropna(subset=[c for c in h4h.columns if c not in extra]).reset_index(drop=True)
    h4h["bmi"] = pd.to_numeric(h4h["bmi"])
    print(f"H4H: {n_first_visits} participants, {len(h4h)} with complete records.")
    return h4h


########## L4L ##########

def load_l4l_spectra():
    """Preprocessed L4L spectra, keeping the first measurement of every sample."""
    spectra = parse_measurements(os.path.join(L4L_RAW, "L4L_JSONs"),
                                 load_ftir_wavenumbers(False, False))
    n_measured = len(spectra)
    spectra = preprocess_FTIR(spectra)
    n_passed = len(spectra)
    spectra = spectra.drop_duplicates(subset="sample_id", keep="first")
    print(f"L4L spectra: {n_measured} measurements, {n_passed} after FTIR preprocessing, "
          f"{len(spectra)} after removing repeated measurements.")
    return spectra


def load_l4l_clinical():
    """Visits of lung cancer patients and healthy controls, with survival and stage."""
    clinical = pd.read_excel(os.path.join(L4L_RAW, "L4L_all_clinical_data.xlsx"))
    clinical = clinical[clinical["patient_category"].isin(["Healthy", "Lung cancer"])]

    l4l = clinical[["patient_id", "sample_id", "redcap_event_name", "patient_category",
                    "therapy_naive", "date_visit", "crp", "albumin",
                    "sex_numeric", "age", "bmi", "smoking_status", "cholesterol"]].copy()
    l4l["date_visit"] = pd.to_datetime(l4l["date_visit"], errors="coerce")
    l4l["visit_num"] = pd.to_numeric(
        l4l["redcap_event_name"].str.extract(r"(\d+)")[0], errors="coerce")

    survival = pd.read_excel(os.path.join(L4L_RAW, "metafile_survival.xlsx"))
    l4l = l4l.merge(survival[["sample_id", "Status", "Time"]], on="sample_id", how="left")

    # stage is a fixed patient attribute
    stages = pd.read_excel(os.path.join(L4L_RAW, "lung_cancer_stage.xlsx"))
    stages = stages.rename(columns={"Patient ID": "patient_id", "Stage": "stage"})
    stages["stage"] = stages["stage"].map(parse_stage)
    stages = stages.dropna(subset=["stage"]).drop_duplicates(subset="patient_id")
    return l4l.merge(stages[["patient_id", "stage"]], on="patient_id", how="left")


def add_surgery(l4l):
    """
    Drop patients already treated at baseline, and add the days since surgery for
    patients whose first therapy was surgery alone. The surgery date is attached to
    the visit the therapy is recorded at; days_since_surgery >= 0 marks that visit
    as post-surgical.
    """
    therapy = pd.read_excel(os.path.join(L4L_RAW, "20230613123423_BS_ASK_Lung.xlsx"),
                            sheet_name="Therapies")
    therapy["date_therapy_start"] = pd.to_datetime(therapy["date_therapy_start"], errors="coerce")
    therapy["visit_num"] = pd.to_numeric(
        therapy["redcap_event_name"].str.extract(r"(\d+)")[0], errors="coerce")

    treated = set(therapy.loc[therapy["visit_num"] == 1, "patient_id"]) | TREATED_AT_BASELINE
    is_treated = l4l["patient_id"].isin(treated)
    print(f"Dropped {is_treated.sum()} visits of patients already treated at baseline.")
    l4l = l4l[~is_treated]

    # first therapy visit of every patient, surgery alone
    therapy = therapy[therapy["patient_id"].isin(l4l["patient_id"])]
    first = therapy[therapy["visit_num"]
                    == therapy.groupby("patient_id")["visit_num"].transform("min")]
    surgery_only = first.groupby("patient_id")["therapy_type"].agg(
        lambda types: set(types) == {"Surgery"})
    print(f"{int(surgery_only.sum())} patients whose first therapy was surgery alone.")

    surgery = (first[first["patient_id"].isin(surgery_only[surgery_only].index)]
               .dropna(subset=["date_therapy_start"])
               .drop_duplicates(subset=["patient_id", "visit_num"])
               .rename(columns={"date_therapy_start": "date_surgery"}))
    l4l = l4l.merge(surgery[["patient_id", "visit_num", "date_surgery"]],
                    on=["patient_id", "visit_num"], how="left")
    l4l["days_since_surgery"] = (l4l["date_visit"] - l4l["date_surgery"]).dt.days
    l4l["after_surgery"] = l4l["days_since_surgery"] >= 0
    return l4l


def select_visits(l4l):
    """
    Keep healthy controls, therapy-naive baselines and the surgical pairs.
    Age, sex and BMI are needed for matching, so visits without them are dropped;
    a post-surgical visit is matched through its baseline and may miss them.
    """
    l4l["naive_baseline"] = ((l4l["patient_category"] == "Lung cancer")
                             & (l4l["visit_num"] == 1)
                             & (l4l["therapy_naive"] == "Yes"))

    complete = l4l[["age", "sex_numeric", "bmi"]].notna().all(axis=1)
    print(f"Dropped {(~complete & ~l4l['after_surgery']).sum()} visits without age, sex or BMI.")
    l4l = l4l[complete | l4l["after_surgery"]].copy()

    # post-surgical visit in one of the two windows
    days = l4l["days_since_surgery"]
    l4l["surgery_window"] = np.select(
        [l4l["after_surgery"] & (days <= ACUTE_MAX), days >= RESOLVED_MIN],
        ["acute", "resolved"], default=None)
    in_window = l4l["surgery_window"].notna()
    print(f"{(l4l['after_surgery'] & ~in_window).sum()} post-surgical visits sampled "
          f"between {ACUTE_MAX} and {RESOLVED_MIN} days are not used.")

    # a pair is a therapy-naive baseline plus a post-surgical visit in a window;
    # both rows carry the window of the post-surgical visit
    pair_patients = (set(l4l.loc[in_window, "patient_id"])
                     & set(l4l.loc[l4l["naive_baseline"], "patient_id"]))
    l4l["surgical_pair"] = (l4l["patient_id"].isin(pair_patients)
                            & (l4l["naive_baseline"] | in_window))
    window = l4l.loc[l4l["surgical_pair"] & in_window].set_index("patient_id")["surgery_window"]
    l4l["surgery_window"] = l4l["patient_id"].map(window).where(l4l["surgical_pair"])

    keep = (l4l["patient_category"] == "Healthy") | l4l["naive_baseline"] | l4l["surgical_pair"]
    l4l = l4l[keep].reset_index(drop=True)

    pair_counts = l4l[l4l["surgical_pair"]].groupby("patient_id").size()
    assert (pair_counts == 2).all(), pair_counts[pair_counts != 2]

    post = l4l.loc[l4l["surgical_pair"] & l4l["after_surgery"], "surgery_window"]
    print(f"L4L: {(l4l['patient_category'] == 'Healthy').sum()} healthy controls, "
          f"{l4l['naive_baseline'].sum()} therapy-naive baselines, "
          f"{len(pair_patients)} surgical pairs "
          f"({(post == 'acute').sum()} acute, {(post == 'resolved').sum()} resolved).")
    return l4l


if __name__ == "__main__":

    os.makedirs(DATA_DIR, exist_ok=True)

    print("## H4H")
    h4h = preprocess_h4h()
    h4h.to_parquet(os.path.join(DATA_DIR, "h4h_preprocessed.parquet"))

    print("\n## L4L")
    spectra = load_l4l_spectra()
    l4l = load_l4l_clinical()
    l4l = l4l[l4l["sample_id"].isin(spectra["sample_id"])]
    print(f"{len(l4l)} visits with a spectrum.")
    l4l = select_visits(add_surgery(l4l))

    l4l = l4l.merge(spectra, on="sample_id", how="inner")
    l4l.columns = l4l.columns.astype(str)          # spectral columns are numbers
    l4l.to_parquet(os.path.join(DATA_DIR, "l4l_preprocessed.parquet"), index=False)
    print(f"Saved L4L: {len(l4l)} samples.")
