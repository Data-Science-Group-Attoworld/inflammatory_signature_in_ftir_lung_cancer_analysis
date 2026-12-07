"""
Helper functions for data_preparation/preprocess_data.py.
"""

import os
import json

import numpy as np
import pandas as pd


def parse_measurements(root_dir, wavenumbers):
    """
    All L4L measurement JSONs of a folder as one DataFrame, one row per file.
    Files start with the 6-digit sample id; the absorbance values ("AB Data")
    are reversed to match the order of `wavenumbers`.
    """
    spectra, sample_ids = [], []
    for file_name in sorted(os.listdir(root_dir)):
        if not (file_name.lower().endswith(".json") and file_name[:6].isdigit()):
            continue
        with open(os.path.join(root_dir, file_name)) as f:
            spectra.append(json.load(f)["AB Data"][::-1])
        sample_ids.append(file_name[:6])

    df = pd.DataFrame(spectra, columns=wavenumbers)
    df.insert(0, "sample_id", sample_ids)
    return df


def parse_stage(value):
    """Map roman stage labels (I, IIB, IIIA, IIIC, IV) to 1, 2, 3, 4."""
    text = str(value).strip().upper()
    for roman, number in {"IV": 4, "III": 3, "II": 2, "I": 1}.items():
        if text.startswith(roman):
            return number
    return np.nan