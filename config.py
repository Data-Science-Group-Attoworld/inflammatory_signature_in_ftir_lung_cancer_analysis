"""
Paths and study constants shared by all scripts. All paths are absolute (built from
the location of this file), so no script depends on the working directory.
"""

import os

from attokit.ftir.utils import load_ftir_wavenumbers

# paths: inputs and intermediate data
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data_raw")
DATA_DIR = os.path.join(ROOT, "data_processed")
COHORT_DIR = os.path.join(DATA_DIR, "cohorts")

# paths: everything the scripts generate for the manuscript
OUTPUT_DIR = os.path.join(ROOT, "output")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")                     # CSV and LaTeX tables
MANUSCRIPT_FIG_DIR = os.path.join(OUTPUT_DIR, "manuscript_figures")  # combined figures
FIG_DIR = os.path.join(OUTPUT_DIR, "individual_figures")           # single panels, extras

# cohort definitions
ACUTE_MAX, RESOLVED_MIN = 30, 90     # days after surgery: acute <= 30, resolved >= 90
LOW_Q, HIGH_Q = 0.10, 0.90           # decile cut-offs for the H4H marker groups
MARKERS = {                          # H4H column -> end of the distribution that is inflamed
    "crp": "high",                   # positive acute-phase reactant
    "albumin": "low",                # negative acute-phase reactant
}
H4H_COVARIATES = ["age", "sex", "bmi"]
L4L_COVARIATES = ["age", "sex_numeric", "bmi"]

# matching
CALIPER = 0.05                       # H4H only, in SD of the propensity score
SEED = 42

# survival model
ALPHA = 30                           # ridge penalty of the Cox model

# spectral features used in all analyses
WAVENUMBERS = load_ftir_wavenumbers(
    cut_silent_region=True, cut_spectra_borders=True, as_strings=True)

# complete spectrum, including the spectral borders (< 1000 and > 3000 cm-1) and
# the silent region; used only for the sliding-window correlation of Figure 1
WAVENUMBERS_FULL = load_ftir_wavenumbers(
    cut_silent_region=False, cut_spectra_borders=False, as_strings=True)

H4H_COPD = {"H4H_24_0900", "H4H_14_0987",  # H4H participants with COPD, excluded
            "H4H_15_0117", "H4H_16_0215"}