"""
Table S1: similarity of the differential fingerprint of every H4H variable below with
the lung cancer fingerprint. For each variable, as for CRP and albumin in the main
analysis: lowest vs highest decile, matched 1:1 on age, sex and BMI (propensity score,
caliper), fingerprint = high minus low, then Pearson r and cosine similarity SC with
lung cancer per band, with bootstrap CIs. A negative r means that the low end of the
variable resembles lung cancer. CRP and albumin use the main-analysis cohorts and
bootstrap replicates, so their rows match the manuscript exactly.

Writes output/tables/all_marker_analysis.tex and one figure per variable to
output/individual_figures/h4h_markers/, sorted by |r| over the full range.

Run: python -m table_generation.h4h_marker_table
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from config import (WAVENUMBERS, FIG_DIR, TABLE_DIR, H4H_COVARIATES, MARKERS, CALIPER, LOW_Q,
                    HIGH_Q, SEED)
from utils.utils import load_preprocessed, load_cohort, quiet
from utils.cohort_utils import match, marker_groups
from utils.plotting_utils import draw_fingerprints
from utils.fingerprint_utils import (BANDS, N_BOOT, spectra, bootstrap_fingerprint,
                                     similarity)

VARIABLES = ["bmi", "hemoglobin", "hematocrit", "white_blood_cells", "platelet_count",
             "ast", "alt", "ggt", "lactate_dehydrogenase", "creatinine", "egfr",
             "sodium", "potassium", "calcium", "chloride", "total_cholesterol",
             "ldl_cholesterol", "hdl_cholesterol", "triglycerides", "total_bilirubin",
             "total_protein", "albumin", "glucose", "insulin", "hba1c", "tsh", "cea",
             "crp", "age"]
MIN_PAIRS = 10                      # fewer matched pairs: no fingerprint
SHORT = dict(zip(BANDS, ["full", "1000-1800", "2800-3000"]))
FULL = "full (silent region cut)"             # band the output is sorted by
MARKER_FIG_DIR = os.path.join(FIG_DIR, "h4h_markers")
TABLE_PATH = os.path.join(TABLE_DIR, "all_marker_analysis.tex")

# names in the LaTeX table
NAMES = {"bmi": "BMI", "hemoglobin": "Hemoglobin", "hematocrit": "Hematocrit",
         "white_blood_cells": "White blood cells", "platelet_count": "Platelet count",
         "ast": "AST", "alt": "ALT", "ggt": "GGT", "lactate_dehydrogenase": "LDH",
         "creatinine": "Creatinine", "egfr": "eGFR", "sodium": "Sodium",
         "potassium": "Potassium", "calcium": "Calcium", "chloride": "Chloride",
         "total_cholesterol": "Total cholesterol", "ldl_cholesterol": "LDL cholesterol",
         "hdl_cholesterol": "HDL cholesterol", "triglycerides": "Triglycerides",
         "total_bilirubin": "Total bilirubin", "total_protein": "Total protein",
         "albumin": "Albumin", "glucose": "Glucose", "insulin": "Insulin", "hba1c": "HbA1c",
         "tsh": "TSH", "cea": "CEA", "crp": "CRP", "age": "Age"}

# abbreviations explained in the caption of the LaTeX table
ABBREVIATIONS = {"bmi": ("BMI", "body mass index"),
                 "ast": ("AST", "aspartate aminotransferase"),
                 "alt": ("ALT", "alanine aminotransferase"),
                 "ggt": ("GGT", "gamma-glutamyl transferase"),
                 "lactate_dehydrogenase": ("LDH", "lactate dehydrogenase"),
                 "egfr": ("eGFR", "estimated glomerular filtration rate"),
                 "ldl_cholesterol": ("LDL", "low-density lipoprotein"),
                 "hdl_cholesterol": ("HDL", "high-density lipoprotein"),
                 "hba1c": ("HbA1c", "glycated hemoglobin"),
                 "tsh": ("TSH", "thyroid-stimulating hormone"),
                 "cea": ("CEA", "carcinoembryonic antigen"),
                 "crp": ("CRP", "C-reactive protein")}


def matched_contrast(h4h, var):
    """
    Matched high and low decile of var, the case side ("high" unless MARKERS says
    otherwise) and a row describing the groups and the matching.
    """
    df = h4h.assign(**{var: pd.to_numeric(h4h[var], errors="coerce")}).dropna(subset=[var])
    low, high = df[var].quantile([LOW_Q, HIGH_Q])
    side = MARKERS.get(var, "high")
    covariates = [c for c in H4H_COVARIATES if c != var]
    info = {"variable": var, "low <=": f"{low:.4g}", "high >=": f"{high:.4g}",
            "n low": int((df[var] <= low).sum()), "n high": int((df[var] >= high).sum()),
            "cases": side, "matched on": "+".join(covariates)}
    if low >= high:
        return None, side, {**info, "note": "cut-offs coincide"}

    cohort, balance = quiet(match, quiet(marker_groups, df, var, side),
                            covariates, label=var, caliper=CALIPER)
    pairs = int((cohort["group"] == "case").sum())
    info.update({"pairs": pairs, "max |SMD|": round(float(balance["smd_after"].abs().max()), 3)})
    if pairs < MIN_PAIRS:
        return None, side, {**info, "note": f"fewer than {MIN_PAIRS} pairs"}
    return cohort, side, info


def similarity_to_luca(var, fp, boot, fp_luca, boot_luca):
    """Pearson r and cosine similarity with lung cancer per band [95% CI]."""
    row = {"variable": var}
    for band, mask in BANDS.items():
        estimates = similarity(fp, fp_luca, mask)
        replicates = similarity(boot, boot_luca, mask)
        for measure, estimate, reps in zip(("r", "SC"), estimates, replicates):
            lo, hi = np.percentile(reps, [2.5, 97.5])
            row[f"{measure} {SHORT[band]} [95% CI]"] = f"{estimate:+.3f} [{lo:+.2f}, {hi:+.2f}]"
            # numbers for the LaTeX table; columns starting with _ are not printed
            row[f"_ci_{measure}_{band}"] = (estimate, lo, hi)
            row[f"_outside_{measure}_{band}"] = not lo <= estimate <= hi
        row[f"_r_{band}"] = estimates[0]
    return row


def latex_number(value):
    """Two decimals, with a proper minus sign."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text.replace("-", "$-$")


def write_latex_table(sim, skipped, path):
    """r and SC [95% CI] of every variable per band, rows in the order of sim."""
    rows = []
    for _, row in sim.iterrows():
        cells = [NAMES.get(row["variable"], row["variable"].replace("_", " "))]
        for band in BANDS:
            for measure in ("r", "SC"):
                estimate, lo, hi = row[f"_ci_{measure}_{band}"]
                star = "$^*$" if row[f"_outside_{measure}_{band}"] else ""
                cells.append(f"{latex_number(estimate)} [{latex_number(lo)}, "
                             f"{latex_number(hi)}]{star}")
        rows.append(" & ".join(cells) + r" \\")

    # abbreviations of the variables in the table, alphabetically
    shown = [v for v in sim["variable"] if v in ABBREVIATIONS]
    abbreviations = "; ".join(f"{ABBREVIATIONS[v][0]}: {ABBREVIATIONS[v][1]}"
                              for v in sorted(shown, key=lambda v: ABBREVIATIONS[v][0].lower()))
    not_shown = "; ".join(f"{NAMES.get(v, v)} ({reason})" for v, reason in skipped)
    starred = any(row[c] for _, row in sim.iterrows() for c in sim if c.startswith("_outside_"))
    caption = (
        r"Similarity of the differential fingerprints of H4H laboratory markers and "
        r"demographics (age, BMI) with the lung cancer fingerprint. Each fingerprint is high "
        r"minus low; a negative value means that the low end of the variable resembles lung "
        r"cancer. $r$: Pearson correlation; $S_C$: cosine similarity; 95\% CI in brackets."
        + (f" {abbreviations}." if abbreviations else "")
        + (r" $^*$Estimate outside its own interval; the interval is not reliable there."
           if starred else "")
        + (f" Not shown: {not_shown}." if not_shown else ""))

    lines = [r"\begin{table}[ht]",
             r"\centering",
             r"\caption{" + caption + "}",
             r"\label{tab:all_markers}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{lcccccc}",
             r"\toprule",
             r" & \multicolumn{2}{c}{Full range}"
             r" & \multicolumn{2}{c}{1000--1800 cm$^{-1}$}"
             r" & \multicolumn{2}{c}{2800--3000 cm$^{-1}$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Variable & $r$ & $S_C$ & $r$ & $S_C$ & $r$ & $S_C$ \\",
             r"\midrule",
             *rows,
             r"\bottomrule",
             r"\end{tabular}}",
             r"\end{table}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def draw_marker(var, fp, fp_luca, luca_controls, info, rank, n_ranked, r_full):
    """Lung cancer and high - low var fingerprint with r per window; saved, figure returned."""
    # y range: at least that of Figure 1, larger if a fingerprint does not fit
    lim = max(0.005, np.ceil(1.15 * max(np.abs(fp).max(), np.abs(fp_luca).max()) * 1e3) / 1e3)
    fig, _, _ = draw_fingerprints(
        [fp_luca, fp], WAVENUMBERS,
        labels=["L4L: lung cancer (therapy naive) - healthy controls",
                f"H4H: high {var} (>= {info['high >=']}) - low {var} (<= {info['low <=']}), "
                f"n = {info['pairs']} pairs"],
        colors=["red", "tab:blue"], controls=luca_controls, corr="fixed", corr_pairs=[(0, 1)],
        ylims=(-lim, lim), figsize=(12, 3.4),
        title=f"{var}: r (full) = {r_full:+.2f}, rank {rank} of {n_ranked} by |r|",
        fig_dir=MARKER_FIG_DIR, fig_name=f"h4h_marker_{var}.pdf", show=False)
    return fig


if __name__ == "__main__":

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 100)

    h4h = load_preprocessed("h4h")
    rng = np.random.default_rng(SEED)
    luca = load_cohort("luca")
    fp_luca, boot_luca = bootstrap_fingerprint(luca, rng)
    # CRP and albumin as in the main analysis: drawn right after lung cancer, in the order
    # of table_generation/fingerprint_similarity.py, so the replicates are identical to it
    main_cohorts = {marker: load_cohort(marker) for marker in ("crp", "albumin")}
    main_boot = {marker: bootstrap_fingerprint(cohort, rng)
                 for marker, cohort in main_cohorts.items()}
    print(f"H4H: {len(h4h)} participants | lung cancer fingerprint: L4L luca cohort | "
          f"{N_BOOT} bootstrap replicates\n")

    groups, similarities, fingerprints, skipped = [], [], {}, []
    for var in VARIABLES:
        if var not in h4h:
            print(f"{var:<24} not in the H4H data, skipped", flush=True)
            skipped.append((var, "not in the data"))
            continue
        try:
            cohort, side, info = matched_contrast(h4h, var)
        except Exception as error:          # e.g. a propensity model that fails
            print(f"{var:<24} matching failed: {error}", flush=True)
            skipped.append((var, "matching failed"))
            continue
        groups.append(info)
        if cohort is None:
            print(f"{var:<24} skipped: {info['note']}", flush=True)
            skipped.append((var, info["note"]))
            continue

        if var in main_boot:                # identical to the main analysis
            fp, boot = main_boot[var]
            info["pairs"] = int((main_cohorts[var]["group"] == "case").sum())
        else:
            fp, boot = bootstrap_fingerprint(cohort, rng)
        if side == "low":                   # case - control is low - high: flip to high - low
            fp, boot = -fp, -boot
        similarities.append(similarity_to_luca(var, fp, boot, fp_luca, boot_luca))
        fingerprints[var] = (fp, info)
        print(f"{var:<24} {info['pairs']:>5} pairs, r (full) = "
              f"{similarities[-1][f'_r_{FULL}']:+.3f}", flush=True)

    # both tables sorted by |r| with lung cancer over the full range
    sim = pd.DataFrame(similarities)
    sim = sim.reindex(sim[f"_r_{FULL}"].abs().sort_values(ascending=False).index)
    order = list(sim["variable"])
    grp = pd.DataFrame(groups).set_index("variable")
    grp = grp.loc[order + [v for v in grp.index if v not in order]].reset_index()

    print("\n## Groups and matching (high and low decile, ties included)")
    print("max |SMD|: largest standardized mean difference of the matching covariates "
          "after matching; above 0.1, the groups are not balanced\n")
    print(grp.fillna("").to_string(index=False))

    print("\n## Similarity of the high - low fingerprint to the lung cancer fingerprint")
    print("r: Pearson correlation (shape), SC: cosine similarity (distance); sorted by |r| "
          "over the full range\n")
    print(sim.drop(columns=[c for c in sim if c.startswith("_")]).to_string(index=False))

    # the percentile interval assumes the replicates are centred on the estimate
    outside = [(row["variable"], measure, SHORT[band]) for _, row in sim.iterrows()
               for band in BANDS for measure in ("r", "SC")
               if row[f"_outside_{measure}_{band}"]]
    if outside:
        print("\nWARNING: estimate outside its own interval, so the percentile interval is "
              "not reliable there: " + ", ".join(f"{v} ({m}, {b})" for v, m, b in outside))

    ########## table for the appendix ##########
    write_latex_table(sim, skipped, TABLE_PATH)
    print(f"\nLaTeX table written to {TABLE_PATH}")

    ########## figures, in the sorted order ##########
    os.makedirs(MARKER_FIG_DIR, exist_ok=True)
    luca_controls = spectra(luca, "control")
    with PdfPages(os.path.join(MARKER_FIG_DIR, "h4h_markers_all.pdf")) as pdf:
        for rank, (_, row) in enumerate(sim.iterrows(), start=1):
            fp, info = fingerprints[row["variable"]]
            fig = draw_marker(row["variable"], fp, fp_luca, luca_controls, info, rank,
                              len(sim), row[f"_r_{FULL}"])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(f"\nFigures written to {MARKER_FIG_DIR}/: h4h_marker_<variable>.pdf for "
          f"{len(sim)} variables, and all of them in h4h_markers_all.pdf")