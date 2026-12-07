"""
Is the axis shared with lung cancer inflammation, or an albumin shift? The two H4H
contrasts are matched once more, each with the other marker added to the covariates:
  high - low CRP        matched on age, sex, BMI and albumin
  low - high albumin    matched on age, sex, BMI and log CRP
and compared with the lung cancer fingerprint, next to the main-analysis versions.
Albumin is itself a negative acute-phase reactant, so matching on it also removes part
of the inflammation it reflects.

Prints the table; Figure S1 is drawn by data_plotting/manuscript_figures.py with
matched_on_other().

Run: python -m analysis.crp_albumin_cross_matching
"""

import numpy as np
import pandas as pd

from config import H4H_COVARIATES, MARKERS, CALIPER, SEED
from utils.utils import load_preprocessed, load_cohort, get_group, quiet, interval, with_ci
from utils.cohort_utils import match, marker_groups
from utils.fingerprint_utils import BANDS, WN, N_BOOT, bootstrap_fingerprint, similarity

# marker of the contrast -> (name, other marker, column the other marker is matched on)
CONTRASTS = {"crp": ("high CRP - low CRP", "albumin", "albumin"),
             "albumin": ("low albumin - high albumin", "crp", "log_crp")}
PROTEIN, FULL = BANDS["1000 - 1800"], BANDS["full (silent region cut)"]


def log_crp(df):
    return np.log(pd.to_numeric(df["crp"], errors="coerce").clip(lower=0.1))


def matched_on_other(h4h, marker):
    """The H4H contrast of marker, matched on age, sex, BMI and the other marker."""
    adjust = CONTRASTS[marker][2]
    groups = quiet(marker_groups, h4h.assign(log_crp=log_crp(h4h)), marker, MARKERS[marker])
    cohort, _ = quiet(match, groups, H4H_COVARIATES + [adjust], label=f"{marker} | {adjust}",
                      caliper=CALIPER)
    return cohort


def other_marker(cohort, other):
    """The other marker in the inflamed and the reference group: mean albumin, median CRP."""
    case, control = (pd.to_numeric(get_group(cohort, g)[other], errors="coerce")
                     for g in ("case", "control"))
    if other == "albumin":
        return f"albumin {case.mean():.1f} vs {control.mean():.1f} g/L"
    return f"CRP {case.median():.1f} vs {control.median():.1f} mg/L"


def smd(cohort, column):
    """Standardized mean difference of a column between the matched groups."""
    case, control = (get_group(cohort, g)[column].astype(float) for g in ("case", "control"))
    return (case.mean() - control.mean()) / np.sqrt((case.var() + control.var()) / 2)


if __name__ == "__main__":

    pd.set_option("display.width", 250, "display.max_columns", 30)
    rng = np.random.default_rng(SEED)

    h4h = load_preprocessed("h4h")
    luca = load_cohort("luca")
    fp_luca, boot_luca = bootstrap_fingerprint(luca, rng)

    # main peak of the lung cancer fingerprint, read with its sign
    i_peak = int(np.argmax(np.abs(fp_luca)))
    peak, sign = WN[i_peak], np.sign(fp_luca[i_peak])

    rows = []
    for marker, (name, other, adjust) in CONTRASTS.items():
        main = load_cohort(marker)
        main = main.assign(log_crp=log_crp(main))
        adjusted = matched_on_other(h4h, marker)

        unadjusted_amp = None
        for cohort, matched_on in ((main, "age, sex, BMI"),
                                   (adjusted, f"age, sex, BMI, {adjust.replace('_crp', ' CRP')}")):
            fp, boot = bootstrap_fingerprint(cohort, rng)
            amp, amp_boot = sign * fp[i_peak], sign * boot[:, i_peak]
            if unadjusted_amp is None:
                unadjusted_amp = (amp, amp_boot)
                share = "100%"
            else:
                rel_boot = amp_boot / unadjusted_amp[1]
                share = f"{amp / unadjusted_amp[0]:.0%} {interval(rel_boot, '.0%')}"
            r_prot, cos_prot = similarity(fp, fp_luca, PROTEIN)
            r_full, _ = similarity(fp, fp_luca, FULL)
            rows.append({
                "fingerprint": name, "matched on": matched_on,
                "pairs": int((cohort["group"] == "case").sum()),
                "max |SMD| age/sex/BMI": f"{max(abs(smd(cohort, c)) for c in H4H_COVARIATES):.2f}",
                "other marker (inflamed vs reference)": other_marker(cohort, other),
                "SMD other": f"{smd(cohort, adjust):+.2f}",
                "r 1000-1800 [95% CI]": with_ci(r_prot, similarity(boot, boot_luca, PROTEIN)[0]),
                "SC 1000-1800": f"{cos_prot:+.3f}",
                "r full [95% CI]": with_ci(r_full, similarity(boot, boot_luca, FULL)[0]),
                f"ΔA at {peak:.0f} [×1e-3]": f"{amp * 1e3:+.2f} {interval(amp_boot, scale=1e3)}",
                "% of main analysis": share,
            })

    print(f"## H4H contrasts matched with and without the other marker, compared with the "
          f"lung cancer fingerprint ({N_BOOT} bootstrap replicates)\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nSMD: standardized mean difference between the matched groups (for CRP on the "
          f"log scale); |SMD| < 0.1 counts as balanced. r, SC: Pearson correlation and cosine "
          f"similarity with the lung cancer fingerprint. ΔA: amplitude at {peak:.0f} cm-1, the "
          f"main peak of the lung cancer fingerprint, signed so that lung cancer is positive. "
          f"*: r lies outside its own interval, so the percentile interval is not reliable there.")
