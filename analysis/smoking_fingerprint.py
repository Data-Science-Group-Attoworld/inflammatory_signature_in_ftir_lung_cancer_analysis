"""
The differential fingerprint of smoking, compared with the H4H inflammation (CRP)
fingerprint and the lung cancer fingerprint.

Smoking fingerprint: L4L healthy participants, ever-smokers (active and ex-smokers)
minus non-smokers, matched 1:1 on age, sex and BMI as in the main analysis (the smaller
group is matched to the larger one). Prints Pearson r and cosine similarity per band
with bootstrap CIs and the amplitude at the main lung cancer peak, and writes
smoking_fingerprint.pdf.

Run: python -m analysis.smoking_fingerprint
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import WAVENUMBERS, FIG_DIR, SEED, L4L_COVARIATES
from utils.utils import load_preprocessed, load_cohort, quiet, interval, with_ci
from utils.cohort_utils import case_control_frame, match
from utils.plotting_utils import draw_fingerprints
from utils.fingerprint_utils import (BANDS, WN, N_BOOT, spectra,
                                     bootstrap_fingerprint, similarity)

# L4L smoking status: active and ex-smokers are combined into ever-smokers
NON_SMOKER = "Non-smoker"
EVER_SMOKERS = ("Active smoker", "Ex-smoker")


if __name__ == "__main__":

    pd.set_option("display.width", 250, "display.max_columns", 30)
    rng = np.random.default_rng(SEED)

    # reference fingerprints first, in the order of the main analysis
    luca = load_cohort("luca")
    fp_luca, boot_luca = bootstrap_fingerprint(luca, rng)
    fp_crp, boot_crp = bootstrap_fingerprint(load_cohort("crp"), rng)

    l4l = load_preprocessed("l4l")
    healthy = l4l[l4l["patient_category"] == "Healthy"]
    status = healthy["smoking_status"]
    print("smoking status, L4L healthy participants:", status.value_counts(dropna=False).to_dict())
    print("smoking status, therapy-naive patients:  ",
          l4l.loc[l4l["naive_baseline"], "smoking_status"].value_counts(dropna=False).to_dict())
    missing = [s for s in (NON_SMOKER, *EVER_SMOKERS) if s not in set(status.dropna())]
    if missing:
        raise ValueError(f"{missing} not among the L4L smoking status labels printed above; "
                         f"set NON_SMOKER and EVER_SMOKERS accordingly")

    # ever-smokers minus non-smokers, the smaller group matched to the larger one
    ever, never = healthy[status.isin(EVER_SMOKERS)], healthy[status == NON_SMOKER]
    if len(ever) <= len(never):
        frame, sign = case_control_frame(ever, never), 1
    else:
        frame, sign = case_control_frame(never, ever), -1
    cohort, balance = quiet(match, frame, L4L_COVARIATES, label="smoking")
    fp_smoke, boot_smoke = bootstrap_fingerprint(cohort, rng)
    fp_smoke, boot_smoke = sign * fp_smoke, sign * boot_smoke

    pairs = int((cohort["group"] == "case").sum())
    composition = ", ".join(f"{(status == s).sum()} {s.lower()}s" for s in EVER_SMOKERS)
    print(f"\nsmoking fingerprint: {pairs} matched pairs of {len(ever)} ever-smokers "
          f"({composition}) and {len(never)} non-smokers, max |SMD| after matching "
          f"{balance['smd_after'].abs().max():.2f}")

    # amplitude at the main peak of the lung cancer fingerprint
    i_peak = int(np.argmax(np.abs(fp_luca)))
    peak = WN[i_peak]
    share = fp_smoke[i_peak] / fp_luca[i_peak]
    share_boot = boot_smoke[:, i_peak] / boot_luca[:, i_peak]

    rows = []
    for ref_name, fp_ref, boot_ref in (("lung cancer", fp_luca, boot_luca),
                                       ("H4H high - low CRP", fp_crp, boot_crp)):
        for band, mask in BANDS.items():
            estimates = similarity(fp_smoke, fp_ref, mask)
            replicates = similarity(boot_smoke, boot_ref, mask)
            rows.append({"smoking vs": ref_name, "band": band,
                         "r [95% CI]": with_ci(estimates[0], replicates[0]),
                         "SC [95% CI]": with_ci(estimates[1], replicates[1])})
    print(f"\n## Smoking fingerprint (ever-smokers - non-smokers, L4L healthy) vs the reference "
          f"fingerprints ({N_BOOT} bootstrap replicates)\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\namplitude at {peak:.0f} cm-1 (main peak of the lung cancer fingerprint): smoking "
          f"{fp_smoke[i_peak] * 1e3:+.2f} ×1e-3, lung cancer {fp_luca[i_peak] * 1e3:+.2f} ×1e-3; "
          f"smoking = {share:.0%} {interval(share_boot, '.0%')} of lung cancer")
    print("r, SC: Pearson correlation and cosine similarity. *: estimate outside its own "
          "interval, so the percentile interval is not reliable there.")

    ########## figure ##########
    # one panel as in Figure 1: 12 x 3 in, same margins, labels and grey band (SD of the
    # matched L4L controls of the lung cancer fingerprint); smoking drawn last, on top.
    # r of smoking vs lung cancer in red, vs CRP in green.
    fig = plt.figure(figsize=(12, 3))
    fig.subplots_adjust(bottom=0.17)       # room for the wavenumber label
    draw_fingerprints([fp_luca, fp_crp, fp_smoke], WAVENUMBERS,
                      labels=["L4L: lung cancer (stages pooled, therapy naive) - healthy controls",
                              "H4H: high CRP - low CRP",
                              f"L4L healthy: active and ex-smokers - non-smokers (n = {pairs})"],
                      colors=["red", "green", "saddlebrown"],
                      controls=spectra(luca, "control"), corr="fixed",
                      corr_pairs=[(2, 0), (2, 1)],
                      title="Differential fingerprints: Smoking, lung cancer & CRP", fig=fig)
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "smoking_fingerprint.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure written to {FIG_DIR}/smoking_fingerprint.pdf")