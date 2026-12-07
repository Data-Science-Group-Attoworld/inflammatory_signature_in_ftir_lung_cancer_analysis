"""
Single panels of Figures 1 and 3, from the pre-built cohorts, in output/individual_figures/:

  fig1_luca_crp_albumin.pdf   lung cancer, high - low CRP and low - high albumin, with the
                              sliding-window correlation
  fig1a_luca_crp.pdf          lung cancer and high - low CRP
  fig1b_luca_albumin.pdf      lung cancer and low - high albumin
  fig3a_surgery_acute.pdf     before / after surgery - matched controls, <= 30 days
  fig3b_surgery_resolved.pdf  before / after surgery - matched controls, >= 90 days
  fig3ab_crp_boxplots.pdf     paired CRP before / after surgery (log scale), both windows

Figure 1 uses WAVENUMBERS_FULL, so that the sliding window covers the whole displayed
range; Figure 3 uses WAVENUMBERS, as all analyses. Panels c and d of Figure 3 are
written by analysis/survival_model.py. Also prints the median CRP before and after
surgery, with the Wilcoxon signed-rank test of log(CRP), for the text.

Run: python -m data_plotting.individual_figures
"""

import numpy as np
from scipy.stats import wilcoxon

from config import WAVENUMBERS, WAVENUMBERS_FULL, FIG_DIR
from utils.utils import load_cohort, get_group, paired_log_crp
from utils.plotting_utils import draw_fingerprints, draw_crp_boxplots
from utils.fingerprint_utils import spectra, fingerprint

if __name__ == "__main__":

    ########## Figure 1: lung cancer and the inflammation contrasts ##########

    luca, crp, albumin = (load_cohort(name) for name in ("luca", "crp", "albumin"))

    crp_high, crp_low = (get_group(crp, g)["crp"].median() for g in ("case", "control"))
    alb_low, alb_high = (get_group(albumin, g)["albumin"].mean() for g in ("case", "control"))
    label_luca = "L4L: lung cancer (stages pooled, therapy-naive) − healthy controls"
    label_crp = (f"H4H: high CRP (median {crp_high:.1f} mg/L) − "
                 f"low CRP (median {crp_low:.1f} mg/L)")
    label_albumin = (f"H4H: low albumin (mean {alb_low:.1f} g/L) − "
                     f"high albumin (mean {alb_high:.1f} g/L)")

    # complete spectrum, so the sliding window covers the whole displayed range
    wn = WAVENUMBERS_FULL
    fp_luca, fp_crp, fp_albumin = (fingerprint(c, "case", wn) for c in (luca, crp, albumin))
    controls = spectra(luca, "control", wn)

    draw_fingerprints([fp_luca, fp_crp, fp_albumin], wn,
                      labels=[label_luca, label_crp, label_albumin],
                      colors=["red", "green", "purple"], controls=controls,
                      corr="sliding", corr_pairs=[(0, 1), (0, 2), (1, 2)], figsize=(12, 5),
                      fig_dir=FIG_DIR, fig_name="fig1_luca_crp_albumin.pdf", show=False)

    draw_fingerprints([fp_luca, fp_crp], wn, labels=[label_luca, label_crp],
                      colors=["red", "green"], controls=controls,
                      corr="fixed", corr_pairs=[(0, 1)], figsize=(12, 3),
                      fig_dir=FIG_DIR, fig_name="fig1a_luca_crp.pdf", show=False)

    draw_fingerprints([fp_luca, fp_albumin], wn, labels=[label_luca, label_albumin],
                      colors=["red", "purple"], controls=controls,
                      corr="fixed", corr_pairs=[(0, 1)], figsize=(12, 3),
                      fig_dir=FIG_DIR, fig_name="fig1b_luca_albumin.pdf", show=False)

    ########## Figure 3 a, b: before and after surgery ##########

    boxplots = []
    for letter, window in [("a", "acute"), ("b", "resolved")]:
        surgery = load_cohort(f"surgery_{window}")
        draw_fingerprints([fingerprint(surgery, "pre"), fingerprint(surgery, "post")],
                          WAVENUMBERS,
                          labels=["before surgery (therapy-naive)", "after surgery"],
                          colors=["red", "green"],
                          controls=spectra(surgery, "control"), corr="fixed", figsize=(12, 3),
                          fig_dir=FIG_DIR, fig_name=f"fig3{letter}_surgery_{window}.pdf",
                          show=False)

        # paired CRP of the patients with CRP at both visits: medians in mg/L, test on log(CRP)
        log_crp = paired_log_crp(surgery)
        boxplots.append((window, log_crp["pre"], log_crp["post"]))
        crp_mg = np.exp(log_crp)
        p = wilcoxon(log_crp["post"] - log_crp["pre"]).pvalue
        print(f"surgery {window}: {len(log_crp)} patients with CRP at both visits, median CRP "
              f"{crp_mg['pre'].median():.1f} -> {crp_mg['post'].median():.1f} mg/L, "
              f"Wilcoxon p = {p:.1e}")

    draw_crp_boxplots(boxplots, fig_dir=FIG_DIR, fig_name="fig3ab_crp_boxplots.pdf", show=False)

    print(f"\nFigures written to {FIG_DIR}/")