"""
Does the post-surgical change resemble the H4H inflammation fingerprint (high - low
CRP), and does it track the change in CRP? The change of a patient is the post- minus
the pre-surgical spectrum. Prints, per surgery window:
  1. mean change vs the H4H fingerprint per band: Pearson r, cosine similarity and the
     size of the change in units of the H4H contrast (projection), with bootstrap CIs
  2. per patient, the projection of the own change onto the H4H fingerprint vs the
     change in log CRP (Spearman)
and writes surgery_change_vs_inflammation_<window>.pdf.

Run: python -m analysis.surgery_vs_inflammation
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from config import WAVENUMBERS, FIG_DIR, SEED, ACUTE_MAX, RESOLVED_MIN
from utils.utils import load_cohort, get_group, interval, with_ci
from utils.plotting_utils import draw_fingerprints
from utils.fingerprint_utils import (BANDS, WN, N_BOOT, spectra, bootstrap_fingerprint,
                                     similarity)

WINDOWS = ("acute",)                  # add "resolved" for the comparison window
AMIDE = (1500, 1700)                  # amide I and II, cm-1
SCORE_BAND = "1000 - 1800"            # band of the per-patient projection (part 2)
BANDS_ALL = {**BANDS, f"amide I/II ({AMIDE[0]} - {AMIDE[1]})": (WN >= AMIDE[0]) & (WN <= AMIDE[1])}
WINDOW_LABELS = {"acute": f"<= {ACUTE_MAX} days", "resolved": f">= {RESOLVED_MIN} days"}


def projection(a, b):
    """Projection of a onto b in units of b, row by row for stacks of replicates."""
    return (a * b).sum(-1) / (b * b).sum(-1)


def paired_change(surgery):
    """Post - pre spectrum of every patient (patients x wavenumbers) and the change in log CRP."""
    pre = get_group(surgery, "pre").set_index("patient_id").sort_index()
    post = get_group(surgery, "post").set_index("patient_id").loc[pre.index]
    change = post[WAVENUMBERS].to_numpy(float) - pre[WAVENUMBERS].to_numpy(float)
    log_crp = lambda df: np.log(pd.to_numeric(df["crp"], errors="coerce").clip(lower=0.1))
    return change, (log_crp(post) - log_crp(pre)).to_numpy()


def draw_change(window, n, mean_change, fp_crp, controls, r_full):
    """Mean post - pre change and the H4H CRP fingerprint, with r per window, as Figure 1."""
    # y range: at least that of Figure 1, larger if a fingerprint does not fit
    lim = max(0.005, np.ceil(1.15 * max(np.abs(mean_change).max(), np.abs(fp_crp).max()) * 1e3) / 1e3)
    fig, axt, _ = draw_fingerprints(
        [mean_change, fp_crp], WAVENUMBERS,
        labels=[f"L4L: after - before surgery, {window} window ({WINDOW_LABELS[window]}), "
                f"n = {n} patients", "H4H: high CRP - low CRP"],
        colors=["darkorange", "green"], controls=controls, corr="fixed", corr_pairs=[(0, 1)],
        ylims=(-lim, lim), figsize=(12, 3.4),
        title=f"Change after surgery vs. inflammation fingerprint: r = {r_full:+.2f} (full)",
        show=False)
    axt[0].axvspan(*AMIDE, color="green", alpha=0.06, lw=0, zorder=0)   # amide I/II region
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"surgery_change_vs_inflammation_{window}.pdf"),
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":

    pd.set_option("display.width", 250, "display.max_columns", 30)
    rng = np.random.default_rng(SEED)
    fp_crp, boot_crp = bootstrap_fingerprint(load_cohort("crp"), rng)

    for window in WINDOWS:
        surgery = load_cohort(f"surgery_{window}")
        change, d_log_crp = paired_change(surgery)
        n = len(change)
        mean_change = change.mean(axis=0)
        # bootstrap over patients: how often each patient is drawn, one row per replicate
        counts = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)
        boot_change = counts @ change / n

        ########## 1. mean change vs the H4H fingerprint ##########
        rows = []
        for band, mask in BANDS_ALL.items():
            r, cos = similarity(mean_change, fp_crp, mask)
            size = projection(mean_change[mask], fp_crp[mask])
            size_boot = projection(boot_change[:, mask], boot_crp[:, mask])
            rows.append({"band": band, "n wavenumbers": int(mask.sum()),
                         "r [95% CI]": with_ci(r, similarity(boot_change, boot_crp, mask)[0]),
                         "SC": f"{cos:+.3f}",
                         "size [× H4H contrast]": f"{size:+.2f} {interval(size_boot)}"})
        print(f"\n## {window} window: mean post - pre change of {n} patients vs the H4H "
              f"high - low CRP fingerprint ({N_BOOT} bootstrap replicates)\n")
        print(pd.DataFrame(rows).to_string(index=False))

        ########## 2. per-patient change vs change in log CRP ##########
        mask = BANDS_ALL[SCORE_BAND]
        score = projection(change[:, mask], fp_crp[mask])
        valid = np.isfinite(d_log_crp)
        rho, p = spearmanr(score[valid], d_log_crp[valid])
        print(f"\n{window} window, per patient: projection of the own change onto the H4H "
              f"fingerprint ({SCORE_BAND} cm-1) vs change in log CRP")
        print(f"  n = {valid.sum()} with CRP at both visits | projection median "
              f"{np.median(score[valid]):+.2f} (IQR {np.percentile(score[valid], 25):+.2f} to "
              f"{np.percentile(score[valid], 75):+.2f}) | change in log CRP median "
              f"{np.median(d_log_crp[valid]):+.2f}")
        print(f"  Spearman rho = {rho:+.2f}, p = {p:.1e}")

        ########## figure ##########
        draw_change(window, n, mean_change, fp_crp, spectra(surgery, "control"),
                    similarity(mean_change, fp_crp, BANDS["full (silent region cut)"])[0])
        print(f"  figure written to {FIG_DIR}/surgery_change_vs_inflammation_{window}.pdf")

    print("\nr, SC: Pearson correlation and cosine similarity of the mean change with the H4H "
          "fingerprint; size: projection onto it, 1 = as large as the H4H high - low CRP "
          "contrast. *: r lies outside its own interval, so the percentile interval is not "
          "reliable there.")
