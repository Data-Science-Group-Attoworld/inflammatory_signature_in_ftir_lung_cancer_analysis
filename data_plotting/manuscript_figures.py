"""
Manuscript figures, one PDF each, in output/manuscript_figures/:

  figure1.pdf    a) lung cancer & CRP, b) lung cancer & albumin, c) local correlation
  figure2.pdf    lung cancer by patient CRP: a) fingerprints, b) fingerprint size
  figure3.pdf    a), b) before and after surgery with log(CRP) box plots, c) change in
                 risk score vs change in log(CRP), d) paired risk scores per window
  figureS1.pdf   CRP and albumin fingerprints, matched without and with the other marker

Needs the pre-built cohorts and data_processed/risk_scores.csv (analysis/survival_model.py).
Each panel is drawn into its own subfigure; all sizes are in inches.

Run: python -m data_plotting.manuscript_figures
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

from config import (WAVENUMBERS, WAVENUMBERS_FULL, DATA_DIR, MANUSCRIPT_FIG_DIR, SEED,
                    ACUTE_MAX, RESOLVED_MIN)
from utils.utils import load_preprocessed, load_cohort, get_group, paired_log_crp
from utils.plotting_utils import (draw_fingerprints, draw_local_correlation, draw_crp_boxplots,
                                  draw_risk_vs_crp, draw_risk_windows, FS_TITLE, FS_LABEL,
                                  FS_LEGEND)
from utils.fingerprint_utils import spectra, fingerprint
from analysis.fingerprints_vs_crp import STRATA, crp_groups, se_interval
from analysis.crp_albumin_cross_matching import CONTRASTS, matched_on_other

WIDTH = 12                  # figure width
GAP = 0.4                   # vertical space between two rows of panels
LEFT, RIGHT = 1.0, 11.7     # left edge of the left panels, right edge of the right panels
LABEL_LUCA = "L4L: lung cancer (stages pooled, therapy naive) - healthy controls"

# Figure 2: panel b (fingerprint size) is SIZE_W wide, panel a takes the rest
SIZE_W = 3.6
MARGINS_2 = dict(top=0.85, bottom=0.17)     # same vertical margins in both panels
YLIM_2 = 0.008                              # y range of panel a, +- YLIM_2
CRP_COLORS = [plt.cm.Reds(v) for v in np.linspace(0.4, 0.95, len(STRATA))]   # light to dark red

# Figure 3: the log(CRP) box plots are BOX_W wide, next to the fingerprints
BOX_W = 1.6

# Figure S1: H4H fingerprints matched without / with the other marker
S1_COLORS = {"crp": ("green", "limegreen"), "albumin": ("purple", "mediumorchid")}


def panel_letter(sub, letter, width, y, va="center"):
    """Bold panel letter 0.1 in from the left edge of a subfigure of the given width."""
    sub.text(0.1 / width, y, f"{letter})", fontsize=FS_TITLE, fontweight="bold", ha="left", va=va)


def save(fig, fig_name):
    os.makedirs(MANUSCRIPT_FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(MANUSCRIPT_FIG_DIR, fig_name), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {fig_name}")


########## Figure 1 ##########

def figure1():
    """Lung cancer and the inflammation contrasts, on the complete spectrum (sliding window)."""
    luca, crp, albumin = (load_cohort(name) for name in ("luca", "crp", "albumin"))
    wn = WAVENUMBERS_FULL
    fp_luca, fp_crp, fp_albumin = (fingerprint(c, "case", wn) for c in (luca, crp, albumin))
    controls = spectra(luca, "control", wn)

    crp_high, crp_low = (get_group(crp, g)["crp"].median() for g in ("case", "control"))
    alb_low, alb_high = (get_group(albumin, g)["albumin"].mean() for g in ("case", "control"))
    label_crp = (f"H4H: high CRP (median = {crp_high:.1f} mg/L) - "
                 f"low CRP (median = {crp_low:.1f} mg/L)")
    label_albumin = (f"H4H: low albumin (mean = {alb_low:.1f} g/L) - "
                     f"high albumin (mean = {alb_high:.1f} g/L)")

    fig = plt.figure(figsize=(WIDTH, 3 + GAP + 3 + GAP + 2))
    fig.subplots_adjust(bottom=0.17)       # room for the wavenumber label of every panel
    sub_a, _, sub_b, _, sub_c = fig.subfigures(5, 1, height_ratios=[3, GAP, 3, GAP, 2])

    for sub, letter, fp, label, color, title in [
            (sub_a, "a", fp_crp, label_crp, "green", "Lung cancer & CRP"),
            (sub_b, "b", fp_albumin, label_albumin, "purple", "Lung cancer & albumin")]:
        draw_fingerprints([fp_luca, fp], wn, labels=[LABEL_LUCA, label], colors=["red", color],
                          controls=controls, corr="fixed", corr_pairs=[(0, 1)],
                          title=f"Differential fingerprints: {title}", fig=sub)
        panel_letter(sub, letter, WIDTH, 0.95)

    draw_local_correlation([(fp_luca, fp_crp), (fp_luca, fp_albumin), (fp_crp, fp_albumin)], wn,
                           labels=["lung cancer vs. CRP", "lung cancer vs. albumin",
                                   "CRP vs. albumin"],
                           colors=["green", "purple", "orange"], linestyles=["-", "-", "--"],
                           title="Local correlation", fig=sub_c)
    panel_letter(sub_c, "c", WIDTH, 0.855)
    save(fig, "figure1.pdf")


########## Figure 2 ##########

def draw_size_vs_crp(sub, ref, groups, gridspec_kw):
    """Panel b: fingerprint size of every CRP group against its median CRP."""
    ax = sub.subplots(gridspec_kw=gridspec_kw)
    # all patients: dashed line, 95% CI shaded
    lo, hi = se_interval(ref["area"], ref["area_boot"])
    ax.axhspan(lo, hi, color="black", alpha=0.08, lw=0, zorder=1)
    ax.axhline(ref["area"], color="black", ls="--", lw=1.2, zorder=2,
               label="all patients with CRP")
    for _, bound, _ in STRATA[1:]:
        ax.axvline(bound, color="grey", ls=":", lw=0.8, zorder=1)

    x = np.array([g["crp_patients"] for g in groups])
    ax.plot(x, [g["area"] for g in groups], color="grey", lw=1, zorder=2)
    for g, color in zip(groups, CRP_COLORS):
        lo, hi = se_interval(g["area"], g["area_boot"])
        ax.errorbar(g["crp_patients"], g["area"], yerr=[[g["area"] - lo], [hi - g["area"]]],
                    fmt="o", ms=8, color=color, capsize=4, lw=2, zorder=3)

    ax.set_xscale("log")
    xlim = (x.min() / 1.5, x.max() * 1.5)
    ax.set_xlim(xlim)
    ticks = [t for t in (0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100) if xlim[0] <= t <= xlim[1]]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(0, None)
    ax.set_ylabel("Area under absolute\ndiff. fingerprint [cm⁻¹]", fontsize=FS_LABEL)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=FS_LEGEND, frameon=True)
    # x label and title placed as in draw_fingerprints, so both panels line up
    sub.text(0.5, 0.02, "CRP of the patients [mg/L]", ha="center", va="center",
             fontsize=FS_LABEL)
    sub.text(0.5, 0.95, "Fingerprint size", ha="center", va="center", fontsize=FS_TITLE)


def figure2():
    """Lung cancer fingerprint by patient CRP (analysis/fingerprints_vs_crp.py)."""
    # same seed as analysis/fingerprints_vs_crp.py, so the error bars are the same
    ref, groups = crp_groups(np.random.default_rng(SEED))

    largest = max(np.abs(g["fp"]).max() for g in [ref] + groups)
    if largest > YLIM_2:
        print(f"\nWARNING: a fingerprint reaches {largest:.4f}, beyond the y range of panel a "
              f"(+-{YLIM_2}); raise YLIM_2 to show it completely")

    fp_w = WIDTH - SIZE_W                  # width of panel a
    fig = plt.figure(figsize=(WIDTH, 3.6))
    sub_a, sub_b = fig.subfigures(1, 2, width_ratios=[fp_w, SIZE_W])

    _, axt, _ = draw_fingerprints(
        [ref["fp"]] + [g["fp"] for g in groups], WAVENUMBERS,
        labels=[f"all patients with CRP (n = {ref['pairs']})"]
               + [f"CRP {g['name'].replace('>=', '≥').replace('-', '–')} (n = {g['pairs']})"
                  for g in groups],
        colors=["black"] + CRP_COLORS, controls=spectra(ref["cohort"], "control"),
        ylims=(-YLIM_2, YLIM_2), title="Differential fingerprints: Lung cancer by patient CRP",
        gridspec_kw=dict(left=LEFT / fp_w, right=1 - 0.1 / fp_w, **MARGINS_2), fig=sub_a)
    axt[0].legend(loc="upper left", fontsize=FS_LEGEND, frameon=True)   # clear of the amide bands
    panel_letter(sub_a, "a", fp_w, 0.95)

    draw_size_vs_crp(sub_b, ref, groups, gridspec_kw=dict(
        left=LEFT / SIZE_W, right=(RIGHT - fp_w) / SIZE_W, **MARGINS_2))
    panel_letter(sub_b, "b", SIZE_W, 0.95)
    save(fig, "figure2.pdf")


########## Figure 3 ##########

def figure3():
    """Surgery (a, b) and the frozen survival model (c, d, from data_processed/risk_scores.csv)."""
    fig = plt.figure(figsize=(WIDTH, 3 + GAP + 3 + GAP + 4.5))
    fig.subplots_adjust(bottom=0.17)       # room for the wavenumber label of every panel
    row_a, _, row_b, _, row_cd = fig.subfigures(5, 1, height_ratios=[3, GAP, 3, GAP, 4.5])

    # a) and b): fingerprints before and after surgery, log(CRP) box plot on the right;
    # a and b are aligned with c on the left, the box plots with d on the right
    fp_w = WIDTH - BOX_W
    for row, letter, window, title in [
            (row_a, "a", "acute", f"(≤ {ACUTE_MAX} days after surgery)"),
            (row_b, "b", "resolved", f"(≥ {RESOLVED_MIN} days after surgery)")]:
        surgery = load_cohort(f"surgery_{window}")
        sub_fp, sub_box = row.subfigures(1, 2, width_ratios=[fp_w, BOX_W])

        draw_fingerprints([fingerprint(surgery, "pre"), fingerprint(surgery, "post")],
                          WAVENUMBERS, labels=["before surgery (therapy-naive)", "after surgery"],
                          colors=["red", "green"], controls=spectra(surgery, "control"),
                          corr="fixed", title=f"Differential fingerprints {title}",
                          gridspec_kw=dict(left=LEFT / fp_w, right=1 - 0.1 / fp_w), fig=sub_fp)
        panel_letter(sub_fp, letter, fp_w, 0.95)

        # paired log(CRP) of the patients with CRP at both visits; 0.4 in for the tick labels
        log_crp = paired_log_crp(surgery)
        _, (ax,) = draw_crp_boxplots([(window, log_crp["pre"], log_crp["post"])],
                                     gridspec_kw=dict(left=0.4 / BOX_W,
                                                      right=(RIGHT - fp_w) / BOX_W),
                                     fig=sub_box)
        ax.yaxis.set_label_position("right")

    # c) and d): risk scores of the frozen Cox model (analysis/survival_model.py)
    res = pd.read_csv(os.path.join(DATA_DIR, "risk_scores.csv"), index_col="patient_id")
    r = res.dropna(subset=["dcrp"])                      # CRP at both visits
    windows = [(f"Acute (≤ {ACUTE_MAX} days)", res[res["window"] == "acute"]),
               (f"Resolved (≥ {RESOLVED_MIN} days)", res[res["window"] == "resolved"])]

    half = WIDTH / 2
    sub_c, sub_d = row_cd.subfigures(1, 2)
    draw_risk_vs_crp(r.dcrp, r.delta, r.days, title="",
                     gridspec_kw=dict(left=LEFT / half), fig=sub_c)
    sub_c.suptitle("Survival risk scores vs. inflammation levels", fontsize=FS_TITLE)

    _, axes = draw_risk_windows(windows, show_violins=True,
                                gridspec_kw=dict(right=(RIGHT - half) / half), fig=sub_d)
    for ax, (name, _) in zip(axes, windows):
        ax.set_title("")
        ax.set_xlabel(name, fontsize=FS_LABEL)
    sub_d.suptitle("Risk scores, time resolved", fontsize=FS_TITLE)

    panel_letter(sub_c, "c", half, 0.98, va="top")
    panel_letter(sub_d, "d", half, 0.98, va="top")
    save(fig, "figure3.pdf")


########## Figure S1 ##########

def figure_s1():
    """CRP and albumin fingerprints, matched without and with the other marker
    (analysis/crp_albumin_cross_matching.py); sizes and labels as in Figure 1."""
    luca, h4h = load_cohort("luca"), load_preprocessed("h4h")
    fp_luca = fingerprint(luca, "case")

    fig = plt.figure(figsize=(WIDTH, 3 + GAP + 3))
    fig.subplots_adjust(bottom=0.17)       # room for the wavenumber label of every panel
    sub_a, _, sub_b = fig.subfigures(3, 1, height_ratios=[3, GAP, 3])

    for sub, letter, marker in [(sub_a, "a", "crp"), (sub_b, "b", "albumin")]:
        name, adjust = CONTRASTS[marker][0], CONTRASTS[marker][2].replace("_crp", " CRP")
        main, adjusted = load_cohort(marker), matched_on_other(h4h, marker)
        draw_fingerprints(
            [fp_luca, fingerprint(main, "case"), fingerprint(adjusted, "case")], WAVENUMBERS,
            # all matched on age, sex and BMI as in Figure 1; only the extra marker is named
            labels=[LABEL_LUCA,
                    f"H4H: {name} (n = {len(get_group(main, 'case'))})",
                    f"H4H: {name}, also matched on {adjust} "
                    f"(n = {len(get_group(adjusted, 'case'))})"],
            colors=["red", *S1_COLORS[marker]], controls=spectra(luca, "control"),
            corr="fixed", corr_pairs=[(0, 1), (0, 2)],
            title=f"Differential fingerprints: Lung cancer & "
                  f"{'CRP' if marker == 'crp' else 'albumin'}, matched without and with {adjust}",
            fig=sub)
        panel_letter(sub, letter, WIDTH, 0.95)
    save(fig, "figureS1.pdf")


if __name__ == "__main__":

    figure1()
    figure2()
    figure3()
    figure_s1()
    print(f"\nFigures written to {MANUSCRIPT_FIG_DIR}/")
