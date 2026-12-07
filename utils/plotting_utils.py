"""
All figure functions used by the analysis scripts.
Every function saves to fig_dir/fig_name when fig_name is given (fig_dir defaults to
FIG_DIR, output/individual_figures) and returns the figure handles when show=False.

Every function also takes fig: a matplotlib (sub)figure to draw into, used to
assemble the manuscript figures. The panel is then neither saved nor shown, and
the handles are returned. gridspec_kw (e.g. left, right) sets the margins of a
panel within its (sub)figure, so that panels can be aligned with each other.
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from scipy.stats import spearmanr, theilslopes, wilcoxon

from config import FIG_DIR

SPLIT1, SPLIT2 = (1000, 1800), (2800, 3000)   # the two regions of the broken axis

# font sizes of all figures
FS_TITLE = 16        # titles and panel letters
FS_LABEL = 14        # axis and colour bar labels
FS_LEGEND = 10       # legends
FS_STATS = 9         # statistics written into a panel (r, n, median, p), bold


def _figure(fig, figsize):
    """The (sub)figure to draw into, and whether the function created it itself."""
    return (plt.figure(figsize=figsize), True) if fig is None else (fig, False)


def _save(fig_dir, fig_name, show, handles):
    if fig_name != "":
        os.makedirs(fig_dir, exist_ok=True)
        plt.savefig(os.path.join(fig_dir, fig_name), bbox_inches="tight")
    if show:
        plt.show()
    else:
        return handles


def _broken_axes(axt, ylims, ylabel, xtick_step):
    """Shared styling of the two halves of the broken wavenumber axis."""
    axt[0].set_xlim(SPLIT1)
    axt[1].set_xlim(SPLIT2)
    for ax in axt:
        ax.set_ylim(ylims)
        ax.grid(True, which="major", axis="y", zorder=1)
    axt[0].spines['right'].set_visible(False)
    axt[1].spines['left'].set_visible(False)
    axt[0].yaxis.tick_left()
    axt[1].tick_params(axis="y", left=False, right=False, labelleft=False)
    axt[0].set_xticks(np.arange(SPLIT1[0], SPLIT1[1] + 1, xtick_step))
    axt[1].set_xticks(np.arange(SPLIT2[0], SPLIT2[1] + 1, xtick_step))
    axt[0].set_ylabel(ylabel, fontsize=FS_LABEL)


def _break_markers(rows):
    """Diagonal marks indicating the cut-out silent region."""
    d = .015
    for row, scale in rows:
        dd = d / scale
        kw = dict(transform=row[0].transAxes, color='k', clip_on=False)
        row[0].plot((1 - d * (20 / 80), 1 + d * (20 / 80)), (-dd, +dd), linewidth=1, **kw)
        row[0].plot((1 - d * (20 / 80), 1 + d * (20 / 80)), (1 - dd, 1 + dd), linewidth=1, **kw)
        kw.update(transform=row[1].transAxes)
        row[1].plot((-d, d), (-dd, +dd), linewidth=1, **kw)
        row[1].plot((-d, d), (1 - dd, 1 + dd), linewidth=1, **kw)


def safe_corr(x, y):
    """Pearson correlation, NaN if fewer than two finite points or no variance."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return np.nan
    return np.corrcoef(x[m], y[m])[0, 1]


def sliding_corr(a, b, x, frame_size):
    """
    Pearson correlation of a and b in a window of frame_size consecutive points,
    stored at the window centre. No window spans a gap in x (a cut silent region);
    points within frame_size / 2 of an end or a gap stay NaN. On the complete
    spectrum, the correlation is therefore defined over the whole displayed range.
    """
    a, b, x = (np.asarray(v, dtype=float) for v in (a, b, x))
    corr = np.full(len(x), np.nan)
    step = np.abs(np.diff(x))
    gaps = np.where(step > 1.5 * np.median(step))[0] + 1
    for idx in np.split(np.arange(len(x)), gaps):
        for start in range(len(idx) - frame_size + 1):
            window = idx[start:start + frame_size]
            corr[window[frame_size // 2]] = safe_corr(a[window], b[window])
    return corr


def draw_fingerprints(fingerprints, features, labels, colors, controls=None,
                      control_c="grey", corr=None, corr_pairs=((0, 1),),
                      n_windows=(5, 1), frame_size=50, frame_example=1116,
                      title="", ylims=(-0.005, 0.005), ylabel="Δ Absorbance",
                      ylabel_corr="local\ncorrelation", xtick_step=100, hspace=0.45,
                      figsize=(12, 4), gridspec_kw=None, fig=None, fig_dir=FIG_DIR,
                      fig_name="", show=True):
    """
    Differential fingerprints on the broken wavenumber axis. The axis always shows
    SPLIT1 and SPLIT2; fingerprints may extend beyond (complete spectrum), which is
    then used only by the sliding correlation.

    controls   : control spectra; their SD per wavenumber is drawn as a grey band
    corr       : None      -> fingerprints only
                 "fixed"   -> Pearson r per equal-width window, n_windows per region
                 "sliding" -> local Pearson correlation subpanel, frame_size points
                              per window
    corr_pairs : fingerprint index pairs to correlate, e.g. ((0, 1), (0, 2)). With
                 more than one pair, each r is drawn in the colour of the pair's
                 second fingerprint.
    frame_example : wavenumber at which one sliding window is shaded for scale
                    (None: off)
    """
    x = np.asarray(features, dtype=float)
    fps = [np.asarray(fp, dtype=float) for fp in fingerprints]
    pair_colors = ["black"] if len(corr_pairs) == 1 else [colors[j] for _, j in corr_pairs]
    widths = [SPLIT1[1] - SPLIT1[0], SPLIT2[1] - SPLIT2[0]]

    fig, own = _figure(fig, figsize)
    gridspec_kw = {"wspace": 0.15, "hspace": hspace, **(gridspec_kw or {})}
    if corr == "sliding":
        axt, axb = fig.subplots(2, 2, width_ratios=widths, height_ratios=[1, 0.4],
                                gridspec_kw=gridspec_kw)
    else:
        axt = fig.subplots(1, 2, width_ratios=widths, gridspec_kw=gridspec_kw)
        axb = None

    # ---------------------------------------------------------- fingerprint panel
    _broken_axes(axt, ylims, ylabel, xtick_step)
    for ax in axt:
        ax.axhline(0, color='black', linestyle='--', linewidth=1, zorder=1)
        for fp, label, color in zip(fps, labels, colors):
            ax.plot(x, fp, color=color, lw=2, zorder=2, label=label)
        if controls is not None:
            std = np.asarray(controls.std(), dtype=float)
            ax.fill_between(x, -std, std, color=control_c, alpha=0.2, zorder=1)

    axt[0].legend(loc="lower left", ncol=1, frameon=True, fontsize=FS_LEGEND)
    fig.text(0.5, 0.02 if axb is None else 0.05, 'Wavenumber [cm⁻¹]',
             ha='center', va='center', fontsize=FS_LABEL)
    fig.text(0.5, 0.95, title, ha='center', va='center', fontsize=FS_TITLE)

    # ------------------------------------------------------------- fixed windows
    if corr == "fixed":
        for ax, n in zip(axt, n_windows):
            lo, hi = ax.get_xlim()
            region = np.where((x >= lo) & (x <= hi))[0]
            for w_idx, window in enumerate(np.array_split(region, n)):
                start, end = x[window[0]], x[window[-1]]
                if w_idx > 0:
                    ax.axvline(start, color='grey', linestyle=':', linewidth=0.8, zorder=1)
                for k, ((i, j), color) in enumerate(zip(corr_pairs, pair_colors)):
                    r = safe_corr(fps[i][window], fps[j][window])
                    ax.text((start + end) / 2, 0.97 - 0.08 * k,
                            f"r={r:+.2f}" if np.isfinite(r) else "r=n/a",
                            color=color, transform=ax.get_xaxis_transform(),
                            ha='center', va='top', fontsize=FS_STATS, fontweight='bold',
                            clip_on=True, zorder=3,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none',
                                      alpha=0.7))

    # ---------------------------------------------------------- sliding subpanel
    if corr == "sliding":
        local = [sliding_corr(fps[i], fps[j], x, frame_size) for i, j in corr_pairs]
        for ax, region in zip(axb, (SPLIT1, SPLIT2)):
            ax.set_xlim(region)
            ax.set_ylim(-1.2, 1.2)
            ax.set_xticks([])
            for level, alpha in [(0, 1.0), (1, 0.25), (-1, 0.25)]:
                ax.axhline(level, linestyle='dashed', color='gray', alpha=alpha)
            for c, color in zip(local, pair_colors):
                ax.plot(x, c, color=color, lw=1.5)
        axb[0].set_ylabel(ylabel_corr, fontsize=FS_LABEL)
        axb[0].spines['right'].set_visible(False)
        axb[1].spines['left'].set_visible(False)
        axb[1].set_yticks([])

        # one window shaded for scale, its centre marked in the subpanel
        if frame_example is not None:
            start = int(np.argmin(np.abs(x - frame_example)))
            window = x[start:start + frame_size]
            axt[0].axvspan(window.min(), window.max(), alpha=0.35, color='lightgray')
            axb[0].axvline(x[start + frame_size // 2], color='lightgray', lw=2)

    _break_markers([(axt, 1.0)] + ([(axb, 0.4)] if axb is not None else []))
    handles = (fig, axt, axb)
    return _save(fig_dir, fig_name, show, handles) if own else handles


def draw_local_correlation(pairs, features, labels, colors, linestyles=None,
                           frame_size=50, title="", ylabel="Pearson\ncorrelation",
                           xtick_step=100, figsize=(12, 2), fig=None,
                           fig_dir=FIG_DIR, fig_name="", show=True):
    """
    Local Pearson correlation of fingerprint pairs (sliding_corr, frame_size points per
    window) on the broken wavenumber axis, one curve per pair.

    pairs : list of (fingerprint_a, fingerprint_b), both on features
    """
    x = np.asarray(features, dtype=float)
    linestyles = linestyles or ["-"] * len(pairs)
    local = [sliding_corr(a, b, x, frame_size) for a, b in pairs]

    fig, own = _figure(fig, figsize)
    axt = fig.subplots(1, 2, width_ratios=[SPLIT1[1] - SPLIT1[0], SPLIT2[1] - SPLIT2[0]],
                       gridspec_kw=dict(wspace=0.15, bottom=0.27, top=0.75))
    _broken_axes(axt, (-1.2, 1.2), ylabel, xtick_step)
    for ax in axt:
        for level, alpha in [(0, 1.0), (1, 0.25), (-1, 0.25)]:
            ax.axhline(level, linestyle='dashed', color='gray', alpha=alpha)
        for c, label, color, ls in zip(local, labels, colors, linestyles):
            ax.plot(x, c, color=color, ls=ls, lw=1.5, label=label)
    axt[0].set_yticks([-1, 0, 1])

    axt[0].legend(loc="lower left", ncol=1, frameon=True, fontsize=FS_LEGEND)
    fig.text(0.5, 0.04, 'Wavenumber [cm⁻¹]', ha='center', va='center', fontsize=FS_LABEL)
    fig.text(0.5, 0.855, title, ha='center', va='center', fontsize=FS_TITLE)

    _break_markers([(axt, 1.0)])
    handles = (fig, axt)
    return _save(fig_dir, fig_name, show, handles) if own else handles


def draw_crp_boxplots(groups, ylabel="CRP [mg/L]", colors=("red", "green"),
                      tick_labels=("before", "after"), seed=0, show_points=True,
                      crp_ticks=(1, 3, 10, 30, 100), figsize=(3, 4), gridspec_kw=None,
                      fig=None, fig_dir=FIG_DIR, fig_name="", show=True):
    """
    Paired CRP before and after surgery, one panel per time window. The box plots and
    the Wilcoxon signed-rank test use log(CRP); the axis is labelled in mg/L.

    groups : list of (label, before, after) with paired log(CRP) values
    """
    fig, own = _figure(fig, figsize)
    axes = np.atleast_1d(fig.subplots(1, len(groups), sharey=True, gridspec_kw=gridspec_kw))

    for ax, (name, before, after) in zip(axes, groups):
        bp = ax.boxplot([before, after], tick_labels=list(tick_labels),
                        widths=0.55, patch_artist=True, showfliers=False)
        for box, c in zip(bp["boxes"], colors):
            box.set(facecolor=c, alpha=0.35, edgecolor=c, lw=1.5)
        for part in ("whiskers", "caps", "medians"):
            for x in bp[part]:
                x.set(color="black", lw=1.2)
        if show_points:
            for i, vals in enumerate([before, after], 1):
                ax.scatter(np.random.default_rng(seed).normal(i, 0.06, len(vals)), vals,
                           s=10, color="black", alpha=0.4, zorder=3)
        p = wilcoxon(np.asarray(after) - np.asarray(before)).pvalue
        ax.text(0.5, 1.02, f"p = {p:.1e}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=FS_STATS, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

    # log(CRP) on the axis, labelled in mg/L
    axes[0].set_yticks(np.log(crp_ticks), [f"{t:g}" for t in crp_ticks])
    axes[0].set_ylabel(ylabel, fontsize=FS_LABEL)
    if not own:
        return fig, axes
    plt.tight_layout()
    return _save(fig_dir, fig_name, show, (fig, axes))


def draw_risk_vs_crp(dcrp, drisk, days, partial_rho=None,
                     title="Displacement tracks systemic inflammation",
                     xlabel="Δ log(CRP) (after − before)",
                     ylabel="Δ risk score (after − before)",
                     cbar_label="Days since surgery",
                     color_range=(0.30, 1.0), point_size=55,
                     figsize=(7, 5), gridspec_kw=None, fig=None, fig_dir=FIG_DIR,
                     fig_name="", show=True):
    """Change in model risk score against change in log(CRP), coloured by sampling delay."""
    x = np.asarray(dcrp, dtype=float)
    y = np.asarray(drisk, dtype=float)
    d = np.clip(np.asarray(days, dtype=float), 1, None)   # log colour scale: day 0 -> 1

    fig, own = _figure(fig, figsize)
    ax = fig.subplots(gridspec_kw=gridspec_kw)
    ax.axhline(0, color='black', linestyle='--', linewidth=1, zorder=1)
    ax.axvline(0, color='black', linestyle='--', linewidth=1, zorder=1)
    ax.grid(True, which="major", axis="both", zorder=1)

    cmap = ListedColormap(plt.cm.Reds(np.linspace(*color_range, 256)))
    sc = ax.scatter(x, y, c=d, cmap=cmap, norm=LogNorm(vmin=d.min(), vmax=d.max()),
                    s=point_size, lw=0.6, edgecolor='white', zorder=3)

    sl, ic, *_ = theilslopes(y, x)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, ic + sl * xs, color='grey', lw=1.5, zorder=2)

    rho, p = spearmanr(x, y)
    txt = f"$r_s$ = {rho:+.2f}, p = {p:.1e}"
    if partial_rho is not None:
        txt += f"\npartial $r_s$ = {partial_rho:+.2f}  (days, baseline risk)"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha='left', va='top',
            fontsize=FS_STATS, fontweight='bold', zorder=4,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.7))

    ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE, pad=10)

    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03, aspect=26)
    cb.set_label(cbar_label, fontsize=FS_LABEL)

    if not own:
        return fig, ax
    plt.tight_layout()
    return _save(fig_dir, fig_name, show, (fig, ax))


def draw_risk_windows(groups, ylabel="Model risk score", colors=("red", "green"),
                      show_violins=False,            # False -> lines only, True -> + violins
                      line_alpha=0.35, violin_width=0.7,
                      figsize=(7, 4.5), gridspec_kw=None, fig=None, fig_dir=FIG_DIR,
                      fig_name="", show=True):
    """
    Paired model risk scores before and after surgery, one panel per time window.

    groups : list of (label, DataFrame) with columns risk_pre, risk_post, delta
    """
    fig, own = _figure(fig, figsize)
    axes = np.atleast_1d(fig.subplots(1, len(groups), sharey=True, gridspec_kw=gridspec_kw))

    for ax, (name, g), col in zip(axes, groups, colors):
        before, after = g.risk_pre.to_numpy(float), g.risk_post.to_numpy(float)

        if show_violins:
            vp = ax.violinplot([before, after], positions=[0, 1],
                               widths=violin_width, showextrema=False)
            for body in vp["bodies"]:
                body.set(facecolor=col, edgecolor=col, alpha=0.20, lw=1.2, zorder=2)

        for x0, x1 in zip(before, after):
            ax.plot([0, 1], [x0, x1], '-', lw=1.0, color=col,
                    alpha=line_alpha, zorder=3)
        ax.plot([0, 1], [np.median(before), np.median(after)], '-o',
                lw=2.4, ms=6, color=col, zorder=5)

        ax.text(0.5, 0.02,
                f"n = {len(g)}   median $\\Delta$ = {g.delta.median():+.2f}\n"
                f"p = {wilcoxon(g.delta).pvalue:.1e}",
                transform=ax.transAxes, ha='center', va='bottom',
                fontsize=FS_STATS, fontweight='bold', zorder=6,
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.7))

        ax.set_title(name, fontsize=FS_TITLE, pad=10)
        ax.set_xticks([0, 1], ["before", "after"])
        ax.set_xlim(-0.35, 1.35)
        ax.grid(True, which="major", axis="y", zorder=1)

    axes[0].set_ylabel(ylabel, fontsize=FS_LABEL)

    if not own:
        return fig, axes
    plt.tight_layout()
    return _save(fig_dir, fig_name, show, (fig, axes))