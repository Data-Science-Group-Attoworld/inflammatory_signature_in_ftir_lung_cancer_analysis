"""
Similarity of the Figure 1 fingerprints (lung cancer, high - low CRP, low - high
albumin): Pearson r and cosine similarity per band, with 95% bootstrap intervals over
the participants. Printed and written to output/tables/fingerprint_similarity.csv.

Run: python -m table_generation.fingerprint_similarity
"""

import os

import numpy as np
import pandas as pd

from config import TABLE_DIR, SEED
from utils.utils import load_cohort
from utils.fingerprint_utils import N_BOOT, BANDS, bootstrap_fingerprint, similarity

# fingerprint pairs compared in the Results, as (a, b, name)
COMPARISONS = [("crp", "luca", "high - low CRP vs lung cancer"),
               ("albumin", "luca", "low - high albumin vs lung cancer"),
               ("albumin", "crp", "low - high albumin vs high - low CRP")]


def ci(name, replicates):
    """
    95% percentile interval of the bootstrap replicates, as {name_lo, name_hi}. Noise
    pulls a similarity towards zero; the shift (median replicate - estimate) shows how
    much, and the interval is valid while the shift is small.
    """
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return {f"{name}_lo": lo, f"{name}_hi": hi}


def similarity_row(name, band, mask, estimates, replicates):
    """One table row from (r, cosine) estimates and their bootstrap replicates."""
    (r, cos), (r_boot, cos_boot) = estimates, replicates
    return {"comparison": name, "band": band, "n_wavenumbers": int(mask.sum()),
            "r": r, **ci("r", r_boot), "r_shift": np.median(r_boot) - r,
            "cosine": cos, **ci("cosine", cos_boot)}


def similarity_table(fp, boot):
    """
    Similarity of every pair in COMPARISONS, per band, and the difference of the CRP
    and the albumin similarity to lung cancer (both terms use the same lung cancer
    replicate, so its interval tests whether CRP agrees more closely than albumin).
    """
    rows = []
    for a, b, name in COMPARISONS:
        for band, mask in BANDS.items():
            rows.append(similarity_row(name, band, mask, similarity(fp[a], fp[b], mask),
                                       similarity(boot[a], boot[b], mask)))
    for band, mask in BANDS.items():
        diff = [np.subtract(*pair) for pair in zip(
            similarity(fp["crp"], fp["luca"], mask), similarity(fp["albumin"], fp["luca"], mask))]
        diff_boot = [np.subtract(*pair) for pair in zip(
            similarity(boot["crp"], boot["luca"], mask),
            similarity(boot["albumin"], boot["luca"], mask))]
        rows.append(similarity_row("difference: CRP - albumin, each vs lung cancer",
                                   band, mask, diff, diff_boot))
    return pd.DataFrame(rows)


def print_similarity(table):
    """The similarity table, one block per comparison."""
    fmt = lambda v: f"{v:+.3f}"
    interval = lambda row, m: f"[{fmt(row[m + '_lo'])}, {fmt(row[m + '_hi'])}]"
    print(f"\nSimilarity of the fingerprints, 95% percentile intervals "
          f"from {N_BOOT} bootstrap replicates over the participants")
    for name, block in table.groupby("comparison", sort=False):
        print(f"\n{name}")
        print(f"{'band':<26}{'n':>5}{'r':>9}{'95% CI':>19}{'shift':>9}"
              f"{'cosine':>9}{'95% CI':>19}")
        for _, row in block.iterrows():
            print(f"{row['band']:<26}{row['n_wavenumbers']:>5}{fmt(row['r']):>9}"
                  f"{interval(row, 'r'):>19}{fmt(row['r_shift']):>9}"
                  f"{fmt(row['cosine']):>9}{interval(row, 'cosine'):>19}")

    # the percentile interval assumes the replicates are centred on the estimate
    outside = table[(table["r"] < table["r_lo"]) | (table["r"] > table["r_hi"])]
    for _, row in outside.iterrows():
        print(f"WARNING: r lies outside its own interval ({row['comparison']}, "
              f"{row['band']}); the shift is too large for a percentile interval")


if __name__ == "__main__":

    luca, crp, albumin = (load_cohort(name) for name in ("luca", "crp", "albumin"))

    # over WAVENUMBERS (1000 - 1800 and 2800 - 3000 cm-1). The three cohorts are
    # resampled independently; every comparison with lung cancer uses the same lung
    # cancer replicates.
    rng = np.random.default_rng(SEED)
    fp, boot = {}, {}
    for name, cohort in (("luca", luca), ("crp", crp), ("albumin", albumin)):
        fp[name], boot[name] = bootstrap_fingerprint(cohort, rng)

    table = similarity_table(fp, boot)
    print_similarity(table)
    os.makedirs(TABLE_DIR, exist_ok=True)
    table.round(4).to_csv(os.path.join(TABLE_DIR, "fingerprint_similarity.csv"), index=False)
    print(f"\nsaved {TABLE_DIR}/fingerprint_similarity.csv")

    # H4H participants can be in both the CRP and the albumin cohort; resampling the
    # two cohorts independently ignores this, which matters only for the comparison
    # of the two H4H fingerprints with each other and for their difference
    if "subject_id" in crp and "subject_id" in albumin:
        shared = set(crp["subject_id"]) & set(albumin["subject_id"])
        print(f"H4H participants in both the CRP and the albumin cohort: {len(shared)} "
              f"(of {crp['subject_id'].nunique()} and {albumin['subject_id'].nunique()})")
