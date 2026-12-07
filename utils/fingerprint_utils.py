"""
Differential fingerprints, their bootstrap replicates and their similarity.
Shared by every script that computes or compares fingerprints.
"""

import numpy as np

from config import WAVENUMBERS
from utils.utils import get_group

N_BOOT = 1000            # bootstrap replicates for the confidence intervals

WN = np.asarray(WAVENUMBERS, dtype=float)
BANDS = {"full (silent region cut)": np.ones(len(WN), dtype=bool),
         "1000 - 1800": (WN >= 1000) & (WN <= 1800),
         "2800 - 3000": (WN >= 2800) & (WN <= 3000)}


def spectra(cohort, group, wavenumbers=WAVENUMBERS):
    """Spectra of one group of a cohort."""
    return get_group(cohort, group)[wavenumbers]


def fingerprint(cohort, group, wavenumbers=WAVENUMBERS):
    """Mean spectrum of one group minus the mean spectrum of the cohort's controls."""
    return (spectra(cohort, group, wavenumbers).mean()
            - spectra(cohort, "control", wavenumbers).mean())


def bootstrap_fingerprint(cohort, rng, n_boot=N_BOOT):
    """
    Case - control fingerprint over WAVENUMBERS, and n_boot bootstrap replicates of it
    (n_boot x wavenumbers). Each replicate resamples the cases and, independently, the
    controls with replacement; the matching is not repeated.
    """
    case, control = (spectra(cohort, g).to_numpy(float) for g in ("case", "control"))

    def resampled_means(X):
        # drawing len(X) participants with replacement, written as how often each
        # participant is drawn: one row of counts (summing to len(X)) per replicate
        counts = rng.multinomial(len(X), np.full(len(X), 1 / len(X)), size=n_boot)
        return counts @ X / len(X)

    return (case.mean(axis=0) - control.mean(axis=0),
            resampled_means(case) - resampled_means(control))


def cosine(a, b):
    """Cosine similarity along the last axis, so one value per bootstrap replicate."""
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def similarity(a, b, mask):
    """
    Pearson r and cosine similarity of two fingerprints within a band, or of two
    stacks of bootstrap replicates, row by row. Pearson r is the cosine similarity
    of the mean-centred fingerprints.
    """
    a, b = a[..., mask], b[..., mask]
    centre = lambda v: v - v.mean(axis=-1, keepdims=True)
    return cosine(centre(a), centre(b)), cosine(a, b)
