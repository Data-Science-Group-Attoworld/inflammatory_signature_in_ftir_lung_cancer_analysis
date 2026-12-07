"""
Change in the risk score vs change in log CRP (Spearman), pooled as in Figure 3c and
within each surgery window. Uses data_processed/risk_scores.csv from
analysis/survival_model.py.

Run: python -m analysis.risk_vs_crp_by_window
"""

import os

import pandas as pd
from scipy.stats import spearmanr

from config import DATA_DIR, ACUTE_MAX, RESOLVED_MIN

if __name__ == "__main__":

    path = os.path.join(DATA_DIR, "risk_scores.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found, run analysis/survival_model.py first.")
    scores = pd.read_csv(path, index_col="patient_id")
    df = scores.dropna(subset=["dcrp", "delta"])

    subsets = [("pooled (Fig. 3c)", df),
               (f"acute (<= {ACUTE_MAX} days)", df[df["window"] == "acute"]),
               (f"resolved (>= {RESOLVED_MIN} days)", df[df["window"] == "resolved"])]
    rows = []
    for name, sub in subsets:
        rho, p = spearmanr(sub["delta"], sub["dcrp"])
        rows.append({"patients": name, "n": len(sub), "Spearman rho": f"{rho:+.2f}",
                     "p": f"{p:.1e}"})

    print("## Change in risk score vs change in log CRP (after - before surgery)\n")
    print(pd.DataFrame(rows).to_string(index=False))
