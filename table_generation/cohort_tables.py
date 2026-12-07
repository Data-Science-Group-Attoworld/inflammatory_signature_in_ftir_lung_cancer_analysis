"""
Tables 1 and 2 (cohort characteristics), printed and written as LaTeX to output/tables/.

  Table 1  H4H: all participants and the matched CRP and albumin groups
  Table 2  L4L: matched healthy controls, lung cancer patients, surgical cohort

Run: python -m table_generation.cohort_tables
"""

import os

import pandas as pd

from config import TABLE_DIR, LOW_Q, HIGH_Q
from utils.utils import load_preprocessed, load_cohort, get_group


########## formatting ##########

def _missing(text, values):
    """Append [n=...] when some values are missing."""
    n = int(values.notna().sum())
    return text if n == len(values) else f"{text} [n={n}]"


def mean_sd(values, digits=1):
    v = values.dropna()
    if v.empty:
        return "--"
    return _missing(f"{v.mean():.{digits}f} $\\pm$ {v.std():.{digits}f}", values)


def median_iqr(values, digits=1):
    v = values.dropna()
    if v.empty:
        return "--"
    q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
    return _missing(f"{med:.{digits}f} ({q1:.{digits}f}--{q3:.{digits}f})", values)


def count_pct(mask):
    n = int(mask.sum())
    return f"{n} ({n / len(mask):.0%})".replace("%", r"\%")


########## table rows ##########

def demographics(df, sex_col):
    return {
        "N subjects": f"{len(df)}",
        "Age, years": mean_sd(df["age"]),
        "Female": count_pct(df[sex_col] == 1),
        "Male": count_pct(df[sex_col] == 0),
        "BMI, kg/m$^2$": mean_sd(df["bmi"]),
    }


def clinical(df):
    """Stage and survival rows for the lung cancer columns."""
    return {
        "Stage I/II/III/IV": " / ".join(str(int((df["stage"] == s).sum())) for s in (1, 2, 3, 4)),
        "Stage unknown": count_pct(df["stage"].isna()),
        "Deaths / followed up": f"{int((df['Status'] == 1).sum())} / {int(df['Status'].notna().sum())}",
        "Follow-up, days": median_iqr(df["Time"], 0),
    }


########## output ##########

def build(columns):
    """Columns {name: {row: value}} to a table; rows keep their first-seen order."""
    rows = list(dict.fromkeys(row for column in columns.values() for row in column))
    return pd.DataFrame(columns).reindex(rows).fillna("--")


def to_latex(table, caption, label):
    lines = [r"\begin{table}[ht]", r"\centering", r"\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{l{'c' * table.shape[1]}}}", r"\toprule",
             " & ".join([""] + list(table.columns)) + r" \\", r"\midrule"]
    for name, row in table.iterrows():
        lines.append(" & ".join([name] + [str(v) for v in row]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def save(table, caption, label, filename):
    print(f"\n{label}\n")
    print(table.to_string())
    os.makedirs(TABLE_DIR, exist_ok=True)
    with open(os.path.join(TABLE_DIR, filename), "w") as f:
        f.write(to_latex(table, caption, label))


if __name__ == "__main__":

    ########## Table 1: H4H ##########

    h4h = load_preprocessed("h4h")
    crp, albumin = load_cohort("crp"), load_cohort("albumin")
    crp_low, crp_high = h4h["crp"].quantile([LOW_Q, HIGH_Q])
    alb_low, alb_high = h4h["albumin"].quantile([LOW_Q, HIGH_Q])

    # each marker as inflamed, then reference, the order of the differential fingerprint
    groups = {
        "All": (h4h, "--"),
        "CRP high": (get_group(crp, "case"), f"$\\geq$ {crp_high:.1f} mg/L"),
        "CRP low": (get_group(crp, "control"), f"$\\leq$ {crp_low:.1f} mg/L"),
        "Albumin low": (get_group(albumin, "case"), f"$\\leq$ {alb_low:.0f} g/L"),
        "Albumin high": (get_group(albumin, "control"), f"$\\geq$ {alb_high:.0f} g/L"),
    }
    h4h_table = build({
        name: {"Selection": selection,
               **demographics(df, "sex"),
               "CRP, mg/L": median_iqr(df["crp"]),
               "Albumin, g/L": mean_sd(df["albumin"])}
        for name, (df, selection) in groups.items()})

    save(h4h_table,
         "Healthy H4H subjects. The marker groups are the lowest and highest decile of "
         "CRP and albumin (ties at the cut-off included), matched 1:1 on age, sex and "
         "BMI; each pair of columns is ordered inflamed, then reference, as in "
         "the differential fingerprints. Values are mean $\\pm$ SD, median (IQR) for CRP, "
         "or n (\\%).",
         "tab:h4h", "h4h_cohort.tex")

    ########## Table 2: L4L ##########

    luca = load_cohort("luca")
    acute, resolved = load_cohort("surgery_acute"), load_cohort("surgery_resolved")
    lung_cancer = get_group(luca, "case")
    surgery = pd.concat([get_group(acute, "pre"), get_group(resolved, "pre")])

    l4l_table = build({
        "Healthy controls": demographics(get_group(luca, "control"), "sex_numeric"),
        "Lung cancer": {**demographics(lung_cancer, "sex_numeric"), **clinical(lung_cancer)},
        "Surgical cohort": {
            **demographics(surgery, "sex_numeric"), **clinical(surgery),
            "Days since surgery": " / ".join(
                median_iqr(get_group(s, "post")["days_since_surgery"], 0)
                for s in (acute, resolved)),
            "Acute / resolved": f"{len(get_group(acute, 'pre'))} / {len(get_group(resolved, 'pre'))}"},
    })

    save(l4l_table,
         "L4L cohorts. Healthy controls are matched 1:1 to the lung cancer patients. The "
         "surgical cohort comprises the patients sampled $\\leq$ 30 days (acute) or "
         "$\\geq$ 90 days (resolved) after surgery, described at their therapy-naive "
         "visit; days since surgery are given as acute / resolved. Values are "
         "mean $\\pm$ SD, median (IQR) for times in days, or n (\\%); [n] marks entries "
         "with missing measurements.",
         "tab:l4l", "l4l_cohort.tex")

    print(f"\nLaTeX tables written to {TABLE_DIR}/")