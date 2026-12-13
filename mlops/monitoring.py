import numpy as np
from scipy import stats


def compute_psi(expected, actual, buckets=10):
    """Population Stability Index (PSI): <0.1 stable, 0.1-0.25 moderate drift, >0.25 major drift."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    quantiles = np.linspace(0, 100, buckets + 1)
    bins = np.unique(np.percentile(expected, quantiles))
    if len(bins) < 3:
        return 0.0

    bins[0] = -np.inf
    bins[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bins)
    act_counts, _ = np.histogram(actual, bins=bins)

    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-6, 1.0)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-6, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def check_numeric_drift(train_df, current_df, cols):
    rows = []
    for col in cols:
        psi = compute_psi(train_df[col].dropna(), current_df[col].dropna())
        ks_stat, ks_p = stats.ks_2samp(train_df[col].dropna(), current_df[col].dropna())
        if psi < 0.10:
            status = "Stable"
        elif psi < 0.25:
            status = "Moderate Drift"
        else:
            status = "Significant Drift"
        rows.append({
            "feature": col,
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 4),
            "status": status,
        })
    return rows