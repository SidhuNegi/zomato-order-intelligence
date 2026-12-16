import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected, quantiles))
    if len(bin_edges) < 3:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    exp_pct = (exp_counts / max(len(expected), 1)) + 1e-4
    act_pct = (act_counts / max(len(actual), 1)) + 1e-4
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def compute_ks_drift(expected: np.ndarray, actual: np.ndarray) -> dict:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    stat, p_val = ks_2samp(expected, actual)
    return {
        "ks_stat": round(float(stat), 4),
        "p_value": round(float(p_val), 4),
        "drifted": bool(p_val < 0.01),
    }


def evaluate_feature_drift(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    numeric_cols: list[str],
    psi_threshold: float = 0.20,
) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        psi_val = compute_psi(ref_df[col].to_numpy(), curr_df[col].to_numpy())
        ks_res = compute_ks_drift(ref_df[col].to_numpy(), curr_df[col].to_numpy())
        status = "ALERT" if psi_val >= psi_threshold else ("WARN" if psi_val >= 0.10 else "OK")
        rows.append({
            "feature": col,
            "psi": psi_val,
            "ks_stat": ks_res["ks_stat"],
            "ks_p_value": ks_res["p_value"],
            "status": status,
        })
    return pd.DataFrame(rows)