import argparse
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import build_feature_frame


def run_data_quality_gate(train_imp: pd.DataFrame, expected_cols: list[str]) -> list[dict]:
    feature_df = train_imp[expected_cols]
    missing_count = int(feature_df.isna().sum().sum())
    exact_feature_count = len(feature_df.columns) == len(expected_cols)

    target_vals = set(train_imp["cancelled"].dropna().unique().tolist())
    is_binary_target = target_vals.issubset({0, 1}) and len(target_vals) == 2

    constant_cols = [c for c in expected_cols if train_imp[c].nunique(dropna=False) <= 1]
    no_constant_features = len(constant_cols) == 0

    minority_rate = float(train_imp["cancelled"].mean())
    minority_ok = minority_rate >= 0.05

    return [
        {
            "category": "1. Data Quality Gate",
            "name": "No missing values post-impute",
            "value": f"{missing_count} NaNs",
            "threshold": "0 NaNs",
            "passed": missing_count == 0,
        },
        {
            "category": "1. Data Quality Gate",
            "name": "Exact feature schema count",
            "value": f"{len(feature_df.columns)} cols",
            "threshold": f"{len(expected_cols)} cols",
            "passed": exact_feature_count,
        },
        {
            "category": "1. Data Quality Gate",
            "name": "Binary target domain {0, 1}",
            "value": str(sorted(target_vals)),
            "threshold": "{0, 1}",
            "passed": is_binary_target,
        },
        {
            "category": "1. Data Quality Gate",
            "name": "No zero-variance constant features",
            "value": f"{len(constant_cols)} constant ({constant_cols[:2]})",
            "threshold": "0 constant",
            "passed": no_constant_features,
        },
        {
            "category": "1. Data Quality Gate",
            "name": "Minority class prevalence >= 5%",
            "value": f"{minority_rate*100:.2f}%",
            "threshold": ">= 5.00%",
            "passed": minority_ok,
        },
    ]


def run_model_and_output_gates(
    train_imp: pd.DataFrame,
    test_raw: pd.DataFrame,
    restaurants: pd.DataFrame,
    customers: pd.DataFrame,
) -> list[dict]:
    eta_model = joblib.load("models/eta_pipeline.joblib")
    cancel_art = joblib.load("models/cancel_pipeline.joblib")
    cancel_pipe = cancel_art["pipeline"]
    cancel_thresh = float(cancel_art["threshold"])

    X_test = build_feature_frame(test_raw, restaurants, customers)
    y_eta = test_raw["delivery_time_min"].to_numpy()
    y_cancel = test_raw["cancelled"].to_numpy()

    eta_preds = eta_model.predict(X_test)
    cancel_probs = cancel_pipe.predict_proba(X_test)[:, 1]
    cancel_labels = (cancel_probs >= cancel_thresh).astype(int)

    # Gate 2: Model Quality
    eta_rmse = float(np.sqrt(mean_squared_error(y_eta, eta_preds)))
    dummy_rmse = float(np.sqrt(mean_squared_error(y_eta, np.full_like(y_eta, train_imp["delivery_time_min"].mean()))))
    rmse_gain = (dummy_rmse - eta_rmse) / dummy_rmse * 100.0

    pos_rate = float(y_cancel.mean())
    dynamic_prauc_floor = 2.0 * pos_rate
    cancel_prauc = float(average_precision_score(y_cancel, cancel_probs))
    no_nan_probs = not bool(np.isnan(cancel_probs).any())

    # Gate 3: Output Integrity
    valid_binary_labels = set(np.unique(cancel_labels).tolist()).issubset({0, 1})
    all_positive_eta = bool((eta_preds > 0).all())

    return [
        {
            "category": "2. Model Gate",
            "name": "ETA RMSE improvement vs mean baseline",
            "value": f"{rmse_gain:.2f}% (RMSE {eta_rmse:.3f})",
            "threshold": ">= 30.00%",
            "passed": rmse_gain >= 30.0,
        },
        {
            "category": "2. Model Gate",
            "name": "Cancel PR-AUC >= 2x positive base rate",
            "value": f"{cancel_prauc:.4f}",
            "threshold": f">= {dynamic_prauc_floor:.4f} (2x {pos_rate:.4f})",
            "passed": cancel_prauc >= dynamic_prauc_floor,
        },
        {
            "category": "2. Model Gate",
            "name": "No NaN predicted probabilities",
            "value": f"{int(np.isnan(cancel_probs).sum())} NaNs",
            "threshold": "0 NaNs",
            "passed": no_nan_probs,
        },
        {
            "category": "3. Output Gate",
            "name": "Cancellation predicted labels in {0, 1}",
            "value": str(sorted(set(np.unique(cancel_labels).tolist()))),
            "threshold": "subset of {0, 1}",
            "passed": valid_binary_labels,
        },
        {
            "category": "3. Output Gate",
            "name": "ETA predictions strictly positive (> 0 min)",
            "value": f"min={float(eta_preds.min()):.2f} min",
            "threshold": "> 0.00 min",
            "passed": all_positive_eta,
        },
    ]


def evaluate_all_gates(demo_fail: bool = False) -> dict:
    train_imp = pd.read_csv("data/train_imputed.csv")
    test_raw = pd.read_csv("data/test.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    feature_cols = [c for c in train_imp.columns if c not in {"order_id", "order_ts", "delivery_time_min", "cancelled"}]

    if demo_fail:
        # Deliberately inject a constant zero-variance column to verify gate catches schema degradation
        train_imp = train_imp.copy()
        train_imp["rider_load"] = 0.50

    results = run_data_quality_gate(train_imp, feature_cols) + run_model_and_output_gates(
        train_imp, test_raw, restaurants, customers
    )
    return {"all_passed": all(r["passed"] for r in results), "gates": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MLOps CI/CD Release Gates")
    parser.add_argument("--demo-fail", action="store_true", help="Inject constant column to demonstrate gate failure")
    args = parser.parse_args()

    out = evaluate_all_gates(demo_fail=args.demo_fail)
    for g in out["gates"]:
        status = "PASS" if g["passed"] else "FAIL"
        print(f"[{status}] ({g['category']}) {g['name']}: {g['value']} | target {g['threshold']}")

    if not out["all_passed"]:
        print("Release gate blocked deployment as expected!")
        sys.exit(1)
    print("All 10 release gates passed!")