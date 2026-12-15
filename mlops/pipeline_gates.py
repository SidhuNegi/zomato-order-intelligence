import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import build_feature_frame


def evaluate_release_gates():
    train_imp = pd.read_csv("data/train_imputed.csv")
    test_raw = pd.read_csv("data/test.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    eta_model = joblib.load("models/eta_model.joblib")
    cancel_art = joblib.load("models/cancel_model.joblib")
    cancel_pipe = cancel_art["pipeline"]

    X_test = build_feature_frame(test_raw, restaurants, customers)
    y_eta = test_raw["delivery_time_min"].to_numpy()
    y_cancel = test_raw["cancelled"].to_numpy()

    eta_preds = eta_model.predict(X_test)
    cancel_probs = cancel_pipe.predict_proba(X_test)[:, 1]

    eta_rmse = float(np.sqrt(mean_squared_error(y_eta, eta_preds)))
    dummy_rmse = float(np.sqrt(mean_squared_error(y_eta, np.full_like(y_eta, train_imp["delivery_time_min"].mean()))))
    rmse_gain = (dummy_rmse - eta_rmse) / dummy_rmse * 100.0
    cancel_prauc = float(average_precision_score(y_cancel, cancel_probs))

    artifacts = [
        "models/eta_model.joblib",
        "models/cancel_model.joblib",
        "models/cancel_mlp.pt",
        "models/recommender.joblib",
    ]
    max_size_mb = max(os.path.getsize(p) / (1024 * 1024) for p in artifacts)

    gates = [
        {"name": "max_artifact_size_mb", "value": round(max_size_mb, 2), "threshold": "< 25.0", "passed": max_size_mb < 25.0},
        {"name": "eta_rmse_gain_pct", "value": round(rmse_gain, 2), "threshold": ">= 30.0", "passed": rmse_gain >= 30.0},
        {"name": "cancel_pr_auc", "value": round(cancel_prauc, 4), "threshold": "> 0.25", "passed": cancel_prauc > 0.25},
    ]
    all_passed = all(g["passed"] for g in gates)
    return {"all_passed": all_passed, "gates": gates}


if __name__ == "__main__":
    result = evaluate_release_gates()
    for g in result["gates"]:
        status = "PASS" if g["passed"] else "FAIL"
        print(f"[{status}] {g['name']}: {g['value']} (target {g['threshold']})")
    if not result["all_passed"]:
        sys.exit(1)
    print("All release gates passed!")