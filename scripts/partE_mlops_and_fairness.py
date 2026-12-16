import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.main import app
from mlops.monitoring import check_numeric_drift
from src.features import build_feature_frame


def main():
    train_imp = pd.read_csv("data/train_imputed.csv")
    test_imp = pd.read_csv("data/test_imputed.csv")
    test_raw = pd.read_csv("data/test.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    eta_model = joblib.load("models/eta_pipeline.joblib")
    cancel_art = joblib.load("models/cancel_pipeline.joblib")
    cancel_pipe = cancel_art["pipeline"]
    cancel_thresh = float(cancel_art["threshold"])

    X_test = build_feature_frame(test_raw, restaurants, customers)
    y_eta = test_raw["delivery_time_min"].to_numpy()
    y_cancel = test_raw["cancelled"].to_numpy()

    eta_preds = eta_model.predict(X_test)
    cancel_probs = cancel_pipe.predict_proba(X_test)[:, 1]
    cancel_preds = (cancel_probs >= cancel_thresh).astype(int)

    # 1. Automated Release Gates
    eta_rmse = float(np.sqrt(mean_squared_error(y_eta, eta_preds)))
    dummy_rmse = float(np.sqrt(mean_squared_error(y_eta, np.full_like(y_eta, train_imp["delivery_time_min"].mean()))))
    rmse_gain = (dummy_rmse - eta_rmse) / dummy_rmse * 100.0
    cancel_prauc = float(average_precision_score(y_cancel, cancel_probs))

    artifact_paths = ["models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_mlp.pt", "models/recommender.joblib"]
    max_size_mb = max(os.path.getsize(p) / (1024 * 1024) for p in artifact_paths)

    gates = [
        ("Artifact Size < 25 MB", f"{max_size_mb:.2f} MB", "< 25.00 MB", max_size_mb < 25.0),
        ("ETA RMSE Gain >= 30%", f"{rmse_gain:.2f}%", ">= 30.00%", rmse_gain >= 30.0),
        ("Cancel PR-AUC > 0.25", f"{cancel_prauc:.4f}", "> 0.2500", cancel_prauc > 0.25),
    ]
    assert all(g[3] for g in gates), "One or more release gates failed!"

    # 2. Data Drift Check (Train vs Holdout Test + Simulated Rain Surge Shift)
    drift_cols = ["distance_km", "prep_time_min", "rider_load", "order_value_inr", "items"]
    natural_drift = check_numeric_drift(train_imp, test_imp, drift_cols)

    shifted_df = test_imp.copy()
    shifted_df["rider_load"] = np.clip(shifted_df["rider_load"] * 1.25 + 0.08, 0.0, 1.0)
    shifted_df["distance_km"] = shifted_df["distance_km"] * 1.25
    surge_drift = check_numeric_drift(train_imp, shifted_df, ["rider_load", "distance_km"])

    # 3. Responsible AI Fairness Audit across Cities
    eval_df = test_raw[["city", "delivery_time_min", "cancelled"]].copy()
    eval_df["eta_pred"] = eta_preds
    eval_df["cancel_pred"] = cancel_preds

    fairness_rows = []
    for city, grp in eval_df.groupby("city"):
        mae_c = float(mean_absolute_error(grp["delivery_time_min"], grp["eta_pred"]))
        neg = grp[grp["cancelled"] == 0]
        fpr_c = float((neg["cancel_pred"] == 1).mean()) if len(neg) > 0 else 0.0
        fairness_rows.append({
            "city": city,
            "orders": len(grp),
            "eta_mae": mae_c,
            "actual_cancel_rate": float(grp["cancelled"].mean()),
            "predicted_flag_rate": float(grp["cancel_pred"].mean()),
            "false_positive_rate": fpr_c,
        })
    fair_df = pd.DataFrame(fairness_rows)
    mae_gap = float(fair_df["eta_mae"].max() - fair_df["eta_mae"].min())
    fpr_gap = float(fair_df["false_positive_rate"].max() - fair_df["false_positive_rate"].min())

    # 4. API Latency Benchmark (100 live FastAPI requests)
    client = TestClient(app)
    sample_payload = {
        "order_id": "ORD_BENCH",
        "customer_id": "CUST0001",
        "restaurant_id": "REST001",
        "city": "Bengaluru",
        "order_ts": "2026-04-15 20:15",
        "items": 2,
        "order_value_inr": 450.0,
        "distance_km": 4.2,
        "prep_time_min": 16.0,
        "rider_load": 0.65,
        "weather": "clear",
        "payment_mode": "UPI",
    }
    latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        r1 = client.post("/predict/eta", json=sample_payload)
        assert r1.status_code == 200
        latencies.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        r2 = client.post("/predict/cancel", json=sample_payload)
        assert r2.status_code == 200
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))

    # Write Report
    os.makedirs("reports", exist_ok=True)
    lines = [
        "# Part E: MLOps Monitoring, API Latency & Responsible AI Fairness Report",
        "",
        "## 1. Automated CI/CD Release Gates",
        "",
        "| Gate | Measured Value | Threshold | Status |",
        "| :--- | ---: | ---: | :---: |",
    ]
    for name, val, thresh, ok in gates:
        lines.append(f"| {name} | {val} | {thresh} | **{'PASS' if ok else 'FAIL'}** |")

    lines += [
        "",
        "## 2. Production API Latency Benchmark (`100` Sequential Requests)",
        "",
        "| Metric | Latency (ms) | SLA Target |",
        "| :--- | ---: | :--- |",
        f"| **P50 (Median)** | {p50:.2f} ms | < 50 ms |",
        f"| **P95** | {p95:.2f} ms | < 100 ms |",
        f"| **P99** | {p99:.2f} ms | < 150 ms |",
        "",
        "## 3. Data Drift Monitoring (PSI & Two-Sample KS Test)",
        "",
        "### Holdout Test Split vs. Training Baseline (Expected Stable)",
        "",
        "| Feature | PSI | KS Statistic | KS p-value | Drift Status |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for d in natural_drift:
        lines.append(f"| `{d['feature']}` | {d['psi']:.4f} | {d['ks_stat']:.4f} | {d['ks_pvalue']:.4f} | {d['status']} |")

    lines += [
        "",
        "### Simulated Peak Rain-Surge Stress Test (Alert Verification)",
        "",
        "| Feature | PSI | KS Statistic | KS p-value | Drift Status |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for d in surge_drift:
        lines.append(f"| `{d['feature']}` | {d['psi']:.4f} | {d['ks_stat']:.4f} | {d['ks_pvalue']:.4f} | **{d['status']}** |")

    lines += [
        "",
        "## 4. Responsible AI: Cross-City Fairness & Error Parity Audit",
        "",
        f"- **Max ETA MAE Disparity across Cities:** `{mae_gap:.2f} min`",
        f"- **Max Cancellation False Positive Rate Disparity:** `{fpr_gap*100:.2f}%`",
        "",
        "| City | Orders | ETA MAE (min) | Actual Cancel Rate | Predicted Flag Rate | False Positive Rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, frow in fair_df.iterrows():
        lines.append(
            f"| {frow['city']} | {int(frow['orders'])} | {frow['eta_mae']:.2f} | {frow['actual_cancel_rate']*100:.2f}% | {frow['predicted_flag_rate']*100:.2f}% | {frow['false_positive_rate']*100:.2f}% |"
        )

    with open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Part E audit complete! P99 latency: {p99:.2f} ms | Max city ETA MAE gap: {mae_gap:.2f} min")


if __name__ == "__main__":
    main()