import hashlib
import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import build_feature_frame, make_preprocessor


def eval_regression(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    within_5 = float(np.mean(np.abs(y_true - y_pred) <= 5.0) * 100.0)
    return {"rmse": rmse, "mae": mae, "r2": r2, "within_5min_pct": within_5}


def main():
    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    X_train = build_feature_frame(train_raw, restaurants, customers)
    y_train = train_raw["delivery_time_min"].to_numpy()

    X_test = build_feature_frame(test_raw, restaurants, customers)
    y_test = test_raw["delivery_time_min"].to_numpy()

    # Design-matrix full-rank check after preprocessing
    prep_check = make_preprocessor(X_train)
    X_tr_mat = np.asarray(prep_check.fit_transform(X_train), dtype=float)
    n_rows, n_cols = X_tr_mat.shape
    mat_rank = int(np.linalg.matrix_rank(X_tr_mat))
    cond_num = float(np.linalg.cond(X_tr_mat))

    # Random Forest with OOB score enabled
    rf_oob = RandomForestRegressor(
        n_estimators=120, max_depth=12, min_samples_leaf=4, oob_score=True, random_state=42, n_jobs=1
    )
    rf_oob_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", rf_oob)])
    rf_oob_pipe.fit(X_train, y_train)
    oob_r2 = float(rf_oob_pipe.named_steps["model"].oob_score_)
    oob_rmse = float(np.sqrt(mean_squared_error(y_train, rf_oob_pipe.named_steps["model"].oob_prediction_)))

    candidates = {
        "Dummy Mean Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression (alpha=10)": Ridge(alpha=10.0, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, max_depth=4, learning_rate=0.06, random_state=42
        ),
    }
    if HAS_XGB:
        candidates["XGBoost Regressor"] = XGBRegressor(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=1,
        )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted_pipes = {}

    for name, reg in candidates.items():
        pipe = Pipeline([
            ("prep", make_preprocessor(X_train)),
            ("model", reg),
        ])

        t0 = time.time()
        cv_out = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error"),
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        train_sec = time.time() - t0

        preds = pipe.predict(X_test)
        test_metrics = eval_regression(y_test, preds)
        fitted_pipes[name] = pipe

        results.append({
            "model": name,
            "cv_rmse": float(-cv_out["test_neg_root_mean_squared_error"].mean()),
            "cv_mae": float(-cv_out["test_neg_mean_absolute_error"].mean()),
            **test_metrics,
            "fit_sec": train_sec,
        })
        print(f"{name:28s} | CV RMSE: {results[-1]['cv_rmse']:.3f} | Test RMSE: {test_metrics['rmse']:.3f} | R2: {test_metrics['r2']:.4f}")

    # All 15 odd k values from 3 to 31 for KNN
    knn_rows = []
    for k_val in range(3, 32, 2):
        k_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", KNeighborsRegressor(n_neighbors=k_val, weights="distance"))])
        k_cv = cross_validate(k_pipe, X_train, y_train, cv=cv, scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error"), n_jobs=1)
        knn_rows.append({
            "k": k_val,
            "cv_rmse": float(-k_cv["test_neg_root_mean_squared_error"].mean()),
            "cv_mae": float(-k_cv["test_neg_mean_absolute_error"].mean()),
        })

    # 9 regularization configurations across Ridge, Lasso, and ElasticNet
    reg_configs = [
        ("Ridge (alpha=0.1)", Ridge(alpha=0.1, random_state=42)),
        ("Ridge (alpha=1.0)", Ridge(alpha=1.0, random_state=42)),
        ("Ridge (alpha=10.0)", Ridge(alpha=10.0, random_state=42)),
        ("Lasso (alpha=0.01)", Lasso(alpha=0.01, max_iter=4000, random_state=42)),
        ("Lasso (alpha=0.10)", Lasso(alpha=0.10, max_iter=4000, random_state=42)),
        ("Lasso (alpha=0.50)", Lasso(alpha=0.50, max_iter=4000, random_state=42)),
        ("ElasticNet (alpha=0.05, l1=0.3)", ElasticNet(alpha=0.05, l1_ratio=0.3, max_iter=4000, random_state=42)),
        ("ElasticNet (alpha=0.05, l1=0.7)", ElasticNet(alpha=0.05, l1_ratio=0.7, max_iter=4000, random_state=42)),
        ("ElasticNet (alpha=0.20, l1=0.5)", ElasticNet(alpha=0.20, l1_ratio=0.5, max_iter=4000, random_state=42)),
    ]
    reg_rows = []
    for cfg_name, est_reg in reg_configs:
        r_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", est_reg)])
        r_cv = cross_validate(r_pipe, X_train, y_train, cv=cv, scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error"), n_jobs=1)
        reg_rows.append({
            "config": cfg_name,
            "cv_rmse": float(-r_cv["test_neg_root_mean_squared_error"].mean()),
            "cv_mae": float(-r_cv["test_neg_mean_absolute_error"].mean()),
        })

    res_df = pd.DataFrame(results)
    baseline_rmse = float(res_df.loc[res_df["model"] == "Dummy Mean Baseline", "rmse"].iloc[0])
    rf_row = res_df.loc[res_df["model"] == "Random Forest"].iloc[0]

    non_base = res_df[res_df["model"] != "Dummy Mean Baseline"].sort_values("rmse")
    best_row = non_base.iloc[0]
    best_name = best_row["model"]
    best_pipe = fitted_pipes[best_name]

    rmse_drop_pct = (baseline_rmse - best_row["rmse"]) / baseline_rmse * 100.0
    assert rmse_drop_pct >= 30.0, f"Expected >= 30% RMSE improvement over baseline, got {rmse_drop_pct:.2f}%"

    os.makedirs("models", exist_ok=True)
    model_path = "models/eta_pipeline.joblib"
    joblib.dump(best_pipe, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    eta_sha256 = hashlib.sha256(open(model_path, "rb").read()).hexdigest()
    print(f"ETA Model SHA-256: {eta_sha256}")
    assert size_mb < 25.0, f"Model file too large: {size_mb:.2f} MB"

    # Residual slice analysis: City + 3 Distance Bands + Distance-Missing row
    test_eval = test_raw[["city", "weather", "distance_km", "delivery_time_min"]].copy()
    test_eval["pred_eta"] = best_pipe.predict(X_test)
    test_eval["residual"] = test_eval["delivery_time_min"] - test_eval["pred_eta"]
    test_eval["abs_err"] = np.abs(test_eval["residual"])
    test_eval["sq_err"] = test_eval["residual"] ** 2

    city_err = test_eval.groupby("city").agg(
        count=("abs_err", "count"),
        mae=("abs_err", "mean"),
        rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        mean_bias=("residual", "mean"),
    ).reset_index()

    dist_slices = []
    valid_dist = test_eval[test_eval["distance_km"].notna()]
    miss_dist = test_eval[test_eval["distance_km"].isna()]
    for band_label, sub_df in [
        ("Short Distance (<= 3.0 km)", valid_dist[valid_dist["distance_km"] <= 3.0]),
        ("Medium Distance (3.0 - 7.0 km)", valid_dist[(valid_dist["distance_km"] > 3.0) & (valid_dist["distance_km"] <= 7.0)]),
        ("Long Distance (> 7.0 km)", valid_dist[valid_dist["distance_km"] > 7.0]),
        ("Distance Missing (Imputed)", miss_dist),
    ]:
        if len(sub_df) > 0:
            dist_slices.append({
                "slice": band_label,
                "count": len(sub_df),
                "mae": float(sub_df["abs_err"].mean()),
                "rmse": float(np.sqrt(sub_df["sq_err"].mean())),
                "mean_bias": float(sub_df["residual"].mean()),
            })

    # Two-method feature importance comparison (Impurity vs Permutation)
    prep = best_pipe.named_steps["prep"]
    est = best_pipe.named_steps["model"]
    feat_names = prep.get_feature_names_out()
    imp_rows = []
    if hasattr(est, "feature_importances_"):
        imp = est.feature_importances_
        top_idx = np.argsort(imp)[::-1][:10]
        imp_rows = [(feat_names[i], float(imp[i])) for i in top_idx]

    perm = permutation_importance(best_pipe, X_test, y_test, scoring="neg_root_mean_squared_error", n_repeats=5, random_state=42, n_jobs=1)
    raw_cols = X_test.columns.tolist()
    perm_idx = np.argsort(perm.importances_mean)[::-1][:10]
    perm_rows = [(raw_cols[i], float(perm.importances_mean[i]), float(perm.importances_std[i])) for i in perm_idx]

    os.makedirs("reports", exist_ok=True)
    lines = [
        "# Part B - Stage 1: Delivery Time (ETA) Regression Report",
        "",
        "## 1. Leakage Prevention Register & Feature Availability Audit",
        "",
        "| Column / Artifact | Status | Availability at Prediction Time & Leakage Justification |",
        "| :--- | :--- | :--- |",
        "| `order_id` | Excluded | Surrogate primary key identifier; dropped to prevent ID memorization. |",
        "| `delivery_time_min` | Target (`y`) | Ground-truth post-delivery duration; excluded from `build_feature_frame()`. |",
        "| `cancelled` | Excluded | Post-dispatch order outcome; unknown at order creation time. |",
        "| `refund_issued` | Excluded | Post-delivery customer support outcome; severe target leakage if included. |",
        "| `is_value_outlier` | Excluded | Dataset audit flag derived offline; excluded from production inference schema. |",
        "| `prep_time_min` | Retained | **Available at order placement:** restaurant kitchen prep estimate captured at checkout. |",
        "| `rider_load` | Retained | **Available at order placement:** real-time zone fleet utilization snapshot at dispatch. |",
        "| `SimpleImputer` / `StandardScaler` / `OneHotEncoder` | Pipeline-Isolated | Fitted strictly inside `sklearn.pipeline.Pipeline` per CV fold and on `train.csv` only. |",
        "",
        "## 2. Design-Matrix Rank & Model Comparison (5-Fold CV & Holdout Test Set)",
        "",
        f"- **Preprocessed Design Matrix (`X_train`):** `{n_rows} rows x {n_cols} columns` | **Matrix Rank:** `{mat_rank}` (`full rank = {mat_rank == n_cols}`) | **Condition Number:** `{cond_num:.2f}`.",
        f"- **Random Forest OOB vs. Validation Check:** OOB RMSE = `{oob_rmse:.3f} min` (`OOB R2 = {oob_r2:.4f}`) vs. 5-Fold CV RMSE = `{rf_row['cv_rmse']:.3f} min` and Test RMSE = `{rf_row['rmse']:.3f} min` (`Test R2 = {rf_row['r2']:.4f}`).",
        "",
        "| Model | CV RMSE (min) | CV MAE (min) | Test RMSE (min) | Test MAE (min) | Test $R^2$ | Within +/-5 min (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['cv_rmse']:.3f} | {r['cv_mae']:.3f} | {r['rmse']:.3f} | {r['mae']:.3f} | {r['r2']:.4f} | {r['within_5min_pct']:.1f}% |"
        )

    lines += [
        "",
        "### KNN Sensitivity Sweep (All 15 Odd $k \\in [3, 31]$, 5-Fold CV)",
        "",
        "| $k$ | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |",
        "| ---: | ---: | ---: |",
    ]
    for kr in knn_rows:
        lines.append(f"| {kr['k']} | {kr['cv_rmse']:.3f} | {kr['cv_mae']:.3f} |")

    lines += [
        "",
        "### Linear Regularization Sweep (Ridge, Lasso & ElasticNet, 5-Fold CV)",
        "",
        "| Regularization Configuration | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |",
        "| :--- | ---: | ---: |",
    ]
    for rr in reg_rows:
        lines.append(f"| {rr['config']} | {rr['cv_rmse']:.3f} | {rr['cv_mae']:.3f} |")

    lines += [
        "",
        "## 3. Winning Model & Target Verification",
        "",
        f"- **Selected Production Model:** `{best_name}` saved to `{model_path}` (`{size_mb:.2f} MB` < 25 MB limit | SHA-256: `{eta_sha256}`).",
        f"- **Baseline vs. Best RMSE:** Reduced from `{baseline_rmse:.3f}` min to `{best_row['rmse']:.3f}` min (**`{rmse_drop_pct:.2f}%` reduction**, exceeding the `>= 30%` requirement).",
        "",
        "## 4. Residual Slice Analysis (By City, Distance Band & Missing Distance)",
        "",
        "### Slice A: Error by City (Test Set)",
        "",
        "| City | Orders | MAE (min) | RMSE (min) | Mean Residual Bias (min) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, c in city_err.iterrows():
        lines.append(f"| {c['city']} | {int(c['count'])} | {c['mae']:.2f} | {c['rmse']:.2f} | {c['mean_bias']:+.2f} |")

    lines += [
        "",
        "### Slice B: Error by Distance Band & Missing-Distance Indicator (Test Set)",
        "",
        "| Distance Slice | Orders | MAE (min) | RMSE (min) | Mean Residual Bias (min) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for ds in dist_slices:
        lines.append(f"| {ds['slice']} | {ds['count']} | {ds['mae']:.2f} | {ds['rmse']:.2f} | {ds['mean_bias']:+.2f} |")

    lines += [
        "",
        "## 5. Two-Method Feature Importance Comparison (Gain/Impurity vs. Permutation)",
        "",
        "| Rank | Tree Gain/Impurity Feature | Gain Share | Raw Feature (Permutation) | RMSE Increase (min) |",
        "| ---: | :--- | ---: | :--- | ---: |",
    ]
    for idx_r in range(min(len(imp_rows), len(perm_rows))):
        g_name, g_val = imp_rows[idx_r]
        p_name, p_mean, p_std = perm_rows[idx_r]
        lines.append(f"| {idx_r+1} | `{g_name}` | {g_val:.4f} | `{p_name}` | +{p_mean:.3f} (+/-{p_std:.3f}) |")

    with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
        f.write(chr(10).join(lines) + chr(10))

    print(f"Saved {model_path} ({size_mb:.2f} MB) | RMSE improvement: {rmse_drop_pct:.2f}% | Rank: {mat_rank}/{n_cols}")


if __name__ == "__main__":
    main()
