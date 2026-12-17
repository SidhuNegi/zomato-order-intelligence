# Part B - Stage 1: Delivery Time (ETA) Regression Report

## 1. Leakage Prevention Register & Feature Availability Audit

| Column / Artifact | Status | Availability at Prediction Time & Leakage Justification |
| :--- | :--- | :--- |
| `order_id` | Excluded | Surrogate primary key identifier; dropped to prevent ID memorization. |
| `delivery_time_min` | Target (`y`) | Ground-truth post-delivery duration; excluded from `build_feature_frame()`. |
| `cancelled` | Excluded | Post-dispatch order outcome; unknown at order creation time. |
| `refund_issued` | Excluded | Post-delivery customer support outcome; severe target leakage if included. |
| `is_value_outlier` | Excluded | Dataset audit flag derived offline; excluded from production inference schema. |
| `prep_time_min` | Retained | **Available at order placement:** restaurant kitchen prep estimate captured at checkout. |
| `rider_load` | Retained | **Available at order placement:** real-time zone fleet utilization snapshot at dispatch. |
| `SimpleImputer` / `StandardScaler` / `OneHotEncoder` | Pipeline-Isolated | Fitted strictly inside `sklearn.pipeline.Pipeline` per CV fold and on `train.csv` only. |

## 2. Design-Matrix Rank & Model Comparison (5-Fold CV & Holdout Test Set)

- **Preprocessed Design Matrix (`X_train`):** `9568 rows x 38 columns` | **Matrix Rank:** `38` (`full rank = True`) | **Condition Number:** `8.73`.
- **Random Forest OOB vs. Validation Check:** OOB RMSE = `5.334 min` (`OOB R2 = 0.8657`) vs. 5-Fold CV RMSE = `5.376 min` and Test RMSE = `5.463 min` (`Test R2 = 0.8628`).

| Model | CV RMSE (min) | CV MAE (min) | Test RMSE (min) | Test MAE (min) | Test $R^2$ | Within +/-5 min (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Mean Baseline | 14.555 | 11.447 | 14.750 | 11.362 | -0.0001 | 28.0% |
| Linear Regression | 4.905 | 3.684 | 5.086 | 3.698 | 0.8811 | 74.4% |
| Ridge Regression (alpha=10) | 4.905 | 3.684 | 5.085 | 3.696 | 0.8811 | 74.5% |
| Random Forest | 5.376 | 4.035 | 5.463 | 3.975 | 0.8628 | 70.9% |
| Gradient Boosting | 4.965 | 3.728 | 5.026 | 3.648 | 0.8839 | 75.5% |
| XGBoost Regressor | 4.945 | 3.708 | 5.035 | 3.649 | 0.8835 | 75.0% |

### KNN Sensitivity Sweep (All 15 Odd $k \in [3, 31]$, 5-Fold CV)

| $k$ | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |
| ---: | ---: | ---: |
| 3 | 9.229 | 7.139 |
| 5 | 8.811 | 6.798 |
| 7 | 8.632 | 6.657 |
| 9 | 8.572 | 6.598 |
| 11 | 8.575 | 6.595 |
| 13 | 8.583 | 6.595 |
| 15 | 8.596 | 6.603 |
| 17 | 8.629 | 6.620 |
| 19 | 8.647 | 6.639 |
| 21 | 8.677 | 6.659 |
| 23 | 8.711 | 6.692 |
| 25 | 8.738 | 6.717 |
| 27 | 8.761 | 6.736 |
| 29 | 8.773 | 6.748 |
| 31 | 8.810 | 6.778 |

### Linear Regularization Sweep (Ridge, Lasso & ElasticNet, 5-Fold CV)

| Regularization Configuration | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |
| :--- | ---: | ---: |
| Ridge (alpha=0.1) | 4.905 | 3.684 |
| Ridge (alpha=1.0) | 4.905 | 3.684 |
| Ridge (alpha=10.0) | 4.905 | 3.684 |
| Lasso (alpha=0.01) | 4.902 | 3.680 |
| Lasso (alpha=0.10) | 4.935 | 3.702 |
| Lasso (alpha=0.50) | 5.589 | 4.262 |
| ElasticNet (alpha=0.05, l1=0.3) | 5.142 | 3.889 |
| ElasticNet (alpha=0.05, l1=0.7) | 4.988 | 3.753 |
| ElasticNet (alpha=0.20, l1=0.5) | 5.766 | 4.396 |

## 3. Winning Model & Target Verification

- **Selected Production Model:** `Gradient Boosting` saved to `models/eta_pipeline.joblib` (`0.14 MB` < 25 MB limit | SHA-256: `b2ffa451017afd26874d65fe3c04ed2706dd94a8c892fdc30e6b509365f62001`).
- **Baseline vs. Best RMSE:** Reduced from `14.750` min to `5.026` min (**`65.92%` reduction**, exceeding the `>= 30%` requirement).

## 4. Residual Slice Analysis (By City, Distance Band & Missing Distance)

### Slice A: Error by City (Test Set)

| City | Orders | MAE (min) | RMSE (min) | Mean Residual Bias (min) |
| :--- | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 3.62 | 4.82 | +0.06 |
| Delhi | 450 | 3.33 | 4.74 | +0.07 |
| Hyderabad | 426 | 3.62 | 5.10 | +0.08 |
| Mumbai | 525 | 3.62 | 4.81 | +0.09 |
| Pune | 473 | 4.05 | 5.65 | -0.35 |

### Slice B: Error by Distance Band & Missing-Distance Indicator (Test Set)

| Distance Slice | Orders | MAE (min) | RMSE (min) | Mean Residual Bias (min) |
| :--- | ---: | ---: | ---: | ---: |
| Short Distance (<= 3.0 km) | 950 | 2.93 | 3.68 | -0.09 |
| Medium Distance (3.0 - 7.0 km) | 1021 | 3.43 | 4.28 | -0.02 |
| Long Distance (> 7.0 km) | 330 | 4.48 | 5.84 | +0.32 |
| Distance Missing (Imputed) | 91 | 10.57 | 13.92 | -0.34 |

## 5. Two-Method Feature Importance Comparison (Gain/Impurity vs. Permutation)

| Rank | Tree Gain/Impurity Feature | Gain Share | Raw Feature (Permutation) | RMSE Increase (min) |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `num__distance_km` | 0.6305 | `distance_km` | +9.823 (+/-0.164) |
| 2 | `num__prep_time_min` | 0.1446 | `prep_time_min` | +3.283 (+/-0.056) |
| 3 | `num__dist_x_load` | 0.0792 | `weather` | +2.600 (+/-0.079) |
| 4 | `cat__weather_heavy_rain` | 0.0634 | `dist_x_load` | +1.377 (+/-0.057) |
| 5 | `cat__weather_rain` | 0.0250 | `is_dinner_peak` | +0.934 (+/-0.026) |
| 6 | `num__is_dinner_peak` | 0.0229 | `order_hour` | +0.264 (+/-0.019) |
| 7 | `num__avg_prep_min` | 0.0124 | `avg_prep_min` | +0.192 (+/-0.013) |
| 8 | `num__order_hour` | 0.0072 | `rider_load` | +0.077 (+/-0.009) |
| 9 | `num__rider_load` | 0.0031 | `rider_load_was_missing` | +0.019 (+/-0.003) |
| 10 | `num__avg_order_value_inr` | 0.0021 | `prep_time_min_was_missing` | +0.016 (+/-0.002) |
