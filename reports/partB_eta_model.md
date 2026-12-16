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

- **Preprocessed Design Matrix (`X_train`):** `9568 rows x 43 columns` | **Matrix Rank:** `39` (`full rank = False`) | **Condition Number:** `7849129047893562.00`.
- **Random Forest OOB vs. Validation Check:** OOB RMSE = `5.314 min` (`OOB R2 = 0.8667`) vs. 5-Fold CV RMSE = `5.346 min` and Test RMSE = `5.430 min` (`Test R2 = 0.8644`).

| Model | CV RMSE (min) | CV MAE (min) | Test RMSE (min) | Test MAE (min) | Test $R^2$ | Within +/-5 min (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Mean Baseline | 14.555 | 11.447 | 14.750 | 11.362 | -0.0001 | 28.0% |
| Linear Regression | 4.905 | 3.684 | 5.086 | 3.698 | 0.8811 | 74.4% |
| Ridge Regression (alpha=10) | 4.905 | 3.684 | 5.086 | 3.697 | 0.8811 | 74.4% |
| Random Forest | 5.346 | 4.012 | 5.430 | 3.958 | 0.8644 | 71.1% |
| Gradient Boosting | 4.948 | 3.720 | 5.040 | 3.654 | 0.8833 | 75.6% |
| XGBoost Regressor | 4.930 | 3.701 | 5.003 | 3.629 | 0.8849 | 75.5% |

### KNN Sensitivity Sweep (All 15 Odd $k \in [3, 31]$, 5-Fold CV)

| $k$ | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |
| ---: | ---: | ---: |
| 3 | 9.053 | 7.027 |
| 5 | 8.702 | 6.698 |
| 7 | 8.538 | 6.569 |
| 9 | 8.502 | 6.526 |
| 11 | 8.524 | 6.534 |
| 13 | 8.541 | 6.540 |
| 15 | 8.572 | 6.569 |
| 17 | 8.601 | 6.601 |
| 19 | 8.641 | 6.634 |
| 21 | 8.663 | 6.645 |
| 23 | 8.696 | 6.674 |
| 25 | 8.725 | 6.699 |
| 27 | 8.752 | 6.721 |
| 29 | 8.780 | 6.746 |
| 31 | 8.812 | 6.773 |

### Linear Regularization Sweep (Ridge, Lasso & ElasticNet, 5-Fold CV)

| Regularization Configuration | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |
| :--- | ---: | ---: |
| Ridge (alpha=0.1) | 4.905 | 3.684 |
| Ridge (alpha=1.0) | 4.905 | 3.684 |
| Ridge (alpha=10.0) | 4.905 | 3.684 |
| Lasso (alpha=0.01) | 4.903 | 3.681 |
| Lasso (alpha=0.10) | 4.926 | 3.693 |
| Lasso (alpha=0.50) | 5.383 | 4.057 |
| ElasticNet (alpha=0.05, l1=0.3) | 5.009 | 3.773 |
| ElasticNet (alpha=0.05, l1=0.7) | 4.939 | 3.709 |
| ElasticNet (alpha=0.20, l1=0.5) | 5.419 | 4.106 |

## 3. Winning Model & Target Verification

- **Selected Production Model:** `XGBoost Regressor` saved to `models/eta_pipeline.joblib` (`0.16 MB` < 25 MB limit).
- **Baseline vs. Best RMSE:** Reduced from `14.750` min to `5.003` min (**`66.08%` reduction**, exceeding the `>= 30%` requirement).

## 4. Residual Slice Analysis (By City, Distance Band & Missing Distance)

### Slice A: Error by City (Test Set)

| City | Orders | MAE (min) | RMSE (min) | Mean Residual Bias (min) |
| :--- | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 3.64 | 4.85 | -0.05 |
| Delhi | 450 | 3.32 | 4.69 | +0.14 |
| Hyderabad | 426 | 3.59 | 5.05 | -0.00 |
| Mumbai | 525 | 3.54 | 4.75 | +0.13 |
| Pune | 473 | 4.04 | 5.64 | -0.31 |

### Slice B: Error by Distance Band & Missing-Distance Indicator (Test Set)

| Distance Slice | Orders | MAE (min) | RMSE (min) | Mean Residual Bias (min) |
| :--- | ---: | ---: | ---: | ---: |
| Short Distance (<= 3.0 km) | 950 | 2.91 | 3.64 | -0.07 |
| Medium Distance (3.0 - 7.0 km) | 1021 | 3.44 | 4.29 | -0.06 |
| Long Distance (> 7.0 km) | 330 | 4.41 | 5.83 | +0.39 |
| Distance Missing (Imputed) | 91 | 10.51 | 13.78 | -0.54 |

## 5. Two-Method Feature Importance Comparison (Gain/Impurity vs. Permutation)

| Rank | Tree Gain/Impurity Feature | Gain Share | Raw Feature (Permutation) | RMSE Increase (min) |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `num__distance_km` | 0.4010 | `distance_km` | +9.739 (+/-0.156) |
| 2 | `cat__weather_clear` | 0.1091 | `prep_time_min` | +3.357 (+/-0.058) |
| 3 | `num__dist_x_load` | 0.0879 | `weather` | +2.656 (+/-0.078) |
| 4 | `num__prep_time_min` | 0.0748 | `dist_x_load` | +1.524 (+/-0.068) |
| 5 | `cat__weather_heavy_rain` | 0.0613 | `is_dinner_peak` | +0.556 (+/-0.023) |
| 6 | `num__is_dinner_peak` | 0.0545 | `order_hour` | +0.293 (+/-0.019) |
| 7 | `num__avg_prep_min` | 0.0267 | `avg_prep_min` | +0.184 (+/-0.019) |
| 8 | `num__rider_load` | 0.0213 | `rider_load` | +0.096 (+/-0.010) |
| 9 | `cat__weather_rain` | 0.0201 | `prep_time_min_was_missing` | +0.027 (+/-0.003) |
| 10 | `num__order_hour` | 0.0124 | `rider_load_was_missing` | +0.025 (+/-0.003) |
