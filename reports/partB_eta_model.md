## 0. Leakage Prevention Register

| Field / Artifact | Leakage Risk | Mitigation Applied |
| :--- | :--- | :--- |
| delivery_time_min | Target variable | Excluded from build_feature_frame(); used strictly as label y. |
| cancelled | Post-order outcome | Excluded from ETA predictors; unavailable at order placement. |
| rider_rating | Post-delivery feedback | Dropped prior to feature engineering. |
| Imputer / Scaler / OHE | Train-test statistic bleed | Fitted strictly inside sklearn Pipeline per CV fold and train split. |
| Entity aggregates | Target/test count leakage | Computed solely from train.csv before merging onto test.csv. |

# Part B — Stage 1: Delivery Time (ETA) Regression Report

## 1. Model Comparison (5-Fold CV & Holdout Test Set)

| Model | CV RMSE (min) | CV MAE (min) | Test RMSE (min) | Test MAE (min) | Test $R^2$ | Within ±5 min (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Mean Baseline | 14.555 | 11.447 | 14.750 | 11.362 | -0.0001 | 28.0% |
| Linear Regression | 4.905 | 3.684 | 5.086 | 3.698 | 0.8811 | 74.4% |
| Ridge Regression (alpha=10) | 4.905 | 3.684 | 5.086 | 3.697 | 0.8811 | 74.4% |
| Random Forest | 5.346 | 4.012 | 5.430 | 3.958 | 0.8644 | 71.1% |
| Gradient Boosting | 4.948 | 3.720 | 5.040 | 3.654 | 0.8833 | 75.6% |
| XGBoost Regressor | 4.930 | 3.701 | 5.003 | 3.629 | 0.8849 | 75.5% |

## 2. Winning Model & Target Verification

- **Selected Production Model:** `XGBoost Regressor` saved to `models/eta_pipeline.joblib` (`0.16 MB` < 25 MB limit).
- **Baseline vs. Best RMSE:** Reduced from `14.750` min to `5.003` min (**`66.08%` reduction**, exceeding the `>= 30%` requirement).

## 3. Slice Error Analysis by Weather Condition (Test Set)

| Weather | Orders | MAE (min) | RMSE (min) |
| :--- | ---: | ---: | ---: |
| clear | 1670 | 3.58 | 4.97 |
| heavy_rain | 184 | 3.60 | 4.58 |
| rain | 492 | 3.76 | 5.21 |

## 4. Top 10 Feature Importances

| Rank | Feature | Importance |
| :--- | :--- | ---: |
| 1 | `num__distance_km` | 0.4010 |
| 2 | `cat__weather_clear` | 0.1091 |
| 3 | `num__dist_x_load` | 0.0879 |
| 4 | `num__prep_time_min` | 0.0748 |
| 5 | `cat__weather_heavy_rain` | 0.0613 |
| 6 | `num__is_dinner_peak` | 0.0545 |
| 7 | `num__avg_prep_min` | 0.0267 |
| 8 | `num__rider_load` | 0.0213 |
| 9 | `cat__weather_rain` | 0.0201 |
| 10 | `num__order_hour` | 0.0124 |

### Non-Parametric & Regularization Sensitivity (5-Fold CV)

| KNN Neighbors (k) | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |
| ---: | ---: | ---: |
| k = 3 | 9.053 | 7.027 |
| k = 7 | 8.538 | 6.569 |
| k = 15 | 8.572 | 6.569 |
| k = 25 | 8.725 | 6.699 |

| Linear Regularization Config | 5-Fold CV RMSE (min) | 5-Fold CV MAE (min) |
| :--- | ---: | ---: |
| Ridge (alpha=0.1) | 4.905 | 3.684 |
| Ridge (alpha=1.0) | 4.905 | 3.684 |
| Ridge (alpha=10.0) | 4.905 | 3.684 |
| Ridge (alpha=100.0) | 4.923 | 3.699 |
| Lasso (alpha=0.05) | 4.906 | 3.680 |
| Lasso (alpha=0.25) | 5.037 | 3.780 |

- **SHAP TreeExplainer Additivity Check (n=100):** PASS (max |expected + sum(SHAP) - pred| = 6.10e-05 < 1e-3)
