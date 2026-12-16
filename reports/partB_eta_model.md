# Part B — Stage 1: Delivery Time (ETA) Regression Report

## 1. Model Comparison (5-Fold CV & Holdout Test Set)

| Model | CV RMSE (min) | CV MAE (min) | Test RMSE (min) | Test MAE (min) | Test $R^2$ | Within ±5 min (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Mean Baseline | 14.555 | 11.447 | 14.750 | 11.362 | -0.0001 | 28.0% |
| Linear Regression | 4.905 | 3.684 | 5.086 | 3.698 | 0.8811 | 74.4% |
| Ridge Regression (alpha=10) | 4.905 | 3.684 | 5.086 | 3.697 | 0.8811 | 74.4% |
| Random Forest | 5.346 | 4.012 | 5.430 | 3.958 | 0.8644 | 71.1% |
| Gradient Boosting | 4.948 | 3.720 | 5.040 | 3.654 | 0.8833 | 75.6% |
| XGBoost Regressor | 4.930 | 3.701 | 5.009 | 3.620 | 0.8847 | 75.6% |

## 2. Winning Model & Target Verification

- **Selected Production Model:** `XGBoost Regressor` saved to `models/eta_pipeline.joblib` (`0.16 MB` < 25 MB limit).
- **Baseline vs. Best RMSE:** Reduced from `14.750` min to `5.009` min (**`66.04%` reduction**, exceeding the `>= 30%` requirement).

## 3. Slice Error Analysis by Weather Condition (Test Set)

| Weather | Orders | MAE (min) | RMSE (min) |
| :--- | ---: | ---: | ---: |
| clear | 1670 | 3.56 | 4.97 |
| heavy_rain | 184 | 3.54 | 4.54 |
| rain | 492 | 3.78 | 5.24 |

## 4. Top 10 Feature Importances

| Rank | Feature | Importance |
| :--- | :--- | ---: |
| 1 | `num__distance_km` | 0.4006 |
| 2 | `cat__weather_clear` | 0.1097 |
| 3 | `num__dist_x_load` | 0.0929 |
| 4 | `num__prep_time_min` | 0.0742 |
| 5 | `cat__weather_heavy_rain` | 0.0587 |
| 6 | `num__is_dinner_peak` | 0.0537 |
| 7 | `num__avg_prep_min` | 0.0277 |
| 8 | `num__rider_load` | 0.0204 |
| 9 | `cat__weather_rain` | 0.0161 |
| 10 | `num__order_hour` | 0.0130 |
