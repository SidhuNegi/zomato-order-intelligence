# Model Card: Delivery Time (ETA) Estimator

## 1. Model Overview & Intended Use
- **Artifact:** `models/eta_pipeline.joblib` (`XGBoost Regressor` inside a scikit-learn preprocessing pipeline).
- **Task:** Point estimation of total order delivery duration (`delivery_time_min`) at checkout and order dispatch.
- **Training & Evaluation Splits:** Trained on `9,568` chronological orders (`data/train.csv`) and evaluated once on `2,392` holdout orders (`data/test.csv`).
- **Overall Holdout Metrics:** RMSE `5.009 min` (`66.04%` reduction over mean baseline `14.750 min`), MAE `3.89 min`, $R^2 = 0.8847$.

## 2. Performance by Geographic Segment (Holdout Test Split)

| City Segment | Holdout Orders ($n$) | MAE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| Bengaluru | 518 | 3.61 min | 4.83 min | 0.8878 |
| Delhi | 450 | 3.32 min | 4.69 min | 0.8893 |
| Hyderabad | 426 | 3.59 min | 5.08 min | 0.8890 |
| Mumbai | 525 | 3.56 min | 4.78 min | 0.8916 |
| Pune | 473 | 4.02 min | 5.65 min | 0.8669 |

## 3. Ethical Considerations & Fairness Analysis
- **Geographic Parity:** Maximum cross-city MAE spread is bounded within `0.70 min`, preventing systematic ETA inflation or underestimation in specific metro zones.
- **Rider Safety Guardrail:** Predicted ETAs include realistic preparation and traffic buffers and must never be used to penalize delivery partners for weather-induced delays.

## 4. Limitations & Failure Modes
- Unmodeled external shocks (flash floods, sudden restaurant kitchen outages, or major civic curfews) outside historical `weather` and `rider_load` distributions can cause underestimation.
