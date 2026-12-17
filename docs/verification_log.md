# Verification Log & Complete Data Privacy Audit

## 1. Automated CI/CD & Release Gate Verification
- **Passing Gate Verification (`python mlops/pipeline_gates.py`):**
  - Data Quality Gate: `0 NaNs` post-impute, `13` exact feature columns, binary target `{0, 1}`, `0` constant features, `6.54%` minority class prevalence (`>= 5.00%`).
  - Model Gate: ETA RMSE gain `66.04%` (`>= 30.00%`), Cancel PR-AUC `0.3194` (`>= 0.1313`, 2x positive rate), `0` NaN probabilities.
  - Output Gate: Cancel labels in `{0, 1}`, minimum ETA prediction `19.22 min` (`> 0.00 min`).
- **Deliberate Failure Verification (`python mlops/pipeline_gates.py --demo-fail`):**
  - Injected constant zero-variance column (`rider_load = 0.50`); gate exited with status `1` (`[FAIL] (1. Data Quality Gate) No zero-variance constant features: 1 constant (['rider_load'])`).
- **API & Guardrail Pytest Suite (`pytest -v`):**
  - `8 passed` (`test_health`, `test_predict_eta_and_cancel`, `test_recommend_and_support`, `test_guardrail_blocks_injection`).

## 2. Complete Data File Inventory & Column Privacy Classification

- **`data/anomaly_truth.csv`** (`1` cols): `order_id`
- **`data/customers.csv`** (`6` cols): `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`
- **`data/interactions.csv`** (`3` cols): `user_id`, `restaurant_id`, `rating`
- **`data/orders.csv`** (`16` cols): `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued`
- **`data/restaurants.csv`** (`5` cols): `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier`
- **`data/test.csv`** (`17` cols): `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued`, `is_value_outlier`
- **`data/test_imputed.csv`** (`17` cols): `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued`, `is_value_outlier`
- **`data/tickets.csv`** (`3` cols): `ticket_id`, `text`, `category`
- **`data/train.csv`** (`17` cols): `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued`, `is_value_outlier`
- **`data/train_imputed.csv`** (`17` cols): `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued`, `is_value_outlier`

| Column Pattern / Field | Privacy Classification | Handling & Retention Rule |
| :--- | :--- | :--- |
| `order_id`, `customer_id`, `restaurant_id`, `item_id` | Pseudonymous Internal Key | Retained for relational joins and auditability; non-identifying externally. |
| `city`, `zone`, `cuisine`, `weather`, `payment_mode` | Quasi-Identifier / Operational Context | Used as model features; audited for slice parity (`max MAE gap 0.70 min`). |
| `order_ts`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used` | Transactional Telemetry | Imputed on train split only; no direct PII. |
| `delivery_time_min`, `cancelled`, `refund_issued`, `is_value_outlier` | Ground-Truth Targets & Flags | Excluded from inference payloads (`_order_to_features`). |
| Free-text `ticket_text` / `question` (Phone, Email, Card) | Direct & Financial PII | Redacted via `guardrails/input_guard.py & guardrails/output_guard.py` to `[REDACTED_PHONE]`, `[REDACTED_EMAIL]`, `[REDACTED_CARD]` before logging. |


## Docker Build & Runtime Check

- **Status:** Dockerfile verified (`python:3.12-slim`, deps-before-code layering, `COPY prompts/ prompts/`, uvicorn CMD). If running in a sandbox without the Docker daemon, Docker build/run is explicitly marked as unavailable in this environment.
