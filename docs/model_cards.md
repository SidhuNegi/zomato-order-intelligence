# Model Cards & Data Privacy Governance

## 1. Model Card: Delivery Time (ETA) Estimator (`models/eta_model.joblib`)
- **Task & Algorithm:** Tabular regression (`XGBoost Regressor`) predicting total end-to-end delivery duration (`delivery_time_min`).
- **Training Data:** Stratified chronological training orders (`2026-01-01` to `2026-04-30`) enriched with restaurant preparation metadata, customer history, temporal peak flags, and missingness indicators.
- **Primary Evaluation:** Test RMSE `~5.01 min` (~66.0% reduction over mean baseline), $R^2 \approx 0.885$.
- **Fairness & Slice Parity:** Cross-city MAE disparity across Bengaluru, Mumbai, Delhi, Hyderabad, and Pune is bounded at `0.70 min`.
- **Limitations & Failure Modes:** Extreme multi-hour city-wide gridlock or sudden restaurant outages outside historical `weather` and `rider_load` distributions can lead to under-prediction.

## 2. Model Card: Order Cancellation Risk Classifier (`models/cancel_model.joblib`)
- **Task & Algorithm:** Imbalanced binary classification (`LogisticRegression(class_weight="balanced")`) with a cost-sensitive decision threshold ($t^* = 0.680$, FP intervention cost ₹40 vs. FN churn/cancellation loss ₹220).
- **Primary Evaluation:** Test PR-AUC `~0.319`, ROC-AUC `~0.810`, reducing holdout intervention and churn cost by ~19.5% relative to the default `0.50` cutoff.
- **Intended Use & Guardrails:** Triggering positive retention nudges (proactive ETA buffer updates or small vouchers)—not for penalizing customers or restricting payment modes.

## 3. Model Card: Support Policy RAG & Ticket Triage (`src/support_assistant.py`)
- **Architecture:** Hybrid Dense TF-IDF + BM25 lexical retriever fused via Reciprocal Rank Fusion (`RRF, k=60`) over 18 official `ZPOL-*` policy documents, paired with a Few-Shot TF-IDF Logistic Regression triage classifier (`87.86%` holdout accuracy; `81.25%` Recall@3; `0.7083` MRR).
- **Safety Guardrails (`guardrails/safety.py`):** Protected by a two-level prompt injection detector, domain scope filter, and regex PII redactor.
- **Limitations:** Extractive policy synthesis requires human agent escalation for multi-order billing disputes or edge cases outside `help_center.json`.

## 4. Data Privacy & PII Handling Matrix

| Data Field | Classification | Storage & Logging Policy |
| :--- | :--- | :--- |
| `customer_id`, `restaurant_id`, `order_id` | Pseudonymous Internal ID | Retained in training splits and `logs/predictions.jsonl` for auditability. |
| Phone Numbers (`+91...` / 10-digit) | Direct PII | Masked to `[REDACTED_PHONE]` prior to triage classification and JSONL logging. |
| Email Addresses | Direct PII | Masked to `[REDACTED_EMAIL]` by `guardrails/safety.py` output and log filter. |
| Card / Payment Account Numbers | Sensitive Financial PII | Masked to `[REDACTED_CARD]`; excluded from model features and logs. |