# Zomato Order Intelligence — End-to-End ML & GenAI Capstone

An end-to-end, production-ready Order Intelligence system built in Python for food-delivery operations—covering data auditing, leakage-free tabular modeling, customer segmentation and recommendations, a guardrailed Hybrid RAG support assistant, FastAPI serving, MLOps drift monitoring, and responsible AI governance.

---

## Architecture & Pipeline Overview

1. **Part A — Data Hygiene & Leakage-Free Splits (`src/cleaning.py`, `scripts/partA_clean_and_audit.py`):**
   - Audited and cleaned 8 relational datasets (`12,400` raw orders deduplicated, type-cast, date-normalized, and outlier-flagged).
   - Enforced strict leakage-free train/validation/test partitioning and fit-on-train-only imputation (`data/train_imputed.csv`, `data/test_imputed.csv`).
2. **Part B — Predictive Modeling (`src/features.py`, `scripts/partB_train_models.py`):**
   - **ETA Regression (`models/eta_model.joblib`):** XGBoost Regressor achieving ~66.0% RMSE reduction over baseline.
   - **Cancellation Risk (`models/cancel_model.joblib`):** Class-balanced Logistic Regression tuned with a cost-optimal decision threshold ($t^* = 0.680$) alongside a PyTorch MLP challenger (`models/cancel_mlp.pt`).
3. **Part C — Customer Intelligence & Recommendations (`scripts/partC_customer_intel.py`):**
   - RFM + behavioral K-Means segmentation ($k=4$), Isolation Forest anomaly detection, and Item-based Collaborative Filtering (`models/recommender.joblib`).
4. **Part D — Guardrailed Support Assistant (`src/support_assistant.py`, `guardrails/safety.py`):**
   - **Ticket Triage:** Few-Shot TF-IDF classifier reaching **87.86%** accuracy across 6 support categories.
   - **Policy Q&A:** Hybrid TF-IDF + BM25 RRF retriever over 18 `ZPOL-*` policy documents (**81.25% Recall@3**, **0.7083 MRR**) with 2-level prompt injection defense and regex PII redaction.
5. **Part E — Serving, MLOps & Responsible AI (`app/main.py`, `mlops/monitoring.py`, `docs/model_cards.md`):**
   - 6-endpoint FastAPI microservice with PII-redacted JSONL telemetry (`logs/predictions.jsonl`), automated release gates, PSI/KS drift detection, cross-city fairness audit (`0.70 min` max ETA MAE gap), `pytest` suite, and Docker packaging.

---

## Key Evaluation Summary

| Component | Model / Method | Primary Metric | Holdout Result |
| :--- | :--- | :--- | :--- |
| **ETA Prediction** | XGBoost Regressor | Test RMSE / Gain | ~5.01 min (~66.0% improvement) |
| **Cancellation Risk** | Calibrated Logistic Regression | PR-AUC / Cutoff | ~0.319 ($t^* = 0.680$) |
| **Support Triage** | Few-Shot TF-IDF Classifier | Holdout Accuracy | 87.86% |
| **Policy RAG** | Hybrid Dense + BM25 (RRF) | Recall@3 / MRR | 81.25% / 0.7083 |
| **Serving Latency** | FastAPI (`TestClient`, 100 reqs) | P99 Latency | 147.87 ms (< 150 ms SLA) |
| **Fairness Parity** | 5-City Slice Audit | Max ETA MAE Gap | 0.70 min |

---

## Repository Structure

```text
zomato-order-intelligence/
├── app/                    # FastAPI service (6 endpoints + JSONL PII-safe logging)
├── data/                   # Cleaned datasets, splits, help_center.json, golden_set.json
├── docs/                   # Model Cards & Data Privacy Governance
├── guardrails/             # 2-level prompt injection filter, scope check & PII redactor
├── mlops/                  # PSI & Two-Sample KS drift monitoring utilities
├── models/                 # Serialized XGBoost, Cancel, PyTorch MLP & Item-CF artifacts
├── prompts/                # Zero-shot & Few-shot triage prompt templates
├── reports/                # Markdown audit & evaluation reports (Parts A–E)
├── scripts/                # Reproducible CLI pipelines for Parts A through E
├── src/                    # Core cleaning, feature engineering & support assistant modules
├── tests/                  # Automated pytest API & guardrail test suite
├── Dockerfile              # Production container build
└── requirements.txt        # Pinned Python dependencies
```

---

## Quickstart (Local & Docker)

### Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Run API server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run automated test suite
pytest -v
```

### Run via Docker

```bash
docker build -t zomato-order-intelligence .
docker run -p 8000:8000 zomato-order-intelligence
```