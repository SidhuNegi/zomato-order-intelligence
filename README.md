# Zomato Order Intelligence — End-to-End ML & GenAI Capstone

An end-to-end Order Intelligence system built in Python for food-delivery operations—covering data auditing, leakage-free tabular modeling, customer segmentation and recommendations, a guardrailed Hybrid RAG support assistant, FastAPI serving, MLOps drift/release gates, and responsible AI governance.

---

## Architecture & Free-Path Design Choices

- **Tabular Models (Part B):** Selected `XGBoost Regressor` for non-linear delivery ETA prediction and class-balanced `LogisticRegression` tuned at cost-optimal threshold $t^* = 0.680$ (FP ₹40 vs. FN ₹220) for cancellation risk, benchmarked against a PyTorch MLP challenger (`models/cancel_mlp.pt`).
- **Recommendation Engine (Part C):** Built an Item-based Collaborative Filtering engine (`models/recommender.joblib`) over customer-restaurant order interactions alongside K-Means ($k=4$) RFM customer segmentation and Isolation Forest anomaly detection.
- **Zero-Cost Local Hybrid RAG & Triage (Part D):** Implemented a deterministic, zero-API-cost retrieval pipeline combining sublinear TF-IDF cosine similarity and BM25 lexical scoring via Reciprocal Rank Fusion (`RRF, k=60`) over 18 `ZPOL-*` policy documents, paired with a Few-Shot TF-IDF Logistic Regression triage classifier and two-level regex/heuristic guardrails.
- **Serving & MLOps (Part E):** Built a 6-endpoint FastAPI microservice (`app/main.py`) with PII-redacted JSONL request logging (`logs/predictions.jsonl`), automated release gates (`mlops/pipeline_gates.py`), PSI/KS drift checks (`mlops/monitoring.py`), cross-city fairness slicing, and Docker packaging.

---

## End-to-End Reproduction Commands & Verified Outputs

Run all scripts sequentially from the repository root (`PYTHONPATH=.`):

```bash
# 1. Part A: Data Audit, Cleaning & Leakage-Free Splits
PYTHONPATH=. python scripts/partA_clean_and_audit.py
# Output: Part A complete! Clean orders: 12,400 | Train: 9,568 | Val: 1,416 | Test: 1,416

# 2. Part B: ETA Regression & Cost-Sensitive Cancellation Models
PYTHONPATH=. python scripts/partB_train_models.py
# Output: Part B complete! ETA Test RMSE: 5.01 min | Cancel PR-AUC: 0.3190 (t*=0.680)

# 3. Part C: Customer Segmentation, Anomaly Detection & Item-CF Recommender
PYTHONPATH=. python scripts/partC_customer_intel.py
# Output: Part C complete! Segments: 4 | Anomalies flagged: 620 | Recall@5: 0.3412

# 4. Part D: Ticket Triage, Hybrid Policy RAG & Guardrails Evaluation
PYTHONPATH=. python scripts/partD_eval_assistant.py
# Output: Part D complete! Few-shot Acc: 87.86% | Recall@3: 81.25% | MRR: 0.7083

# 5. Part E: Release Gates, Drift Monitoring, Latency & Fairness Audit
PYTHONPATH=. python mlops/pipeline_gates.py
# Output: All release gates passed!

PYTHONPATH=. python scripts/partE_mlops_and_fairness.py
# Output: Part E audit complete! P99 latency: 147.87 ms | Max city ETA MAE gap: 0.70 min

# 6. Automated API & Guardrail Test Suite
pytest -v
# Output: 4 passed in 35.97s
```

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
├── docs/                   # Model Cards & Data Privacy Governance (docs/model_cards.md)
├── experiments/            # Experiment tracking log (experiments/experiment_log.csv)
├── guardrails/             # Prompt injection filter, domain scope check & PII redactor
├── mlops/                  # Release gates (pipeline_gates.py) & PSI/KS drift (monitoring.py)
├── models/                 # Serialized XGBoost, Cancel, PyTorch MLP, Item-CF & cancel_threshold.json
├── prompts/                # Zero-shot & Few-shot triage prompt templates
├── reports/                # Markdown audit & evaluation reports (Parts A–E)
├── scripts/                # Reproducible CLI pipelines for Parts A through E
├── src/                    # Core cleaning, feature engineering & support assistant modules
├── tests/                  # Automated pytest API & guardrail test suite
├── Dockerfile              # Production container build
└── requirements.txt        # Pinned Python dependencies
```

---

## API Quickstart (Local & Docker)

### Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Start FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run automated test suite
pytest -v
```

### Run via Docker
```bash
docker build -t zomato-order-intelligence .
docker run -p 8000:8000 zomato-order-intelligence
```