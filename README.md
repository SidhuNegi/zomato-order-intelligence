# Zomato Order Intelligence — End-to-End ML & GenAI Capstone

An end-to-end Order Intelligence system built in Python for food-delivery operations—covering data auditing, leakage-free tabular modeling, customer segmentation and recommendations, a guardrailed Hybrid RAG support assistant, FastAPI serving, MLOps drift/release gates, and responsible AI governance.

---

## Architecture & Free-Path Design Choices

- **Tabular Models (Part B):** Selected `XGBoost Regressor` (`models/eta_model.joblib`) for non-linear delivery ETA prediction (`5.009 min` test RMSE, `66.04%` improvement over baseline) and class-balanced `LogisticRegression` (`models/cancel_model.joblib`) tuned at cost-optimal threshold $t^* = 0.680$ (FP ₹40 vs. FN ₹220, cutting test cost from ₹31,360 to ₹25,260), benchmarked against a PyTorch MLP challenger (`models/cancel_mlp.pt`).
- **Customer Intelligence & Recommendations (Part C):** Built K-Means ($k=4$) RFM customer segmentation, Isolation Forest anomaly detection (`F1 = 0.9000`), and Item-based Collaborative Filtering (`models/recommender.joblib`, `NDCG@5 = 0.0501`).
- **Zero-Cost Local Hybrid RAG & Triage (Part D):** Implemented a deterministic, zero-API-cost retrieval pipeline combining sublinear TF-IDF cosine similarity and BM25 lexical scoring via Reciprocal Rank Fusion (`RRF, k=60`) over 18 `ZPOL-*` policy documents, paired with a Few-Shot TF-IDF Logistic Regression triage classifier and two-level regex/heuristic guardrails.
- **Serving & MLOps (Part E):** Built a 6-endpoint FastAPI microservice (`app/main.py`) with PII-redacted JSONL request logging (`logs/predictions.jsonl`), automated release gates (`mlops/pipeline_gates.py`), PSI/KS drift checks (`mlops/monitoring.py`), cross-city fairness slicing, and Docker packaging.

---

## End-to-End Reproduction Commands & Verified Outputs

Run all scripts sequentially from the repository root (`PYTHONPATH=.`):

```bash
# 1. Part A: Data Audit, Cleaning & Leakage-Free Splits
PYTHONPATH=. python scripts/partA_clean_and_audit.py
# Output: Clean rows: 11960 | Train: 9568 | Test: 2392

# 2. Part B: ETA Regression, Cancellation Risk & PyTorch MLP Challenger
PYTHONPATH=. python scripts/partB_train_eta.py
# Output: Saved models/eta_model.joblib (0.16 MB) | RMSE improvement: 66.04%

PYTHONPATH=. python scripts/partB_train_cancel.py
# Output: Saved models/cancel_model.joblib (0.00 MB) | Optimal threshold: 0.680 | Test cost: ₹31,360 -> ₹25,260

PYTHONPATH=. python scripts/partB_train_nn.py
# Output: Stage 2 PR-AUC: 0.3170 (Cost: ₹25,260) vs MLP PR-AUC: 0.3122 (Cost: ₹28,100)

# 3. Part C: Customer Segmentation, Anomaly Detection & Item-CF Recommender
PYTHONPATH=. python scripts/partC_customer_intel.py
# Output: Part C complete! Chosen k=4 | IsoForest F1=0.9000 | NDCG@5=0.0501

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
# Output: 4 passed
```

---

## Key Evaluation Summary

| Component | Model / Method | Primary Metric | Holdout Result |
| :--- | :--- | :--- | :--- |
| **ETA Prediction** | XGBoost Regressor | Test RMSE / Gain | 5.009 min (66.04% improvement) |
| **Cancellation Risk** | Calibrated Logistic Regression | PR-AUC / Cutoff | 0.3194 ($t^* = 0.680$, ₹31,360 → ₹25,260) |
| **Neural Challenger** | PyTorch Tabular MLP | Test PR-AUC | 0.3122 (Test cost ₹28,100) |
| **Customer Intel** | K-Means + IsoForest + Item-CF | Segments / F1 / NDCG@5 | $k=4$ / 0.9000 / 0.0501 |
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