import json
import os
import time
from datetime import datetime, timezone
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from guardrails.input_guard import redact_pii, validate_input
from guardrails.output_guard import sanitize_output
from src.features import build_feature_frame
from src.support_assistant import HybridPolicyRAG, TicketTriageClassifier

app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")

# Load static metadata & trained artifacts at startup
restaurants_df = pd.read_csv("data/restaurants.csv")
customers_df = pd.read_csv("data/customers.csv")
tickets_df = pd.read_csv("data/tickets.csv")

eta_model = joblib.load("models/eta_pipeline.joblib")
cancel_art = joblib.load("models/cancel_pipeline.joblib")
cancel_model = cancel_art["pipeline"]
cancel_thresh = float(cancel_art["threshold"])
recommender = joblib.load("models/recommender.joblib")

rag_assistant = HybridPolicyRAG("data/help_center.json")
triage_model = TicketTriageClassifier(tickets_df)


def _log_event(endpoint, payload, response_summary, latency_ms):
    os.makedirs("logs", exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "latency_ms": round(latency_ms, 2),
        "input": redact_pii(json.dumps(payload, default=str)),
        "output": redact_pii(json.dumps(response_summary, default=str)),
    }
    with open("logs/predictions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

class OrderRequest(BaseModel):
    order_id: str = "ORD_LIVE_001"
    customer_id: int | str = 1
    restaurant_id: int | str = 1
    city: str = "Bengaluru"
    order_ts: str = "2026-04-15 20:15"
    items: int = Field(default=2, ge=1)
    order_value_inr: float = Field(default=450.0, gt=0)
    distance_km: float = Field(default=4.2, gt=0)
    prep_time_min: float = Field(default=16.0, gt=0)
    rider_load: float = Field(default=0.65, ge=0)
    weather: str = "clear"
    payment_mode: str = "UPI"
    promo_used: int = Field(default=0, ge=0, le=1)


class TicketRequest(BaseModel):
    ticket_text: str


class SupportAskRequest(BaseModel):
    question: str
    top_k: int = 3


def _order_to_features(req: OrderRequest) -> pd.DataFrame:
    row = req.model_dump()
    if pd.api.types.is_integer_dtype(restaurants_df["restaurant_id"]):
        digits = "".join(ch for ch in str(row["restaurant_id"]) if ch.isdigit())
        row["restaurant_id"] = int(digits) if digits else int(restaurants_df["restaurant_id"].iloc[0])
    if pd.api.types.is_integer_dtype(customers_df["customer_id"]):
        digits = "".join(ch for ch in str(row["customer_id"]) if ch.isdigit())
        row["customer_id"] = int(digits) if digits else int(customers_df["customer_id"].iloc[0])

    row["delivery_time_min"] = 0.0
    row["cancelled"] = 0
    row["refund_issued"] = 0
    row["is_value_outlier"] = 0
    df = pd.DataFrame([row])
    feat_df = build_feature_frame(df, restaurants_df, customers_df)

    expected_cols = getattr(eta_model, "feature_names_in_", None)
    if expected_cols is not None:
        for col in expected_cols:
            if col not in feat_df.columns:
                feat_df[col] = 0
        feat_df = feat_df[list(expected_cols)]
    return feat_df

@app.get("/")
def root():
    return {
        "service": "Zomato Order Intelligence API",
        "version": "1.0.0",
        "endpoints": [
            "GET /",
            "GET /info",
            "GET /health",
            "POST /predict/eta",
            "POST /predict/cancel",
            "POST /recommend/{customer_id}",
            "POST /support/triage",
            "POST /support/ask",
        ],
    }


@app.get("/info")
def info():
    return {
        "project": "zomato-order-intelligence",
        "eta_model": "XGBRegressor (models/eta_pipeline.joblib)",
        "cancel_model": f"{cancel_art['model_name']} (models/cancel_pipeline.joblib)",
        "cancel_threshold": cancel_thresh,
        "cost_matrix_inr": {"false_negative": 120, "false_positive": 15},
        "recommender": "ItemCFRecommender (models/recommender.joblib)",
        "rag_index": "Hybrid TF-IDF + BM25 RRF (models/rag_index.joblib)",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": {
            "eta": "models/eta_pipeline.joblib",
            "cancel": cancel_art["model_name"],
            "cancel_threshold": cancel_thresh,
            "recommender": "ItemCFRecommender",
            "rag_docs": len(rag_assistant.docs),
        },
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    X = _order_to_features(req)
    pred_min = float(eta_model.predict(X)[0])
    res = {"order_id": req.order_id, "predicted_eta_min": pred_min}
    _log_event("/predict/eta", req.model_dump(), res, (time.perf_counter() - t0) * 1000.0)
    return res


@app.post("/predict/cancel")
@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    X = _order_to_features(req)
    prob = float(cancel_model.predict_proba(X)[0, 1])
    high_risk = bool(prob >= cancel_thresh)
    res = {
        "order_id": req.order_id,
        "cancel_probability": prob,
        "threshold": cancel_thresh,
        "high_risk": high_risk,
        "recommended_action": "Send proactive ETA buffer & retention voucher" if high_risk else "Standard dispatch",
    }
    _log_event("/predict/cancel", req.model_dump(), res, (time.perf_counter() - t0) * 1000.0)
    return res


@app.post("/recommend/{customer_id}")
def recommend_restaurants(customer_id: str, top_k: int = 5):
    t0 = time.perf_counter()
    recs = recommender.recommend(customer_id, k=top_k, exclude_seen=True)
    res = {"customer_id": customer_id, "recommendations": recs}
    _log_event("/recommend", {"customer_id": customer_id, "top_k": top_k}, {"count": len(recs)}, (time.perf_counter() - t0) * 1000.0)
    return res


@app.post("/support/triage")
def triage_ticket(req: TicketRequest):
    t0 = time.perf_counter()
    clean_text = redact_pii(req.ticket_text)
    category = triage_model.predict_few_shot(clean_text)
    res = {"category": category, "redacted_ticket": clean_text}
    _log_event("/support/triage", {"ticket_text": req.ticket_text}, res, (time.perf_counter() - t0) * 1000.0)
    return res


@app.post("/support/ask")
def ask_support(req: SupportAskRequest):
    t0 = time.perf_counter()
    out = rag_assistant.answer(req.question, top_k=req.top_k)
    res = {
        "blocked": out["blocked"],
        "guard_reason": out["guard_reason"],
        "answer": out["answer"],
        "citations": out["citations"],
    }
    _log_event("/support/ask", req.model_dump(), res, (time.perf_counter() - t0) * 1000.0)
    return res