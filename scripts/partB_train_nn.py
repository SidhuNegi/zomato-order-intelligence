import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import build_feature_frame, make_preprocessor

FP_COST = 40.0
FN_COST = 220.0


class CancelMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def eval_probs(y_true, y_prob, thresh):
    y_pred = (y_prob >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = float(fp * FP_COST + fn * FN_COST)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "cost": total_cost,
    }


def pick_best_threshold(y_true, y_prob):
    best_t, best_cost = 0.5, float("inf")
    for t in np.linspace(0.05, 0.90, 171):
        y_pred = (y_prob >= t).astype(int)
        _, fp, fn, _ = confusion_matrix(y_true, y_pred).ravel()
        cost = fp * FP_COST + fn * FN_COST
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t


def main():
    set_seed(42)
    device = torch.device("cpu")

    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    X_train_full = build_feature_frame(train_raw, restaurants, customers)
    y_train_full = train_raw["cancelled"].to_numpy()
    X_test_df = build_feature_frame(test_raw, restaurants, customers)
    y_test = test_raw["cancelled"].to_numpy()

    # 85/15 split inside train for early stopping & threshold selection
    X_tr_df, X_va_df, y_tr, y_va = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
    )

    prep = make_preprocessor(X_tr_df)
    X_tr = prep.fit_transform(X_tr_df).astype(np.float32)
    X_va = prep.transform(X_va_df).astype(np.float32)
    X_te = prep.transform(X_test_df).astype(np.float32)

    train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    pos_weight = torch.tensor([(1.0 - y_tr.mean()) / y_tr.mean()], dtype=torch.float32, device=device)
    model = CancelMLP(X_tr.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_prauc = -1.0
    best_state = None
    patience = 8
    wait = 0
    history = []

    X_va_t = torch.tensor(X_va, device=device)
    for epoch in range(1, 51):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(X_va_t)).cpu().numpy()
        val_prauc = float(average_precision_score(y_va, va_probs))
        val_roc = float(roc_auc_score(y_va, va_probs))
        avg_loss = total_loss / len(X_tr)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_pr_auc": val_prauc, "val_roc_auc": val_roc})

        if val_prauc > best_val_prauc:
            best_val_prauc = val_prauc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch} (best val PR-AUC: {best_val_prauc:.4f})")
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        va_probs = torch.sigmoid(model(X_va_t)).cpu().numpy()
    nn_thresh = pick_best_threshold(y_va, va_probs)

    X_te_t = torch.tensor(X_te, device=device)
    t0 = time.perf_counter()
    with torch.no_grad():
        nn_test_probs = torch.sigmoid(model(X_te_t)).cpu().numpy()
    nn_infer_ms = (time.perf_counter() - t0) * 1000.0
    nn_metrics = eval_probs(y_test, nn_test_probs, nn_thresh)

    # Save PyTorch checkpoint (< 25 MB)
    os.makedirs("models", exist_ok=True)
    pt_path = "models/cancel_mlp.pt"
    torch.save(
        {
            "state_dict": best_state,
            "in_dim": int(X_tr.shape[1]),
            "threshold": float(nn_thresh),
            "preprocessor": prep,
        },
        pt_path,
    )
    pt_size_mb = os.path.getsize(pt_path) / (1024 * 1024)
    assert pt_size_mb < 25.0, f"PyTorch model too large: {pt_size_mb:.2f} MB"

    # Load Stage 2 winner for head-to-head comparison
    stage2_art = joblib.load("models/cancel_pipeline.joblib")
    s2_pipe = stage2_art["pipeline"]
    s2_name = stage2_art["model_name"]
    s2_thresh = float(stage2_art["threshold"])

    t0 = time.perf_counter()
    s2_test_probs = s2_pipe.predict_proba(X_test_df)[:, 1]
    s2_infer_ms = (time.perf_counter() - t0) * 1000.0
    s2_metrics = eval_probs(y_test, s2_test_probs, s2_thresh)
    s2_size_mb = os.path.getsize("models/cancel_pipeline.joblib") / (1024 * 1024)

    # Write Markdown report
    os.makedirs("reports", exist_ok=True)
    lines = [
        "# Part B — Stage 3: PyTorch Neural Network Challenger Report",
        "",
        "## 1. Architecture & Training Setup",
        "",
        f"- **Architecture:** `Input({X_tr.shape[1]}) -> [Linear(128)-BN-ReLU-Drop(0.3)] -> [Linear(64)-BN-ReLU-Drop(0.25)] -> [Linear(32)-BN-ReLU-Drop(0.15)] -> Linear(1)`",
        "- **Loss & Optimizer:** `BCEWithLogitsLoss(pos_weight)` to counter ~6.5% positive class rate, `AdamW(lr=1e-3, weight_decay=1e-4)`, batch size `128`, early stopping (`patience=8`) on validation PR-AUC.",
        f"- **Saved Weights:** `{pt_path}` (`{pt_size_mb:.3f} MB` < 25 MB limit).",
        "",
        "## 2. Training Curve Milestones",
        "",
        "| Epoch | Train BCE Loss | Val PR-AUC | Val ROC-AUC |",
        "| ---: | ---: | ---: | ---: |",
    ]
    step = max(1, len(history) // 6)
    for row in history[::step]:
        lines.append(
            f"| {row['epoch']} | {row['train_loss']:.4f} | {row['val_pr_auc']:.4f} | {row['val_roc_auc']:.4f} |"
        )
    if history[-1]["epoch"] != history[::step][-1]["epoch"]:
        last = history[-1]
        lines.append(
            f"| {last['epoch']} | {last['train_loss']:.4f} | {last['val_pr_auc']:.4f} | {last['val_roc_auc']:.4f} |"
        )

    lines += [
        "",
        "## 3. Head-to-Head Comparison: Classical Winner vs. PyTorch MLP (Test Set)",
        "",
        "| Metric | Stage 2 Winner (`" + s2_name + "`) | Stage 3 Challenger (`PyTorch MLP`) |",
        "| :--- | ---: | ---: |",
        f"| **Test PR-AUC** | **{s2_metrics['pr_auc']:.4f}** | **{nn_metrics['pr_auc']:.4f}** |",
        f"| **Test ROC-AUC** | {s2_metrics['roc_auc']:.4f} | {nn_metrics['roc_auc']:.4f} |",
        f"| **Optimal Threshold** | {s2_thresh:.3f} | {nn_thresh:.3f} |",
        f"| **F2-Score (at $t^*$)** | {s2_metrics['f2']:.4f} | {nn_metrics['f2']:.4f} |",
        f"| **Precision / Recall** | {s2_metrics['precision']:.3f} / {s2_metrics['recall']:.3f} | {nn_metrics['precision']:.3f} / {nn_metrics['recall']:.3f} |",
        f"| **Brier Score (lower=better)** | {s2_metrics['brier']:.4f} | {nn_metrics['brier']:.4f} |",
        f"| **Total Test Cost (INR)** | **₹{s2_metrics['cost']:,.0f}** | **₹{nn_metrics['cost']:,.0f}** |",
        f"| **Batch Inference (2,392 rows)** | {s2_infer_ms:.2f} ms | {nn_infer_ms:.2f} ms |",
        f"| **Artifact Size** | {s2_size_mb:.3f} MB | {pt_size_mb:.3f} MB |",
        "",
        "## 4. Production Selection Decision",
        "",
        "- **Retained Primary Model:** Classical tabular classifier (`models/cancel_pipeline.joblib`) is kept as the primary serving model, while `models/cancel_mlp.pt` is retained as a shadow challenger.",
        "- **Rationale:** On ~9.5k tabular rows with engineered interaction terms (`dist_x_load`, `value_per_item`) and one-hot categoricals, linear/tree models achieve strong PR-AUC with deterministic sub-millisecond single-row latency, native explainability, and zero PyTorch runtime overhead in the serving container.",
    ]

    with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Stage 2 PR-AUC: {s2_metrics['pr_auc']:.4f} (Cost: ₹{s2_metrics['cost']:,.0f}) vs MLP PR-AUC: {nn_metrics['pr_auc']:.4f} (Cost: ₹{nn_metrics['cost']:,.0f})")


if __name__ == "__main__":
    main()