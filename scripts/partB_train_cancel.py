import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import build_feature_frame, make_preprocessor

FP_COST = 40.0   # unnecessary retention coupon / call cost (INR)
FN_COST = 220.0  # unmitigated order cancellation loss (INR)


def eval_binary(y_true, y_prob, thresh=0.5):
    y_pred = (y_prob >= thresh).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def find_optimal_threshold(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.90, 171)
    best_t = 0.50
    best_cost = float("inf")
    sweep_rows = []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        total_cost = fp * FP_COST + fn * FN_COST
        avg_cost = total_cost / len(y_true)
        if total_cost < best_cost:
            best_cost = total_cost
            best_t = float(t)
        if round(float(t) * 100) % 10 == 0:
            sweep_rows.append({
                "threshold": round(float(t), 2),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "total_cost": float(total_cost),
                "cost_per_order": float(avg_cost),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            })

    return best_t, best_cost, sweep_rows


def main():
    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    X_train = build_feature_frame(train_raw, restaurants, customers)
    y_train = train_raw["cancelled"].to_numpy()

    X_test = build_feature_frame(test_raw, restaurants, customers)
    y_test = test_raw["cancelled"].to_numpy()

    pos_rate = float(y_train.mean())
    scale_pos = float((1.0 - pos_rate) / pos_rate)

    candidates = {
        "Dummy Stratified Baseline": DummyClassifier(strategy="stratified", random_state=42),
        "Logistic Regression (balanced)": LogisticRegression(
            class_weight="balanced", max_iter=1000, C=0.5, random_state=42
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=160,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }
    if HAS_XGB:
        candidates["XGBoost (scale_pos_weight)"] = XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
        )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted_pipes = {}

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("prep", make_preprocessor(X_train)),
            ("model", clf),
        ])

        cv_out = cross_validate(
            pipe, X_train, y_train, cv=skf,
            scoring=("average_precision", "roc_auc"),
            n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        test_prob = pipe.predict_proba(X_test)[:, 1]
        m = eval_binary(y_test, test_prob, thresh=0.5)
        fitted_pipes[name] = pipe

        results.append({
            "model": name,
            "cv_pr_auc": float(cv_out["test_average_precision"].mean()),
            "cv_roc_auc": float(cv_out["test_roc_auc"].mean()),
            **m,
        })
        print(f"{name:32s} | CV PR-AUC: {results[-1]['cv_pr_auc']:.4f} | Test PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f}")

    res_df = pd.DataFrame(results)
    non_base = res_df[res_df["model"] != "Dummy Stratified Baseline"].sort_values("pr_auc", ascending=False)
    best_row = non_base.iloc[0]
    best_name = best_row["model"]
    best_pipe = fitted_pipes[best_name]

    # Out-of-fold probabilities on train set to pick threshold without test leakage
    oof_probs = np.zeros(len(y_train))
    for tr_idx, va_idx in skf.split(X_train, y_train):
        fold_pipe = Pipeline([
            ("prep", make_preprocessor(X_train.iloc[tr_idx])),
            ("model", candidates[best_name]),
        ])
        fold_pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_probs[va_idx] = fold_pipe.predict_proba(X_train.iloc[va_idx])[:, 1]

    opt_thresh, _, sweep_rows = find_optimal_threshold(y_train, oof_probs)

    # Evaluate default (0.50) vs optimal business threshold on test set
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    default_metrics = eval_binary(y_test, test_probs, thresh=0.50)
    opt_metrics = eval_binary(y_test, test_probs, thresh=opt_thresh)

    tn0, fp0, fn0, tp0 = confusion_matrix(y_test, (test_probs >= 0.50).astype(int)).ravel()
    cost_default = fp0 * FP_COST + fn0 * FN_COST

    tn1, fp1, fn1, tp1 = confusion_matrix(y_test, (test_probs >= opt_thresh).astype(int)).ravel()
    cost_opt = fp1 * FP_COST + fn1 * FN_COST

    # Calibration curve bins on test set
    frac_pos, mean_pred = calibration_curve(y_test, test_probs, n_bins=5, strategy="quantile")

    # Feature explainability via SHAP (with permutation fallback)
    prep = best_pipe.named_steps["prep"]
    est = best_pipe.named_steps["model"]
    feat_names = prep.get_feature_names_out()
    X_test_trans = prep.transform(X_test)

    explain_method = "SHAP TreeExplainer"
    top_explain = []
    if HAS_SHAP and hasattr(est, "feature_importances_"):
        try:
            explainer = shap.TreeExplainer(est)
            shap_vals = explainer.shap_values(X_test_trans[:600])
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            elif shap_vals.ndim == 3:
                shap_vals = shap_vals[:, :, 1]
            mean_abs = np.abs(shap_vals).mean(axis=0)
            top_idx = np.argsort(mean_abs)[::-1][:10]
            for idx in top_idx:
                corr_dir = np.corrcoef(X_test_trans[:600, idx], shap_vals[:, idx])[0, 1]
                direction = "Increases risk (+)" if corr_dir > 0 else "Decreases risk (-)"
                top_explain.append((feat_names[idx], float(mean_abs[idx]), direction))
        except Exception:
            HAS_SHAP_OK = False
        else:
            HAS_SHAP_OK = True
    else:
        HAS_SHAP_OK = False

    if not HAS_SHAP_OK:
        explain_method = "Permutation Importance (PR-AUC drop)"
        perm = permutation_importance(
            best_pipe, X_test, y_test, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1
        )
        raw_cols = X_test.columns.tolist()
        top_idx = np.argsort(perm.importances_mean)[::-1][:10]
        for idx in top_idx:
            top_explain.append((raw_cols[idx], float(perm.importances_mean[idx]), "Predictive driver"))

    # Save model artifact (< 25 MB)
    os.makedirs("models", exist_ok=True)
    artifact = {
        "pipeline": best_pipe,
        "model_name": best_name,
        "threshold": opt_thresh,
        "fp_cost": FP_COST,
        "fn_cost": FN_COST,
    }
    model_path = "models/cancel_pipeline.joblib"
    joblib.dump(artifact, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    assert size_mb < 25.0, f"Model file too large: {size_mb:.2f} MB"

    # Write Markdown report
    os.makedirs("reports", exist_ok=True)
    lines = [
        "# Part B — Stage 2: Cancellation Risk Classification Report",
        "",
        f"- **Class Imbalance:** Training cancellation rate = `{pos_rate*100:.2f}%` (`scale_pos_weight = {scale_pos:.2f}`).",
        "",
        "## 1. Model Comparison (5-Fold Stratified CV & Holdout Test Set)",
        "",
        "| Model | CV PR-AUC | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | F2 (t=0.5) | Brier Score |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['cv_pr_auc']:.4f} | {r['cv_roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['f2']:.4f} | {r['brier']:.4f} |"
        )

    lines += [
        "",
        "## 2. Business Cost Threshold Optimization",
        "",
        f"- **Cost Assumptions:** False Positive (unnecessary coupon/intervention) = `₹{FP_COST:.0f}` | False Negative (missed cancellation) = `₹{FN_COST:.0f}` (5.5x asymmetric penalty).",
        f"- **Optimal OOF Threshold ($t^*$):** `{opt_thresh:.3f}` (selected on out-of-fold train predictions to prevent test leakage).",
        "",
        "| Operating Point | Threshold | TP | FP | FN | Precision | Recall | F2-Score | Total Test Cost (INR) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Default Cutoff | 0.500 | {tp0} | {fp0} | {fn0} | {default_metrics['precision']:.3f} | {default_metrics['recall']:.3f} | {default_metrics['f2']:.3f} | ₹{cost_default:,.0f} |",
        f"| **Cost-Optimal Cutoff** | **{opt_thresh:.3f}** | **{tp1}** | **{fp1}** | **{fn1}** | **{opt_metrics['precision']:.3f}** | **{opt_metrics['recall']:.3f}** | **{opt_metrics['f2']:.3f}** | **₹{cost_opt:,.0f}** |",
        "",
        "### Threshold Sweep Summary (Train OOF)",
        "",
        "| Threshold | TP | FP | FN | Precision | Recall | Cost / Order (INR) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sw in sweep_rows:
        lines.append(
            f"| {sw['threshold']:.2f} | {sw['tp']} | {sw['fp']} | {sw['fn']} | {sw['precision']:.3f} | {sw['recall']:.3f} | ₹{sw['cost_per_order']:.2f} |"
        )

    lines += [
        "",
        "## 3. Probability Calibration Check (Quantile Bins on Test Set)",
        "",
        "| Quantile Bin | Mean Predicted Prob | Observed Cancel Rate |",
        "| ---: | ---: | ---: |",
    ]
    for b_idx, (mp, fp_rate) in enumerate(zip(mean_pred, frac_pos), 1):
        lines.append(f"| Bin {b_idx} | {mp:.4f} | {fp_rate:.4f} |")

    lines += [
        "",
        f"## 4. Top 10 Cancellation Drivers ({explain_method})",
        "",
        "| Rank | Feature | Mean Impact | Direction |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for rank, (fname, imp_val, direction) in enumerate(top_explain, 1):
        lines.append(f"| {rank} | `{fname}` | {imp_val:.4f} | {direction} |")

    lines += [
        "",
        f"**Saved Artifact:** `{model_path}` (`{size_mb:.2f} MB` < 25 MB limit, winner: `{best_name}`).",
    ]

    with open("reports/partB_cancel_model.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved {model_path} ({size_mb:.2f} MB) | Optimal threshold: {opt_thresh:.3f} | Test cost: ₹{cost_default:,.0f} -> ₹{cost_opt:,.0f}")


if __name__ == "__main__":
    main()