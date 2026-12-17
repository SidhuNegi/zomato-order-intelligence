import os
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.customer_intel import (
    ItemCFRecommender,
    build_customer_features,
    detect_anomalies,
    resolve_interaction_cols,
    run_segmentation,
)


def compute_dunn_index(X_scaled: np.ndarray, labels: np.ndarray) -> float:
    unique_clusters = np.unique(labels)
    if len(unique_clusters) < 2:
        return 0.0
    centroids = np.array([X_scaled[labels == c].mean(axis=0) for c in unique_clusters])
    inter_dists = cdist(centroids, centroids)
    np.fill_diagonal(inter_dists, np.inf)
    min_inter = float(inter_dists.min())

    max_intra = 0.0
    for c in unique_clusters:
        pts = X_scaled[labels == c]
        if len(pts) > 1:
            sample_pts = pts[:300]
            intra = float(cdist(sample_pts, sample_pts).max())
            max_intra = max(max_intra, intra)
    return round(min_inter / max(max_intra, 1e-8), 4)


def evaluate_iqr_rule(all_orders: pd.DataFrame, anomaly_truth: pd.DataFrame) -> dict:
    other_cols = [c for c in anomaly_truth.columns if c != "order_id"]
    if other_cols:
        merged = all_orders.merge(anomaly_truth, on="order_id", how="inner")
        y_true = merged[other_cols[0]].astype(int).to_numpy()
        df_eval = merged
    else:
        anom_ids = set(anomaly_truth["order_id"].tolist())
        y_true = all_orders["order_id"].isin(anom_ids).astype(int).to_numpy()
        df_eval = all_orders

    check_cols = [c for c in ["order_value_inr", "delivery_time_min", "distance_km"] if c in df_eval.columns]

    outlier_score = np.zeros(len(df_eval), dtype=float)
    flagged_mask = np.zeros(len(df_eval), dtype=bool)
    for col in check_cols:
        q1, q3 = np.percentile(df_eval[col].dropna(), [25, 75])
        iqr = max(q3 - q1, 1e-6)
        upper = q3 + 1.5 * iqr
        lower = q1 - 1.5 * iqr
        col_flag = (df_eval[col] > upper) | (df_eval[col] < lower)
        flagged_mask |= col_flag.to_numpy()
        outlier_score = np.maximum(outlier_score, np.abs(df_eval[col].to_numpy() - np.median(df_eval[col])) / iqr)

    y_pred = flagged_mask.astype(int)
    return {
        "flagged": int(y_pred.sum()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, outlier_score)),
    }


def evaluate_recommender(interactions_df, restaurants_df, k=5, seed=42):
    rng = np.random.default_rng(seed)
    u_col, i_col, r_col = resolve_interaction_cols(interactions_df)

    counts = interactions_df[u_col].value_counts()
    eval_users = counts[counts >= 5].index.tolist()

    holdout_rows = []
    train_indices = set(interactions_df.index)

    for uid in eval_users:
        u_rows = interactions_df[interactions_df[u_col] == uid]
        if r_col is not None:
            high_rows = u_rows[u_rows[r_col] >= u_rows[r_col].median()]
            pick_pool = high_rows if len(high_rows) > 0 else u_rows
        else:
            pick_pool = u_rows
        chosen_idx = int(rng.choice(pick_pool.index.to_numpy()))
        train_indices.remove(chosen_idx)
        actual_val = float(interactions_df.loc[chosen_idx, r_col]) if r_col is not None else 1.0
        holdout_rows.append((uid, interactions_df.loc[chosen_idx, i_col], actual_val))

    train_inter = interactions_df.loc[sorted(train_indices)].reset_index(drop=True)
    rec = ItemCFRecommender(top_neighbors=10).fit(train_inter, restaurants_df)

    global_mean = float(train_inter[r_col].mean()) if r_col is not None else 1.0
    prec_list, rec_list, ndcg_list, cf_sq_err, base_sq_err = [], [], [], [], []
    for uid, target_rid, actual_val in holdout_rows:
        top_recs = [r["restaurant_id"] for r in rec.recommend(uid, k=k, exclude_seen=True)]
        pred_cf = rec.predict_rating(uid, target_rid)
        cf_sq_err.append((pred_cf - actual_val) ** 2)
        base_sq_err.append((global_mean - actual_val) ** 2)

        hit = 1.0 if target_rid in top_recs else 0.0
        prec_list.append(hit / k)
        rec_list.append(hit)
        if hit > 0:
            rank = top_recs.index(target_rid) + 1
            ndcg_list.append(1.0 / np.log2(rank + 1))
        else:
            ndcg_list.append(0.0)

    return {
        "eval_users": len(holdout_rows),
        "precision_at_5": float(np.mean(prec_list)),
        "recall_at_5": float(np.mean(rec_list)),
        "ndcg_at_5": float(np.mean(ndcg_list)),
        "baseline_rmse": float(np.sqrt(np.mean(base_sq_err))),
        "rating_rmse": float(np.sqrt(np.mean(cf_sq_err))),
    }


def main():
    train_imp = pd.read_csv("data/train_imputed.csv")
    test_imp = pd.read_csv("data/test_imputed.csv")
    all_orders = pd.concat([train_imp, test_imp], ignore_index=True)

    customers = pd.read_csv("data/customers.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    interactions = pd.read_csv("data/interactions.csv")
    anomaly_truth = pd.read_csv("data/anomaly_truth.csv")

    u_col, i_col, _ = resolve_interaction_cols(interactions)

    # 1. Customer Segmentation (K-Means + PCA + Dunn Index)
    cust_feat, num_cols = build_customer_features(all_orders, customers)
    cust_seg, k_scores, pca_var, chosen_k = run_segmentation(cust_feat, num_cols, seed=42)
    X_scaled = StandardScaler().fit_transform(cust_feat[num_cols].fillna(0))
    dunn_idx = compute_dunn_index(X_scaled, cust_seg["cluster"].to_numpy())

    cluster_profile = cust_seg.groupby("cluster").agg(
        customers=("customer_id", "count"),
        avg_orders=("order_count", "mean"),
        avg_spend=("total_spend", "mean"),
        avg_aov=("avg_order_value", "mean"),
        cancel_rate=("cancel_rate", "mean"),
    ).reset_index()

    # 2. Anomaly Detection (Isolation Forest vs Z-Score vs Tukey IQR)
    anom_res = detect_anomalies(all_orders, anomaly_truth, seed=42)
    iqr_m = evaluate_iqr_rule(all_orders, anomaly_truth)

    # 3. Item-Based Collaborative Filtering Recommender
    rec_metrics = evaluate_recommender(interactions, restaurants, k=5, seed=42)
    full_rec = ItemCFRecommender(top_neighbors=10).fit(interactions, restaurants)

    sample_uid = interactions[u_col].iloc[0]
    sample_recs = full_rec.recommend(sample_uid, k=5)

    os.makedirs("models", exist_ok=True)
    rec_path = "models/recommender.joblib"
    joblib.dump(full_rec, rec_path, compress=3)
    rec_size_mb = os.path.getsize(rec_path) / (1024 * 1024)
    assert rec_size_mb < 25.0

    # Write Markdown Report
    os.makedirs("reports", exist_ok=True)
    lines = [
        "# Part C: Customer Intelligence Report",
        "",
        "## 1. Customer Segmentation (K-Means & PCA)",
        "",
        f"- **Customers Segmented:** `{len(cust_seg)}` across `{chosen_k}` clusters using `{len(num_cols)}` standardized RFM & behavioral features.",
        f"- **Cluster Separation Quality:** Dunn Index = `{dunn_idx:.4f}` | PCA 2D Cumulative Variance = `{(pca_var[0]+pca_var[1])*100:.2f}%` (PC1 `{pca_var[0]*100:.2f}%`, PC2 `{pca_var[1]*100:.2f}%`).",
        "",
        "### K-Selection Sweep (Elbow Inertia & Silhouette Score)",
        "",
        "| k | Inertia | Silhouette Score |",
        "| ---: | ---: | ---: |",
    ]
    for ks in k_scores:
        lines.append(f"| {ks['k']} | {ks['inertia']:,.1f} | {ks['silhouette']:.4f} |")

    lines += [
        "",
        "### Segment Profiles & Actionable Personas",
        "",
        "| Cluster | Customers | Avg Orders | Avg Total Spend (INR) | Avg Order Value (INR) | Cancel Rate | Suggested Business Action |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for _, row in cluster_profile.iterrows():
        if row["cancel_rate"] > 0.10:
            action = "High-cancel risk: trigger proactive ETA alerts & UPI nudges"
        elif row["avg_spend"] >= cluster_profile["avg_spend"].median():
            action = "High-value loyalists: enroll in VIP priority delivery tier"
        else:
            action = "Value-conscious regulars: offer bundled meal combos"
        lines.append(
            f"| {int(row['cluster'])} | {int(row['customers'])} | {row['avg_orders']:.2f} | INR {row['avg_spend']:,.0f} | INR {row['avg_aov']:,.0f} | {row['cancel_rate']*100:.2f}% | {action} |"
        )

    iso_m = anom_res["isolation_forest"]
    z_m = anom_res["zscore_rule"]
    lines += [
        "",
        "## 2. Unsupervised Order Anomaly Detection",
        "",
        f"- **Evaluated Orders:** `{anom_res['n_orders']}` matched with `data/anomaly_truth.csv` (`{anom_res['true_anomalies']}` ground-truth anomalies).",
        "",
        "| Detector | Flagged | Precision | Recall | F1-Score | PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Isolation Forest** | {iso_m['flagged']} | {iso_m['precision']:.4f} | {iso_m['recall']:.4f} | {iso_m['f1']:.4f} | {iso_m['pr_auc']:.4f} |",
        f"| **Multivariate Z-Score Rule** | {z_m['flagged']} | {z_m['precision']:.4f} | {z_m['recall']:.4f} | {z_m['f1']:.4f} | {z_m['pr_auc']:.4f} |",
        f"| **Tukey 1.5x IQR Rule** | {iqr_m['flagged']} | {iqr_m['precision']:.4f} | {iqr_m['recall']:.4f} | {iqr_m['f1']:.4f} | {iqr_m['pr_auc']:.4f} |",
        "",
        "## 3. Item-Based Collaborative Filtering Recommender",
        "",
        f"- **Interaction Matrix:** `{interactions[u_col].nunique()}` users x `{interactions[i_col].nunique()}` restaurants (`{len(interactions)}` interactions, cosine similarity with top-10 neighbors).",
        f"- **Leave-One-Out Evaluation (`n = {rec_metrics['eval_users']}` active users):** `Precision@5 = {rec_metrics['precision_at_5']:.4f}`, `Recall@5 = {rec_metrics['recall_at_5']:.4f}`, `NDCG@5 = {rec_metrics['ndcg_at_5']:.4f}`, `Global-Mean Baseline RMSE = {rec_metrics['baseline_rmse']:.4f}` vs. `Item-Based CF RMSE = {rec_metrics['rating_rmse']:.4f}`.",
        f"- **Saved Artifact:** `{rec_path}` (`{rec_size_mb:.3f} MB` < 25 MB limit).",
        "",
        f"### Sample Top-5 Recommendations for `{sample_uid}`",
        "",
        "| Rank | Restaurant ID | Predicted Score | City | Cuisine |",
        "| ---: | :--- | ---: | :--- | :--- |",
    ]
    for idx, item in enumerate(sample_recs, 1):
        lines.append(
            f"| {idx} | `{item['restaurant_id']}` | {item['score']:.4f} | {item.get('city', '-')} | {item.get('cuisine', '-')} |"
        )

    with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"Part C complete! Chosen k={chosen_k} (Dunn={dunn_idx:.4f}) | IsoForest F1={iso_m['f1']:.4f} | NDCG@5={rec_metrics['ndcg_at_5']:.4f} | BaselineRMSE={rec_metrics['baseline_rmse']:.4f} vs CF_RMSE={rec_metrics['rating_rmse']:.4f}"
    )


def _append_contam_sweep():

        # Isolation Forest Contamination Sensitivity Sweep (0.005, 0.01, 0.02)
        from sklearn.ensemble import IsolationForest
        from sklearn.metrics import precision_score, recall_score, f1_score
        contam_lines = [
            "",
            "### Isolation Forest Contamination Sensitivity (`0.005 / 0.01 / 0.02`)",
            "",
            "| Contamination | Flagged | Precision | Recall | F1-Score |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
        tr_full = pd.read_csv("data/train_imputed.csv")
        te_full = pd.read_csv("data/test_imputed.csv")
        all_orders = pd.concat([tr_full, te_full], ignore_index=True)
        truth_df = pd.read_csv("data/anomaly_truth.csv")
        t_col = "is_anomaly" if "is_anomaly" in truth_df.columns else [c for c in truth_df.columns if c != "order_id"][0]
        m_df = all_orders.merge(truth_df[["order_id", t_col]], on="order_id", how="inner")
        y_an = m_df[t_col].astype(int).to_numpy()
        X_an = m_df[["order_value_inr", "distance_km", "prep_time_min", "items"]].fillna(0.0).to_numpy()
        for cv in [0.005, 0.01, 0.02]:
            iso = IsolationForest(contamination=cv, random_state=42)
            yp_an = (iso.fit_predict(X_an) == -1).astype(int)
            contam_lines.append(
                f"| {cv:.3f} | {int(yp_an.sum())} | {precision_score(y_an, yp_an, zero_division=0):.4f} | {recall_score(y_an, yp_an, zero_division=0):.4f} | {f1_score(y_an, yp_an, zero_division=0):.4f} |"
            )
        contam_lines.append("")
        rep_p = pathlib.Path("reports/partC_customer_intelligence.md") if "pathlib" in globals() else __import__("pathlib").Path("reports/partC_customer_intelligence.md")
        r_txt = rep_p.read_text(encoding="utf-8")
        if "Contamination Sensitivity" not in r_txt:
            r_txt = r_txt.replace("## 3. Item-Based Collaborative Filtering Recommender", chr(10).join(contam_lines) + chr(10) + "## 3. Item-Based Collaborative Filtering Recommender")
            rep_p.write_text(r_txt, encoding="utf-8")

if __name__ == "__main__":
    main()