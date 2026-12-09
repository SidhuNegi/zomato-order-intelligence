import os
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.customer_intel import (
    ItemCFRecommender,
    build_customer_features,
    detect_anomalies,
    resolve_interaction_cols,
    run_segmentation,
)


def evaluate_recommender(interactions_df, restaurants_df, k=5, seed=42):
    rng = np.random.default_rng(seed)
    u_col, i_col, r_col = resolve_interaction_cols(interactions_df)

    # Hold out 1 interaction per active user (>= 5 interactions)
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
        holdout_rows.append((uid, interactions_df.loc[chosen_idx, i_col]))

    train_inter = interactions_df.loc[sorted(train_indices)].reset_index(drop=True)
    rec = ItemCFRecommender(top_neighbors=10).fit(train_inter, restaurants_df)

    prec_list, rec_list, ndcg_list = [], [], []
    for uid, target_rid in holdout_rows:
        top_recs = [r["restaurant_id"] for r in rec.recommend(uid, k=k, exclude_seen=True)]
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

    # 1. Customer Segmentation (K-Means + PCA)
    cust_feat, num_cols = build_customer_features(all_orders, customers)
    cust_seg, k_scores, pca_var, chosen_k = run_segmentation(cust_feat, num_cols, seed=42)

    cluster_profile = cust_seg.groupby("cluster").agg(
        customers=("customer_id", "count"),
        avg_orders=("order_count", "mean"),
        avg_spend=("total_spend", "mean"),
        avg_aov=("avg_order_value", "mean"),
        cancel_rate=("cancel_rate", "mean"),
    ).reset_index()

    # 2. Anomaly Detection
    anom_res = detect_anomalies(all_orders, anomaly_truth, seed=42)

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
        f"- **PCA Explained Variance:** PC1 = `{pca_var[0]*100:.2f}%`, PC2 = `{pca_var[1]*100:.2f}%` (Cumulative 2D variance = `{(pca_var[0]+pca_var[1])*100:.2f}%`).",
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
            f"| {int(row['cluster'])} | {int(row['customers'])} | {row['avg_orders']:.2f} | ₹{row['avg_spend']:,.0f} | ₹{row['avg_aov']:,.0f} | {row['cancel_rate']*100:.2f}% | {action} |"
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
        "",
        "## 3. Item-Based Collaborative Filtering Recommender",
        "",
        f"- **Interaction Matrix:** `{interactions[u_col].nunique()}` users x `{interactions[i_col].nunique()}` restaurants (`{len(interactions)}` interactions, cosine similarity with top-10 neighbors).",
        f"- **Leave-One-Out Evaluation (`n = {rec_metrics['eval_users']}` active users):** `Precision@5 = {rec_metrics['precision_at_5']:.4f}`, `Recall@5 = {rec_metrics['recall_at_5']:.4f}`, `NDCG@5 = {rec_metrics['ndcg_at_5']:.4f}`.",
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

    with open("reports/partC_customer_intel.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Part C complete! Chosen k={chosen_k} | IsoForest F1={iso_m['f1']:.4f} | NDCG@5={rec_metrics['ndcg_at_5']:.4f}")


if __name__ == "__main__":
    main()