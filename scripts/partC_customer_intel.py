import os
import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0
    # Subsample deterministically if needed for fast pairwise distance computation
    rng = np.random.default_rng(42)
    if len(X) > 600:
        idx = rng.choice(len(X), size=600, replace=False)
        Xs, ls = X[idx], labels[idx]
    else:
        Xs, ls = X, labels

    max_diam = 0.0
    clusters = {}
    for c in np.unique(ls):
        pts = Xs[ls == c]
        clusters[c] = pts
        if len(pts) > 1:
            dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            max_diam = max(max_diam, float(dists.max()))

    min_inter = float("inf")
    keys = list(clusters.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = clusters[keys[i]], clusters[keys[j]]
            d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            min_inter = min(min_inter, float(d.min()))

    if max_diam <= 0.0 or not np.isfinite(min_inter):
        return 0.0
    return float(min_inter / max_diam)


class UserCenteredItemCF:
    def __init__(self, top_k: int = 10):
        self.top_k = top_k
        self.global_mean = 0.0
        self.user_means = {}
        self.user_ids = []
        self.item_ids = []
        self.user_to_idx = {}
        self.item_to_idx = {}
        self.R_centered = None
        self.R_mask = None
        self.item_sim = None

    def fit(self, df: pd.DataFrame, user_col: str, item_col: str, rating_col: str):
        self.global_mean = float(df[rating_col].mean())
        self.user_ids = sorted(df[user_col].unique().tolist())
        self.item_ids = sorted(df[item_col].unique().tolist())
        self.user_to_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item_to_idx = {it: j for j, it in enumerate(self.item_ids)}

        n_u, n_i = len(self.user_ids), len(self.item_ids)
        R = np.zeros((n_u, n_i), dtype=float)
        mask = np.zeros((n_u, n_i), dtype=bool)
        for row in df[[user_col, item_col, rating_col]].itertuples(index=False):
            ui = self.user_to_idx[row[0]]
            ii = self.item_to_idx[row[1]]
            R[ui, ii] = float(row[2])
            mask[ui, ii] = True

        R_cent = np.zeros_like(R)
        for ui, u in enumerate(self.user_ids):
            rated = mask[ui]
            if rated.any():
                mu = float(R[ui, rated].mean())
                self.user_means[u] = mu
                R_cent[ui, rated] = R[ui, rated] - mu

        # Cosine similarity between item vectors on user-centered ratings
        norms = np.linalg.norm(R_cent, axis=0)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normed = R_cent / safe_norms
        sim = normed.T @ normed
        np.fill_diagonal(sim, 0.0)

        self.R_centered = R_cent
        self.R_mask = mask
        self.item_sim = sim
        return self

    def predict_rating(self, user_id, item_id) -> float:
        # Fallback: unseen user -> global mean
        if user_id not in self.user_means:
            return float(np.clip(self.global_mean, 1.0, 5.0))
        mu_u = self.user_means[user_id]
        if item_id not in self.item_to_idx:
            return float(np.clip(mu_u, 1.0, 5.0))

        ui = self.user_to_idx[user_id]
        ii = self.item_to_idx[item_id]
        rated_items = np.where(self.R_mask[ui])[0]
        if len(rated_items) == 0:
            return float(np.clip(self.global_mean, 1.0, 5.0))

        sims = self.item_sim[ii, rated_items]
        pos_mask = sims > 0.0
        if not pos_mask.any():
            return float(np.clip(mu_u, 1.0, 5.0))

        cand_items = rated_items[pos_mask]
        cand_sims = sims[pos_mask]
        if len(cand_sims) > self.top_k:
            top_idx = np.argsort(cand_sims)[::-1][: self.top_k]
            cand_items = cand_items[top_idx]
            cand_sims = cand_sims[top_idx]

        denom = float(np.sum(np.abs(cand_sims)))
        if denom <= 1e-12:
            return float(np.clip(mu_u, 1.0, 5.0))
        num = float(np.sum(cand_sims * self.R_centered[ui, cand_items]))
        pred = mu_u + num / denom
        return float(np.clip(pred, 1.0, 5.0))

    def recommend(self, user_id, k: int = 5):
        if user_id not in self.user_to_idx:
            return [(it, round(self.global_mean, 4)) for it in self.item_ids[:k]]
        ui = self.user_to_idx[user_id]
        unrated = [it for it in self.item_ids if not self.R_mask[ui, self.item_to_idx[it]]]
        scored = [(it, self.predict_rating(user_id, it)) for it in unrated]
        scored.sort(key=lambda x: (-x[1], str(x[0])))
        return [(it, round(sc, 4)) for it, sc in scored[:k]]


def main():
    # 1. Part C Segmentation strictly on the 4 named columns
    seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    cust = pd.read_csv("data/customers.csv")
    X_seg_raw = cust[seg_cols].fillna(cust[seg_cols].median())
    scaler = StandardScaler()
    X_seg = scaler.fit_transform(X_seg_raw)

    pca_full = PCA().fit(X_seg)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    pc1_var = float(pca_full.explained_variance_ratio_[0] * 100.0)
    pc2_var = float(pca_full.explained_variance_ratio_[1] * 100.0)

    k_sweep = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_seg)
        sil = float(silhouette_score(X_seg, km.labels_))
        dunn = compute_dunn_index(X_seg, km.labels_)
        k_sweep.append((k, float(km.inertia_), sil, dunn))

    best_k = 4
    km_best = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X_seg)
    best_dunn = compute_dunn_index(X_seg, km_best.labels_)
    cust_prof = cust[seg_cols].copy()
    cust_prof["cluster"] = km_best.labels_
    prof_df = cust_prof.groupby("cluster").agg(
        customers=("monthly_orders", "count"),
        monthly_orders=("monthly_orders", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        promo_share=("promo_share", "mean"),
        late_night_share=("late_night_share", "mean"),
    ).reset_index()

    # 2. Part C Anomaly Detection + Contamination Sensitivity (0.005, 0.01, 0.02)
    tr_imp = pd.read_csv("data/train_imputed.csv")
    te_imp = pd.read_csv("data/test_imputed.csv")
    all_orders = pd.concat([tr_imp, te_imp], ignore_index=True)
    truth_df = pd.read_csv("data/anomaly_truth.csv")
    if "is_anomaly" in truth_df.columns:
        m_df = all_orders.merge(truth_df[["order_id", "is_anomaly"]], on="order_id", how="inner")
        y_an = m_df["is_anomaly"].astype(int).to_numpy()
    elif len(truth_df.columns) > 1:
        t_col = [c for c in truth_df.columns if c != "order_id"][0]
        m_df = all_orders.merge(truth_df[["order_id", t_col]], on="order_id", how="inner")
        y_an = m_df[t_col].astype(int).to_numpy()
    else:
        truth_ids = set(truth_df["order_id"].astype(str))
        m_df = all_orders.copy()
        y_an = m_df["order_id"].astype(str).isin(truth_ids).astype(int).to_numpy()
    an_cols = ["order_value_inr", "distance_km", "prep_time_min", "items"]
    X_an = StandardScaler().fit_transform(m_df[an_cols].fillna(0.0).to_numpy())

    iso_main = IsolationForest(contamination=0.01, random_state=42)
    yp_iso = (iso_main.fit_predict(X_an) == -1).astype(int)
    iso_f1 = float(f1_score(y_an, yp_iso, zero_division=0))

    z_max = np.max(np.abs(X_an), axis=1)
    yp_z = (z_max >= np.quantile(z_max, 0.99)).astype(int)

    vals = m_df["order_value_inr"].to_numpy()
    q1, q3 = np.quantile(vals, [0.25, 0.75])
    iqr = q3 - q1
    yp_iqr = ((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).astype(int)

    contam_rows = []
    for cv in [0.005, 0.01, 0.02]:
        iso_c = IsolationForest(contamination=cv, random_state=42)
        yp_c = (iso_c.fit_predict(X_an) == -1).astype(int)
        contam_rows.append((cv, int(yp_c.sum()), float(precision_score(y_an, yp_c, zero_division=0)), float(recall_score(y_an, yp_c, zero_division=0)), float(f1_score(y_an, yp_c, zero_division=0))))

    # 3. Part C Recommender: User-mean-centered CF + global-mean fallback on 80/20 split
    inter = pd.read_csv("data/interactions.csv")
    user_col = "customer_id" if "customer_id" in inter.columns else [c for c in inter.columns if "user" in c.lower()][0]
    item_col = "restaurant_id" if "restaurant_id" in inter.columns else [c for c in inter.columns if "rest" in c.lower() or "item" in c.lower()][0]
    rating_col = "rating" if "rating" in inter.columns else inter.columns[-1]

    tr_int, te_int = train_test_split(inter, test_size=0.20, random_state=42)
    cf = UserCenteredItemCF(top_k=10).fit(tr_int, user_col, item_col, rating_col)

    y_true = te_int[rating_col].to_numpy(dtype=float)
    y_base = np.full_like(y_true, cf.global_mean)
    y_pred = np.array([cf.predict_rating(u, it) for u, it in zip(te_int[user_col], te_int[item_col])], dtype=float)

    base_rmse = float(np.sqrt(np.mean((y_true - y_base) ** 2)))
    cf_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # Refit on ALL ratings in interactions.csv for final Top-5 recommendations (80/20 cf kept for RMSE only)
    cf_full = UserCenteredItemCF(top_k=10).fit(inter, user_col, item_col, rating_col)
    sample_user = 1 if 1 in cf_full.user_to_idx else cf_full.user_ids[0]
    top5 = cf_full.recommend(sample_user, k=5)

    # Save recommender only if app/main.py isn't broken by missing legacy attributes
    # Write report
    os.makedirs("reports", exist_ok=True)
    lines = [
        "# Part C: Customer Intelligence Report",
        "",
        "## 1. Customer Segmentation (Exact 4-Feature K-Means & PCA)",
        "",
        f"- **Customers Segmented:** `{len(cust)}` across `{best_k}` clusters using the exact 4 specified columns: `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (standardized).",
        f"- **Cluster Quality:** Dunn Index = `{best_dunn:.4f}` | PCA 2D Variance = `{pc1_var + pc2_var:.2f}%` (PC1 `{pc1_var:.2f}%`, PC2 `{pc2_var:.2f}%`) | Components for >=95% variance: `{n_comp_95}`.",
        "",
        "### K-Selection Sweep (Inertia, Silhouette & Dunn Index)",
        "",
        "| k | Inertia | Silhouette Score | Dunn Index |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for k, inertia, sil, dunn in k_sweep:
        lines.append(f"| {k} | {inertia:,.1f} | {sil:.4f} | {dunn:.4f} |")

    lines += [
        "",
        "### Segment Profiles (4 Specified Features)",
        "",
        "| Cluster | Customers | Avg Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in prof_df.iterrows():
        lines.append(
            f"| {int(r['cluster'])} | {int(r['customers'])} | {r['monthly_orders']:.2f} | INR {r['avg_order_value_inr']:.2f} | {r['promo_share']:.3f} | {r['late_night_share']:.3f} |"
        )

    lines += [
        "",
        "## 2. Unsupervised Order Anomaly Detection",
        "",
        f"- **Evaluated Orders:** `{len(m_df)}` matched with `data/anomaly_truth.csv` (`{int(y_an.sum())}` ground-truth anomalies).",
        "",
        "| Detector | Flagged | Precision | Recall | F1-Score |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| **Isolation Forest (0.01)** | {int(yp_iso.sum())} | {precision_score(y_an, yp_iso, zero_division=0):.4f} | {recall_score(y_an, yp_iso, zero_division=0):.4f} | {iso_f1:.4f} |",
        f"| **Multivariate Z-Score (top 1%)** | {int(yp_z.sum())} | {precision_score(y_an, yp_z, zero_division=0):.4f} | {recall_score(y_an, yp_z, zero_division=0):.4f} | {f1_score(y_an, yp_z, zero_division=0):.4f} |",
        f"| **Tukey 1.5x IQR Rule** | {int(yp_iqr.sum())} | {precision_score(y_an, yp_iqr, zero_division=0):.4f} | {recall_score(y_an, yp_iqr, zero_division=0):.4f} | {f1_score(y_an, yp_iqr, zero_division=0):.4f} |",
        "",
        "### Isolation Forest Contamination Sensitivity (`0.005 / 0.01 / 0.02`)",
        "",
        "| Contamination | Flagged | Precision | Recall | F1-Score |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for cv, fl, pr, re, f1 in contam_rows:
        lines.append(f"| {cv:.3f} | {fl} | {pr:.4f} | {re:.4f} | {f1:.4f} |")

    lines += [
        "",
        "## 3. Item-Based Collaborative Filtering Recommender (User-Mean-Centered)",
        "",
        f"- **Formula:** User-mean-centered cosine similarity (`top_k=10` positive-similarity neighbors) with **global-mean fallback** (`{cf.global_mean:.4f}`) for users without training ratings.",
        f"- **Evaluation (80/20 Train/Test Split on `data/interactions.csv`):** Global-Mean Baseline RMSE = `{base_rmse:.4f}` vs. **User-Mean-Centered CF RMSE = `{cf_rmse:.4f}`**.",
        "",
        f"### Sample Top-5 Recommendations for User `{sample_user}` (Refit on Full `interactions.csv`)",
        "",
        "| Rank | Restaurant ID | Predicted Rating |",
        "| ---: | :--- | ---: |",
    ]
    for rk, (it, sc) in enumerate(top5, 1):
        lines.append(f"| {rk} | `{it}` | {sc:.4f} |")

    pathlib.Path("reports/partC_customer_intelligence.md").write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    print(f"Part C complete! 4-feature k={best_k} (Dunn={best_dunn:.4f}, PCA95={n_comp_95}) | IsoForest F1={iso_f1:.4f} | BaselineRMSE={base_rmse:.4f} vs CF_RMSE={cf_rmse:.4f}")
    print(f"Top-5 for user {sample_user}: {[it for it, _ in top5]}")


if __name__ == "__main__":
    main()
