import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def build_customer_features(orders_df, customers_df):
    agg = orders_df.groupby("customer_id").agg(
        order_count=("order_id", "count"),
        total_spend=("order_value_inr", "sum"),
        avg_order_value=("order_value_inr", "mean"),
        avg_items=("items", "mean"),
        avg_distance=("distance_km", "mean"),
        avg_delivery_min=("delivery_time_min", "mean"),
        cancel_rate=("cancelled", "mean"),
    ).reset_index()

    cust = customers_df.merge(agg, on="customer_id", how="left")
    fill_zero = ["order_count", "total_spend", "avg_order_value", "avg_items", "avg_distance", "avg_delivery_min", "cancel_rate"]
    for c in fill_zero:
        cust[c] = cust[c].fillna(0.0)

    num_cols = [c for c in cust.select_dtypes(include=[np.number]).columns if c != "is_value_outlier"]
    return cust, num_cols


def run_segmentation(cust_df, num_cols, k_range=range(2, 9), seed=42):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust_df[num_cols])

    k_scores = []
    best_k = 4
    best_sil = -1.0

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        k_scores.append({"k": int(k), "inertia": float(km.inertia_), "silhouette": sil})
        if sil > best_sil:
            best_sil = sil
            best_k = int(k)

    # Fit final KMeans (use best_k if >= 3 else 4 for clear business segments)
    final_k = best_k if best_k >= 3 else 4
    final_km = KMeans(n_clusters=final_k, n_init=15, random_state=seed)
    cust_out = cust_df.copy()
    cust_out["cluster"] = final_km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_scaled)
    cust_out["pca_1"] = coords[:, 0]
    cust_out["pca_2"] = coords[:, 1]

    return cust_out, k_scores, pca.explained_variance_ratio_, final_k


def detect_anomalies(orders_df, truth_df, seed=42):
    anomaly_ids = set(truth_df["order_id"].astype(str))
    y_true = orders_df["order_id"].astype(str).isin(anomaly_ids).astype(int).to_numpy()
    contam = float(np.clip(y_true.mean(), 0.01, 0.20))

    feat_cols = ["order_value_inr", "items", "distance_km", "prep_time_min", "rider_load", "delivery_time_min"]
    X = StandardScaler().fit_transform(orders_df[feat_cols])

    # Method 1: Isolation Forest
    iso = IsolationForest(n_estimators=150, contamination=contam, random_state=seed)
    iso_pred = (iso.fit_predict(X) == -1).astype(int)
    iso_score = -iso.score_samples(X)  # higher = more anomalous

    # Method 2: Multivariate Z-score / IQR rule
    z_max = np.max(np.abs(X), axis=1)
    z_thresh = float(np.quantile(z_max, 1.0 - contam))
    z_pred = (z_max >= z_thresh).astype(int)

    def _metrics(y_t, y_p, scores):
        return {
            "precision": float(precision_score(y_t, y_p, zero_division=0)),
            "recall": float(recall_score(y_t, y_p, zero_division=0)),
            "f1": float(f1_score(y_t, y_p, zero_division=0)),
            "pr_auc": float(average_precision_score(y_t, scores)),
            "flagged": int(y_p.sum()),
        }

    return {
        "n_orders": len(orders_df),
        "true_anomalies": int(y_true.sum()),
        "isolation_forest": _metrics(y_true, iso_pred, iso_score),
        "zscore_rule": _metrics(y_true, z_pred, z_max),
    }


def resolve_interaction_cols(df):
    cols = list(df.columns)
    user_col = "customer_id" if "customer_id" in cols else ("user_id" if "user_id" in cols else cols[0])
    item_col = "restaurant_id" if "restaurant_id" in cols else ("item_id" if "item_id" in cols else cols[1])
    rem = [c for c in cols if c not in (user_col, item_col)]
    rating_col = rem[0] if rem else None
    return user_col, item_col, rating_col


class ItemCFRecommender:
    def __init__(self, top_neighbors=10):
        self.top_neighbors = top_neighbors
        self.user_item = None
        self.item_means = None
        self.item_sim = None
        self.global_popular = None
        self.global_mean = 3.5
        self.rest_meta = None
        self.user_col = "customer_id"
        self.item_col = "restaurant_id"

    def fit(self, interactions_df, restaurants_df):
        u_col, i_col, r_col = resolve_interaction_cols(interactions_df)
        self.user_col = u_col
        self.item_col = i_col

        df = interactions_df.copy()
        if r_col is None:
            r_col = "_implicit_rating"
            df[r_col] = 1.0

        self.global_mean = float(df[r_col].mean())
        mat = df.pivot_table(
            index=u_col, columns=i_col, values=r_col, aggfunc="mean"
        )
        self.user_item = mat

        # Item mean ratings for mean-centered Item-CF
        self.item_means = mat.mean(axis=0).fillna(self.global_mean)

        # Adjusted cosine / Pearson item similarity on centered ratings
        centered = mat.sub(self.item_means, axis=1).fillna(0.0)
        sim = cosine_similarity(centered.T)
        np.fill_diagonal(sim, 0.0)
        self.item_sim = pd.DataFrame(sim, index=mat.columns, columns=mat.columns)

        pop = df.groupby(i_col)[r_col].agg(["count", "mean"])
        pop["score"] = pop["mean"] * np.log1p(pop["count"])
        self.global_popular = pop.sort_values("score", ascending=False).index.tolist()
        self.rest_meta = restaurants_df.set_index("restaurant_id").to_dict(orient="index")
        return self

    def predict_rating(self, customer_id, restaurant_id):
        if self.user_item is None or restaurant_id not in self.user_item.columns:
            return float(self.global_mean)
        item_mu = float(self.item_means.get(restaurant_id, self.global_mean))
        if customer_id not in self.user_item.index:
            return item_mu

        user_vec = self.user_item.loc[customer_id].dropna()
        if len(user_vec) == 0:
            return item_mu

        sims = self.item_sim.loc[restaurant_id, user_vec.index]
        top_sims = sims[sims > 0].nlargest(self.top_neighbors)
        if len(top_sims) == 0:
            return item_mu

        rel_ratings = user_vec.loc[top_sims.index]
        rel_means = self.item_means.loc[top_sims.index]
        pred = item_mu + float(np.dot(top_sims.values, (rel_ratings - rel_means).values) / np.abs(top_sims.values).sum())
        return float(np.clip(pred, 1.0, 5.0))

    def recommend(self, customer_id, k=5, exclude_seen=True):
        if self.user_item is None or customer_id not in self.user_item.index:
            recs = self.global_popular[:k]
            return [
                {"restaurant_id": r, "score": round(float(self.item_means.get(r, self.global_mean)), 4), **self.rest_meta.get(r, {})}
                for r in recs
            ]

        user_vec = self.user_item.loc[customer_id]
        seen = set(user_vec.dropna().index)

        scores = {}
        for item_id in self.user_item.columns:
            if exclude_seen and item_id in seen:
                continue
            scores[item_id] = self.predict_rating(customer_id, item_id)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [
            {"restaurant_id": rid, "score": round(sc, 4), **self.rest_meta.get(rid, {})}
            for rid, sc in ranked
        ]