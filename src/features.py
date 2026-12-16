import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DROP_COLS = [
    "order_id", "customer_id", "restaurant_id", "order_ts",
    "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"
]

def build_feature_frame(orders_df, restaurants_df, customers_df):
    df = orders_df.copy()

    # join restaurant and customer metadata without duplicating city
    rest_cols = [c for c in restaurants_df.columns if c != "city"]
    cust_cols = [c for c in customers_df.columns if c != "city"]
    df = df.merge(restaurants_df[rest_cols], on="restaurant_id", how="left")
    df = df.merge(customers_df[cust_cols], on="customer_id", how="left")

    # missingness indicators before imputation
    for col in ["distance_km", "prep_time_min", "rider_load", "weather"]:
        df[f"{col}_was_missing"] = df[col].isna().astype(int)

    # temporal features from order_ts
    ts = pd.to_datetime(df["order_ts"])
    df["order_hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_lunch_peak"] = df["order_hour"].between(12, 14).astype(int)
    df["is_dinner_peak"] = df["order_hour"].between(19, 22).astype(int)
    df["is_peak_hour"] = ((df["is_lunch_peak"] == 1) | (df["is_dinner_peak"] == 1)).astype(int)

    # domain interaction features (safe with NaNs)
    df["dist_x_load"] = df["distance_km"] * df["rider_load"]
    df["value_per_item"] = df["order_value_inr"] / df["items"].clip(lower=1)

    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    return df[feature_cols]


def make_preprocessor(X_sample):
    num_cols = X_sample.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_sample.columns if c not in num_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    