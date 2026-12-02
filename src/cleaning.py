import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
TRACK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def _missing_summary(df):
    counts = {c: int(df[c].isna().sum()) for c in TRACK_COLS}
    counts["total_missing"] = sum(counts.values())
    return counts


def clean_orders(df):
    log = []
    df = df.copy()
    log.append({"step": "0. Raw data", "rows": len(df), **_missing_summary(df)})

    # 1. drop exact duplicates
    df = df.drop_duplicates().reset_index(drop=True)
    log.append({"step": "1. Remove duplicates", "rows": len(df), **_missing_summary(df)})

    # 2. clean strings and turn literal "NA" into NaN
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})

    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan, "na": np.nan, "N/A": np.nan})
    log.append({"step": "2. Standardise strings & NA", "rows": len(df), **_missing_summary(df)})

    # 3. parse currency and mixed timestamps
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts = df["order_ts"].astype(str).str.strip()
    slash_mask = ts.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed.loc[~slash_mask] = pd.to_datetime(ts.loc[~slash_mask], format="%Y-%m-%d %H:%M")
    parsed.loc[slash_mask] = pd.to_datetime(ts.loc[slash_mask], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed

    for col in ["distance_km", "prep_time_min", "rider_load", "delivery_time_min"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["items"] = pd.to_numeric(df["items"]).astype(int)
    df["cancelled"] = pd.to_numeric(df["cancelled"]).astype(int)
    log.append({"step": "3. Fix types & dates", "rows": len(df), **_missing_summary(df)})

    # 4. remove impossible values
    keep = (df["items"] >= 1) & (df["distance_km"].isna() | (df["distance_km"] > 0))
    df = df.loc[keep].reset_index(drop=True)
    log.append({"step": "4. Drop impossible rows", "rows": len(df), **_missing_summary(df)})

    # sanity checks
    assert df["order_id"].is_unique
    assert set(df["city"].unique()).issubset(CITIES)
    assert (df["items"] >= 1).all()
    assert (df["distance_km"].dropna() > 0).all()
    assert df["order_ts"].notna().all()
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01")).all()
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59:59")).all()
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])

    return df, log


def split_and_flag_outliers(df, seed=42):
    train, test = train_test_split(
        df, test_size=0.20, random_state=seed, stratify=df["cancelled"]
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    q1 = float(train["order_value_inr"].quantile(0.25))
    q3 = float(train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    train["is_value_outlier"] = ((train["order_value_inr"] < low) | (train["order_value_inr"] > high)).astype(int)
    test["is_value_outlier"] = ((test["order_value_inr"] < low) | (test["order_value_inr"] > high)).astype(int)

    stats = {
        "q1": q1, "q3": q3, "iqr": iqr,
        "low": low, "high": high,
        "train_outliers": int(train["is_value_outlier"].sum()),
        "test_outliers": int(test["is_value_outlier"].sum()),
    }
    return train, test, stats


def impute_train_test(train, test):
    train_imp = train.copy()
    test_imp = test.copy()
    fill_vals = {}

    for col in ["distance_km", "prep_time_min", "rider_load"]:
        med = float(train_imp[col].median())
        fill_vals[col] = med
        train_imp[col] = train_imp[col].fillna(med)
        test_imp[col] = test_imp[col].fillna(med)

    mode_weather = str(train_imp["weather"].mode(dropna=True)[0])
    fill_vals["weather"] = mode_weather
    train_imp["weather"] = train_imp["weather"].fillna(mode_weather)
    test_imp["weather"] = test_imp["weather"].fillna(mode_weather)

    assert train_imp.isna().sum().sum() == 0
    assert test_imp.isna().sum().sum() == 0

    return train_imp, test_imp, fill_vals