"""Chronological feature engineering with route/stop/vehicle boundaries."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.identifier_utils import identifier_codes, identifier_key

def create_features(
    cleaned_path: str | Path = "data/processed/cleaned_transit_data.csv",
    output_path: str | Path = "data/processed/transit_features.csv",
) -> pd.DataFrame:
    df = pd.read_csv(cleaned_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    group_cols = ["route_id", "stop_id", "vehicle_id"]
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = pd.to_numeric(df["is_holiday"], errors="coerce").fillna(0).astype(int)
    for lag in (1, 2, 3):
        df[f"lag_{lag}"] = df.groupby(group_cols, observed=True, sort=False)["delay_seconds"].shift(lag)
    df["rolling_mean"] = df.groupby(group_cols, observed=True, sort=False)["delay_seconds"].transform(
        lambda s: s.shift(1).rolling(window=6, min_periods=3).mean()
    )
    df["rolling_std"] = df.groupby(group_cols, observed=True, sort=False)["delay_seconds"].transform(
        lambda s: s.shift(1).rolling(window=6, min_periods=3).std()
    )
    for column in ("route_id", "stop_id", "vehicle_id"):
        codes = identifier_codes(df[column].tolist())
        df[f"{column.removesuffix('_id')}_enc"] = df[column].map(
            lambda value: codes.get(identifier_key(value), -1)
        )
    df = df.dropna(subset=["lag_1", "lag_2", "lag_3", "rolling_mean", "rolling_std"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df
