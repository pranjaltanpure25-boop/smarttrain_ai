"""Data loading, validation, cleaning, and synthetic data generation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp", "route_id", "stop_id", "vehicle_id", "direction",
    "scheduled_arrival", "actual_arrival", "delay_seconds",
    "travel_time_seconds", "weather_condition", "temperature",
    "rainfall", "is_holiday",
]


def generate_synthetic_data(
    output_path: str | Path = "data/raw/synthetic_transit_data.csv",
    days: int = 180,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=days * 24 * 12, freq="5min")
    rows = []
    routes = ["R101", "R202", "R303", "R404"]
    stops = {route: [f"{route}-S{i}" for i in range(1, 6)] for route in routes}
    for i, ts in enumerate(timestamps):
        route = routes[i % len(routes)]
        stop = stops[route][(i // len(routes)) % len(stops[route])]
        vehicle = f"{route}-V{1 + ((i // 12) % 4)}"
        hour = ts.hour + ts.minute / 60
        rush = 1.0 if 7 <= hour <= 9 or 16 <= hour <= 19 else 0.15
        weekly = 1.0 + (0.25 if ts.dayofweek >= 5 else 0)
        weather = rng.choice(["Clear", "Rain", "Fog", "Snow"], p=[0.68, 0.20, 0.08, 0.04])
        rainfall = float(rng.gamma(2, 1.2) if weather == "Rain" else rng.random() * 0.2)
        temperature = 20 + 8 * np.sin((ts.dayofyear - 20) * 2 * np.pi / 365) + rng.normal(0, 2)
        holiday = int(ts.dayofyear % 30 == 0)
        base_delay = 45 + rush * 180 * weekly + rng.normal(0, 35)
        weather_effect = {"Clear": 0, "Rain": 90, "Fog": 60, "Snow": 180}[weather]
        vehicle_effect = 12 * (int(vehicle[-1]) - 1)
        delay = max(0, base_delay + weather_effect + vehicle_effect + rng.normal(0, 30))
        scheduled = ts
        actual = scheduled + pd.to_timedelta(delay, unit="s")
        travel = max(240, 900 + rush * 180 + rainfall * 20 + rng.normal(0, 70))
        rows.append({
            "timestamp": ts, "route_id": route, "stop_id": stop, "vehicle_id": vehicle,
            "direction": "Outbound" if i % 2 == 0 else "Inbound",
            "scheduled_arrival": scheduled, "actual_arrival": actual,
            "delay_seconds": round(delay), "travel_time_seconds": round(travel),
            "weather_condition": weather, "temperature": round(temperature, 1),
            "rainfall": round(rainfall, 2), "is_holiday": holiday,
        })
    df = pd.DataFrame(rows)
    df.loc[rng.choice(len(df), size=int(len(df) * 0.015), replace=False), "temperature"] = np.nan
    df.loc[rng.choice(len(df), size=int(len(df) * 0.01), replace=False), "weather_condition"] = np.nan
    df.loc[rng.choice(len(df), size=int(len(df) * 0.02), replace=False), "delay_seconds"] = np.nan
    df = df.drop_duplicates()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


def load_transit_data(
    csv_path: str | Path | None = None,
    allow_synthetic: bool = True,
) -> tuple[pd.DataFrame, bool]:
    if csv_path is not None:
        path = Path(csv_path)
    else:
        candidate = Path("data/raw/synthetic_transit_data.csv")
        path = candidate if candidate.exists() else (None)
    if path is not None and path.exists():
        df = pd.read_csv(path)
        is_synthetic = "synthetic" in path.name.lower()
    elif allow_synthetic:
        df = generate_synthetic_data()
        is_synthetic = True
    else:
        raise FileNotFoundError("No transit CSV dataset was found")
    validate_columns(df)
    return df, is_synthetic


def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def preprocess_data(
    df: pd.DataFrame,
    output_path: str | Path = "data/processed/cleaned_transit_data.csv",
) -> tuple[pd.DataFrame, dict]:
    validate_columns(df)
    original_rows = len(df)
    quality = {"original_rows": original_rows, "missing_before": df.isna().sum().to_dict()}
    df = df.copy()
    for col in ["timestamp", "scheduled_arrival", "actual_arrival"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df = df.drop_duplicates()
    df = df.dropna(subset=["timestamp", "route_id", "stop_id", "vehicle_id"])
    numeric = ["delay_seconds", "travel_time_seconds", "temperature", "rainfall", "is_holiday"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["weather_condition"] = df["weather_condition"].fillna("Unknown")
    df["delay_seconds"] = df.groupby(["route_id", "stop_id"], observed=True)["delay_seconds"].transform(
        lambda s: s.fillna(s.median())
    )
    df["delay_seconds"] = df["delay_seconds"].fillna(df["delay_seconds"].median())
    df["travel_time_seconds"] = df.groupby(["route_id", "stop_id"], observed=True)["travel_time_seconds"].transform(
        lambda s: s.fillna(s.median())
    )
    df["travel_time_seconds"] = df["travel_time_seconds"].fillna(df["travel_time_seconds"].median())
    df["temperature"] = df["temperature"].interpolate(method="linear").fillna(df["temperature"].median())
    df["rainfall"] = df["rainfall"].fillna(0)
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df = df[(df["delay_seconds"] >= 0) & (df["travel_time_seconds"] > 0)]

    for col in ["delay_seconds", "travel_time_seconds"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = df[col].clip(q1 - 3 * iqr, q3 + 3 * iqr)

    df = df.sort_values(["route_id", "stop_id", "timestamp"])
    df["timestamp"] = df["timestamp"].dt.floor("5min")
    resampled_frames = []
    missing_intervals = {}
    for keys, group in df.groupby(["route_id", "stop_id"], observed=True):
        group = group.set_index("timestamp").sort_index()
        full = group.resample("5min")
        count = full.size()
        missing_count = int(count.eq(0).sum())
        missing_intervals[f"{keys[0]}|{keys[1]}"] = missing_count
        resampled = pd.DataFrame(index=full.size().index)
        for col in ["route_id", "stop_id", "vehicle_id", "direction", "weather_condition"]:
            resampled[col] = group[col].ffill().reindex(resampled.index)
        for col in ["delay_seconds", "travel_time_seconds", "temperature", "rainfall", "is_holiday"]:
            resampled[col] = group[col].resample("5min").mean().interpolate(method="time").ffill().bfill()
        resampled = resampled.dropna(subset=["delay_seconds"])
        resampled_frames.append(resampled.reset_index())
    df = pd.concat(resampled_frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["timestamp", "route_id", "stop_id"]).reset_index(drop=True)

    quality.update({
        "rows_after_cleaning": len(df),
        "rows_removed": original_rows - len(df),
        "missing_after": df.isna().sum().to_dict(),
        "missing_intervals": missing_intervals,
    })
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    (reports / "missing_values_report.json").write_text(
        json.dumps(quality["missing_before"], indent=2), encoding="utf-8"
    )
    (reports / "data_quality_report.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    summary = df.describe(include="all").transpose().to_json()
    (reports / "dataset_summary.json").write_text(summary, encoding="utf-8")
    return df, quality
