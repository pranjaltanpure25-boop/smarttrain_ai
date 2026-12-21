from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.identifier_utils import identifier_key, identifier_options

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDENTIFIER_COLUMNS = ("route_id", "stop_id", "vehicle_id", "direction")


def load_cleaned_data(path: str | Path | None = None) -> pd.DataFrame:
    fallback_used = False
    if path is None:
        path = PROJECT_ROOT / "data/processed/cleaned_transit_data.csv"
        if not path.exists():
            path = PROJECT_ROOT / "data/deployment_sample.csv"
            fallback_used = True
    else:
        path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "No cleaned dataset is available. Run run_project.py or include data/deployment_sample.csv."
        )
    data = pd.read_csv(path, low_memory=False)
    required = {"timestamp", *IDENTIFIER_COLUMNS, "delay_seconds"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Cleaned transit data is missing required columns: {missing}")
    original_rows = len(data)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["delay_seconds"] = pd.to_numeric(data["delay_seconds"], errors="coerce")
    valid_delay = data["delay_seconds"].map(
        lambda value: pd.notna(value) and np.isfinite(value)
    )
    data = data.loc[data["timestamp"].notna() & valid_delay].copy()
    data.attrs["invalid_records_dropped"] = original_rows - len(data)
    data.attrs["deployment_sample_used"] = fallback_used
    return data


def get_identifier_options(data: pd.DataFrame, column: str) -> list:
    if column not in data.columns:
        return []
    return identifier_options(data[column].tolist())


def filter_identifier(data: pd.DataFrame, column: str, selected) -> pd.DataFrame:
    if column not in data.columns:
        return data.iloc[0:0]
    selected_key = identifier_key(selected)
    mask = data[column].map(
        lambda value: False if pd.isna(value) else identifier_key(value) == selected_key
    )
    return data.loc[mask]


def load_comparison(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else PROJECT_ROOT / "results/metrics/model_comparison.csv"
    if not path.exists():
        return pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])
    comparison = pd.read_csv(path)
    required = {"Model", "MAE", "RMSE", "R2"}
    if not required.issubset(comparison.columns):
        return pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])
    comparison = comparison.loc[:, ["Model", "MAE", "RMSE", "R2"]].copy()
    for column in ("MAE", "RMSE", "R2"):
        comparison[column] = pd.to_numeric(comparison[column], errors="coerce")
    return comparison.dropna(subset=["Model", "MAE", "RMSE", "R2"])


def load_dataset_metadata() -> dict:
    path = PROJECT_ROOT / "reports" / "dataset_metadata.json"
    if path.exists():
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(metadata, dict):
                return metadata
        except (OSError, json.JSONDecodeError):
            pass
    synthetic_path = PROJECT_ROOT / "data/raw/synthetic_transit_data.csv"
    sample_path = PROJECT_ROOT / "data/deployment_sample.csv"
    return {
        "source": "synthetic" if synthetic_path.exists() or sample_path.exists() else "unknown",
        "is_synthetic": synthetic_path.exists() or sample_path.exists(),
    }
