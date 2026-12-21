from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.identifier_utils import identifier_codes, identifier_key, identifier_mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_FEATURES = [
    "hour", "day_of_week", "is_weekend", "is_holiday", "rainfall",
    "temperature", "route_enc", "stop_enc", "vehicle_enc",
    "lag_1", "lag_2", "lag_3", "rolling_mean", "rolling_std",
]


def load_random_forest():
    path = PROJECT_ROOT / "models" / "random_forest.joblib"
    if not path.exists():
        return None
    model = joblib.load(path)
    if not callable(getattr(model, "predict", None)):
        raise ValueError("The Random Forest artifact does not provide a prediction method.")
    feature_names = getattr(model, "feature_names_in_", None)
    feature_count = getattr(model, "n_features_in_", None)
    if feature_count != len(PREDICTION_FEATURES):
        raise ValueError(
            f"Random Forest expects {feature_count} features; "
            f"the application provides {len(PREDICTION_FEATURES)}."
        )
    if feature_names is not None and list(feature_names) != PREDICTION_FEATURES:
        raise ValueError("Random Forest feature names do not match the application input schema.")
    return model


def _load_identifier_encoders(data: pd.DataFrame) -> dict:
    path = PROJECT_ROOT / "models" / "random_forest_encoders.joblib"
    if path.exists():
        return joblib.load(path)

    features_path = PROJECT_ROOT / "data/processed/transit_features.csv"
    if features_path.exists():
        features = pd.read_csv(features_path, low_memory=False)
        pairs = (
            ("route_id", "route_enc"),
            ("stop_id", "stop_enc"),
            ("vehicle_id", "vehicle_enc"),
        )
        return {
            source: identifier_mapping(features[source], features[encoded])
            for source, encoded in pairs
            if source in features and encoded in features
        }

    return {
        column: identifier_codes(data[column].tolist())
        for column in ("route_id", "stop_id", "vehicle_id")
    }


def _matching_identifier(series: pd.Series, selected) -> pd.Series:
    selected_key = identifier_key(selected)
    return series.map(
        lambda value: False if pd.isna(value) else identifier_key(value) == selected_key
    )


def _numeric_value(row: pd.Series, column: str) -> float:
    value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
    if pd.isna(value) or not np.isfinite(value):
        raise ValueError(f"No valid {column} value is available for the selected vehicle")
    return float(value)


def predict_with_random_forest(
    route,
    stop,
    vehicle,
    prediction_time: pd.Timestamp,
    data: pd.DataFrame,
    direction=None,
) -> float:
    model = load_random_forest()
    if model is None:
        raise RuntimeError("Random Forest model is unavailable. Train or provide its model artifact.")
    if data.empty:
        raise ValueError("Transit data is empty; provide a dataset before predicting.")
    if not {"route_id", "stop_id", "vehicle_id", "timestamp", "delay_seconds"}.issubset(data.columns):
        raise ValueError("Transit data is missing identifier, timestamp, or delay fields.")
    identifier_mask = (
        _matching_identifier(data["route_id"], route)
        & _matching_identifier(data["stop_id"], stop)
        & _matching_identifier(data["vehicle_id"], vehicle)
    )
    if direction is not None:
        if "direction" not in data:
            raise ValueError("Direction cannot be filtered because the dataset has no direction column.")
        selected_direction = (
            identifier_mask & _matching_identifier(data["direction"], direction)
        )
        if not selected_direction.any():
            raise ValueError("The selected direction is not present for this route, stop, and vehicle.")
    subset = data.loc[identifier_mask].copy()
    if subset.empty:
        raise ValueError("No observations match the selected route, stop, vehicle, and direction.")
    subset["timestamp"] = pd.to_datetime(subset["timestamp"], errors="coerce")
    subset["delay_seconds"] = pd.to_numeric(subset["delay_seconds"], errors="coerce")
    subset = subset.dropna(subset=["timestamp", "delay_seconds"]).sort_values("timestamp")
    if subset.empty:
        raise ValueError("No valid timestamped delay observations match the selected identifiers.")
    latest = subset.iloc[-1]
    timestamp = pd.Timestamp(prediction_time)
    if pd.isna(timestamp):
        raise ValueError("Choose a valid prediction date and time.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    if timestamp <= latest["timestamp"]:
        raise ValueError("Prediction time must be later than the latest matching observation.")

    delays = subset["delay_seconds"].to_numpy(dtype=float)
    if len(delays) < 3:
        raise ValueError("At least three valid historical delay observations are required.")
    recent_delays = delays[-6:]
    if not np.isfinite(recent_delays).all():
        raise ValueError("Recent historical delays contain invalid values.")
    if len(recent_delays) < 3:
        raise ValueError("At least three observations are required for rolling statistics.")

    encoders = _load_identifier_encoders(data)

    def encoded_value(column, value):
        code = encoders.get(column, {}).get(identifier_key(value))
        if code is None:
            raise ValueError(f"No trained category encoding is available for {column}={value!r}.")
        return int(code)

    row = {
        "hour": timestamp.hour,
        "day_of_week": timestamp.dayofweek,
        "is_weekend": int(timestamp.dayofweek >= 5),
        "is_holiday": int(_numeric_value(latest, "is_holiday")),
        "rainfall": _numeric_value(latest, "rainfall"),
        "temperature": _numeric_value(latest, "temperature"),
        "route_enc": encoded_value("route_id", route),
        "stop_enc": encoded_value("stop_id", stop),
        "vehicle_enc": encoded_value("vehicle_id", vehicle),
        "lag_1": float(recent_delays[-1]),
        "lag_2": float(recent_delays[-2]),
        "lag_3": float(recent_delays[-3]),
        "rolling_mean": float(np.mean(recent_delays)),
        "rolling_std": float(np.std(recent_delays, ddof=1)),
    }
    prediction = np.asarray(model.predict(pd.DataFrame([row], columns=PREDICTION_FEATURES))).reshape(-1)
    if len(prediction) != 1 or not np.isfinite(prediction[0]):
        raise ValueError("The Random Forest returned no finite delay prediction.")
    seconds = float(prediction[0])
    return seconds
