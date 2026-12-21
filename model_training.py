"""Train benchmark machine learning and deep learning models."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.model_evaluation import evaluate_predictions
from src.identifier_utils import identifier_mapping


FEATURE_COLUMNS = [
    "hour", "day_of_week", "is_weekend", "is_holiday", "rainfall",
    "temperature", "route_enc", "stop_enc", "vehicle_enc",
    "lag_1", "lag_2", "lag_3", "rolling_mean", "rolling_std",
]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2):
    split = int(len(df) * (1 - test_fraction))
    return df.iloc[:split].copy(), df.iloc[split:].copy()


def train_random_forest(features_path: str = "data/processed/transit_features.csv"):
    df = pd.read_csv(features_path)
    train, test = chronological_split(df)
    X_train, y_train = train[FEATURE_COLUMNS], train["delay_seconds"]
    X_test, y_test = test[FEATURE_COLUMNS], test["delay_seconds"]
    model = RandomForestRegressor(
        n_estimators=100, max_depth=18, min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/random_forest.joblib")
    encoders = {
        source: identifier_mapping(df[source], df[encoded])
        for source, encoded in (
            ("route_id", "route_enc"),
            ("stop_id", "stop_enc"),
            ("vehicle_id", "vehicle_enc"),
        )
    }
    joblib.dump(encoders, "models/random_forest_encoders.joblib")
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv("results/metrics/feature_importance.csv", index=False)
    return evaluate_predictions(y_test, prediction), y_test.to_numpy(), prediction, test["timestamp"].to_numpy()


def save_random_forest_holdout_predictions(
    features_path: str | Path | None = None,
    model_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Predict the existing chronological holdout without fitting or replacing a model."""
    features_path = Path(features_path) if features_path else PROJECT_ROOT / "data/processed/transit_features.csv"
    model_path = Path(model_path) if model_path else PROJECT_ROOT / "models/random_forest.joblib"
    output_path = Path(output_path) if output_path else PROJECT_ROOT / "results/predictions/random_forest_predictions.csv"
    if not features_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {features_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Random Forest model not found: {model_path}")
    df = pd.read_csv(features_path, low_memory=False)
    missing = sorted(set(FEATURE_COLUMNS + ["delay_seconds", "timestamp"]).difference(df.columns))
    if missing:
        raise ValueError(f"Feature dataset is missing required columns: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "delay_seconds"]).sort_values("timestamp", kind="stable")
    _, test = chronological_split(df)
    model = joblib.load(model_path)
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None and list(feature_names) != FEATURE_COLUMNS:
        raise ValueError("Random Forest feature names do not match the saved feature dataset.")
    if getattr(model, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise ValueError("Random Forest input feature count is incompatible.")
    predicted = np.asarray(model.predict(test[FEATURE_COLUMNS])).reshape(-1)
    if len(predicted) != len(test) or not np.isfinite(predicted).all():
        raise ValueError("Random Forest returned invalid predictions for the holdout.")
    forecast = pd.DataFrame({
        "timestamp": test["timestamp"].to_numpy(),
        "actual_delay_seconds": test["delay_seconds"].to_numpy(),
        "predicted_delay_seconds": predicted,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(output_path, index=False)
    encoder_path = PROJECT_ROOT / "models" / "random_forest_encoders.joblib"
    if not encoder_path.exists():
        encoders = {
            source: identifier_mapping(df[source], df[encoded])
            for source, encoded in (
                ("route_id", "route_enc"),
                ("stop_id", "stop_enc"),
                ("vehicle_id", "vehicle_enc"),
            )
        }
        joblib.dump(encoders, encoder_path)
    return forecast


def train_lstm(features_path: str = "data/processed/transit_features.csv", window: int = 10):
    try:
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler
        if not hasattr(tf, "keras"):
            return None, None, None, None, "TensorFlow runtime is unavailable in this environment"
    except ImportError as exc:
        return None, None, None, None, f"TensorFlow unavailable: {exc}"
    df = pd.read_csv(features_path)
    df = df.sort_values("timestamp")
    values = df[["delay_seconds"]].to_numpy(dtype=np.float32)
    split = int(len(values) * 0.8)
    train_values, test_values = values[:split], values[split:]
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_values)
    test_scaled = scaler.transform(test_values)
    combined = np.vstack([train_scaled, test_scaled])
    X, y = [], []
    for i in range(window, len(combined)):
        X.append(combined[i-window:i, 0])
        y.append(combined[i, 0])
    X = np.asarray(X, dtype=np.float32).reshape(-1, window, 1)
    y = np.asarray(y, dtype=np.float32)
    train_window_count = max(0, split - window)
    X_train, X_test = X[:train_window_count], X[train_window_count:]
    y_train, y_test = y[:train_window_count], y[train_window_count:]
    if len(X_test) == 0:
        return None, None, None, None, "Not enough data for an LSTM holdout"
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, 1)),
        tf.keras.layers.LSTM(32, return_sequences=True),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.LSTM(16),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    history = model.fit(
        X_train, y_train, validation_split=0.15, epochs=15, batch_size=32,
        callbacks=callbacks, verbose=0,
    )
    prediction_scaled = model.predict(X_test, verbose=0).reshape(-1, 1)
    prediction = scaler.inverse_transform(prediction_scaled).reshape(-1)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)
    Path("models").mkdir(exist_ok=True)
    model.save("models/lstm_model.keras")
    joblib.dump(scaler, "models/lstm_input_output_scaler.joblib")
    pd.DataFrame(history.history).to_csv("results/metrics/lstm_training_history.csv", index=False)
    prediction_frame = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[split + window:].to_numpy()[:len(actual)],
        "actual_delay_seconds": actual,
        "predicted_delay_seconds": prediction,
    })
    prediction_frame.to_csv("results/predictions/lstm_predictions.csv", index=False)
    return evaluate_predictions(actual, prediction), actual, prediction, prediction_frame["timestamp"].to_numpy(), None
