"""ARIMA, SARIMA, Prophet, and forecast model training."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.model_evaluation import evaluate_predictions


def aggregate_series(cleaned_path: str = "data/processed/cleaned_transit_data.csv") -> pd.Series:
    df = pd.read_csv(cleaned_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    series = df.groupby("timestamp", observed=True)["delay_seconds"].mean().sort_index()
    series = series.asfreq("5min").interpolate(method="time").ffill().bfill()
    return series


def train_arima(series: pd.Series):
    series = series.resample("1h").mean().interpolate(method="time").ffill().bfill()
    train_size = int(len(series) * 0.8)
    train, test = series.iloc[:train_size], series.iloc[train_size:]
    best = None
    best_metrics = None
    best_order = None
    for order in [(1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 1, 2)]:
        try:
            fitted = ARIMA(train, order=order).fit()
            pred = fitted.forecast(steps=len(test))
            metrics = evaluate_predictions(test.to_numpy(), pred.to_numpy())
            if best_metrics is None or metrics["RMSE"] < best_metrics["RMSE"]:
                best, best_metrics, best_order = fitted, metrics, order
        except Exception:
            continue
    if best is None:
        raise RuntimeError("Unable to fit any ARIMA candidate")
    pred = best.forecast(steps=len(test))
    save_forecast(test, pred, "arima")
    return best_metrics, test.to_numpy(), pred.to_numpy(), test.index.to_numpy(), best_order


def train_sarima(series: pd.Series):
    series = series.resample("1h").mean().interpolate(method="time").ffill().bfill()
    train_size = int(len(series) * 0.8)
    train, test = series.iloc[:train_size], series.iloc[train_size:]
    candidates = [(1, 1, 1), (2, 1, 1)]
    seasonal = [(1, 1, 1, 24)]
    best = None
    best_metrics = None
    best_spec = None
    for order in candidates:
        for seasonal_order in seasonal:
            try:
                fitted = SARIMAX(
                    train, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False,
                ).fit(disp=False, maxiter=50)
                pred = fitted.forecast(steps=len(test))
                metrics = evaluate_predictions(test.to_numpy(), pred.to_numpy())
                if best_metrics is None or metrics["RMSE"] < best_metrics["RMSE"]:
                    best, best_metrics, best_spec = fitted, metrics, (order, seasonal_order)
            except Exception:
                continue
    if best is None:
        raise RuntimeError("Unable to fit any SARIMA candidate")
    pred = best.forecast(steps=len(test))
    save_forecast(test, pred, "sarima")
    return best_metrics, test.to_numpy(), pred.to_numpy(), test.index.to_numpy(), best_spec


def train_prophet(series: pd.Series):
    try:
        from prophet import Prophet
    except ImportError as exc:
        return None, None, None, None, f"Prophet unavailable: {exc}"
    series = series.resample("1h").mean().interpolate(method="time").ffill().bfill()
    train_size = int(len(series) * 0.8)
    train, test = series.iloc[:train_size], series.iloc[train_size:]
    prophet_df = pd.DataFrame({"ds": train.index, "y": train.to_numpy()})
    model = Prophet(
        daily_seasonality=True, weekly_seasonality=True,
        yearly_seasonality=False,
    )
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=len(test), freq="1h", include_history=False)
    pred_values = model.predict(future)["yhat"].to_numpy()[:len(test)]
    pred = pd.Series(pred_values, index=test.index)
    metrics = evaluate_predictions(test.to_numpy(), pred_values)
    save_forecast(test, pred, "prophet")
    return metrics, test.to_numpy(), pred_values, test.index.to_numpy(), "Prophet defaults"


def save_forecast(test: pd.Series, prediction: pd.Series, name: str):
    output = Path("results/predictions")
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "timestamp": test.index,
        "actual_delay_seconds": test.to_numpy(),
        "predicted_delay_seconds": np.asarray(prediction).reshape(-1),
    })
    frame.to_csv(output / f"{name}_predictions.csv", index=False)
