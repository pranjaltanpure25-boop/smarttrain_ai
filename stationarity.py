"""Stationarity and time-series visual analysis."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller


def analyze_stationarity(
    cleaned_path: str | Path = "data/processed/cleaned_transit_data.csv",
) -> dict:
    df = pd.read_csv(cleaned_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    series = df.groupby("timestamp", observed=True)["delay_seconds"].mean().sort_index().interpolate()
    series = series.asfreq("5min").interpolate(method="time")
    out = Path("results/plots")
    out.mkdir(parents=True, exist_ok=True)
    result = adfuller(series.dropna())
    adf = {"adf_statistic": float(result[0]), "p_value": float(result[1]), "used_lag": int(result[2])}
    period = 12 * 24
    try:
        decomposition = seasonal_decompose(series.dropna(), model="additive", period=period)
        fig, axes = plt.subplots(4, 1, figsize=(12, 9))
        decomposition.observed.plot(ax=axes[0], title="Observed")
        decomposition.trend.plot(ax=axes[1], title="Trend")
        decomposition.seasonal.plot(ax=axes[2], title="Seasonality")
        decomposition.resid.plot(ax=axes[3], title="Residual / Noise")
        plt.tight_layout()
        fig.savefig(out / "time_series_decomposition.png", dpi=150)
        plt.close(fig)
    except ValueError:
        pass
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(series.dropna(), lags=min(96, len(series) // 3), ax=ax)
    fig.tight_layout()
    fig.savefig(out / "acf_plot.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_pacf(series.dropna(), lags=min(96, len(series) // 3), ax=ax, method="ywm")
    fig.tight_layout()
    fig.savefig(out / "pacf_plot.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(series, bins=50, kde=True, ax=ax)
    ax.set(title="Delay Distribution", xlabel="Delay (seconds)")
    fig.tight_layout()
    fig.savefig(out / "delay_distribution.png", dpi=150)
    plt.close(fig)
    df["hour"] = df["timestamp"].dt.hour
    hourly = df.groupby("hour", observed=True)["delay_seconds"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    hourly.plot(marker="o", ax=ax)
    ax.set(title="Hourly Delay Pattern", xlabel="Hour", ylabel="Mean delay (seconds)")
    fig.tight_layout()
    fig.savefig(out / "hourly_delay_pattern.png", dpi=150)
    plt.close(fig)
    df["day_of_week"] = df["timestamp"].dt.day_name()
    daily = df.groupby("day_of_week", observed=True)["delay_seconds"].mean().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    daily.plot(kind="bar", ax=ax)
    ax.set(title="Daily Delay Pattern", ylabel="Mean delay (seconds)")
    fig.tight_layout()
    fig.savefig(out / "daily_delay_pattern.png", dpi=150)
    plt.close(fig)
    pd.Series(adf).to_json("reports/stationarity.json")
    return adf
