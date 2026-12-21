"""Generate the required static project plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_all_visualizations(comparison: pd.DataFrame):
    out = Path("results/plots")
    out.mkdir(parents=True, exist_ok=True)
    comparison = comparison.reset_index()
    if "index" in comparison.columns and "Model" not in comparison.columns:
        comparison = comparison.rename(columns={"index": "Model"})
    for name in ["ARIMA", "SARIMA", "Prophet", "Random Forest", "LSTM"]:
        filename = name.lower().replace(" ", "_") + "_predictions.csv"
        path = Path("results/predictions") / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        x_col = "timestamp"
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(frame[x_col], frame["actual_delay_seconds"], label="Actual", linewidth=1)
        ax.plot(frame[x_col], frame["predicted_delay_seconds"], label="Predicted", linewidth=1)
        ax.set_title(f"{name} Actual vs Predicted")
        ax.set_xlabel("Time")
        ax.set_ylabel("Delay (seconds)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{name.lower().replace(' ', '_')}_actual_vs_predicted.png", dpi=150)
        plt.close(fig)
    if {"Model", "MAE", "RMSE"}.issubset(comparison.columns) and not comparison.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        comparison.sort_values("RMSE").plot(
            x="Model", y=["MAE", "RMSE"], kind="bar", ax=ax
        )
        ax.set_title("Model Performance Comparison")
        ax.set_ylabel("Seconds")
        fig.tight_layout()
        fig.savefig(out / "model_performance_comparison.png", dpi=150)
        plt.close(fig)
