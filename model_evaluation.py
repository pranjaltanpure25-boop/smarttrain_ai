"""Shared model evaluation and forecast utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if len(actual) == 0:
        raise ValueError("No valid predictions to evaluate")
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def save_comparison(results: dict[str, dict], output_path: str = "results/metrics/model_comparison.csv") -> pd.DataFrame:
    frame = pd.DataFrame(results).T
    frame.index.name = "Model"
    frame.reset_index().to_csv(output_path, index=False)
    return frame
