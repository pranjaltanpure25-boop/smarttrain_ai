"""Execute the complete SMARTTRANSIT AI pipeline."""
from __future__ import annotations

import logging
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from src.data_preprocessing import load_transit_data, preprocess_data
from src.feature_engineering import create_features
from src.stationarity import analyze_stationarity
from src.model_training import (
    save_random_forest_holdout_predictions,
    train_random_forest,
    train_lstm,
)
from src.forecasting import aggregate_series, train_arima, train_sarima, train_prophet
from src.model_evaluation import save_comparison


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("smarttransit")


def generate_comparison_plots(comparison: pd.DataFrame):
    from src.visualizations import save_all_visualizations
    save_all_visualizations(comparison)


def main():
    LOGGER.info("Starting SMARTTRANSIT AI pipeline")
    raw_arg = sys.argv[1] if len(sys.argv) > 1 else None
    raw, is_synthetic = load_transit_data(raw_arg)
    LOGGER.info("Loaded data: synthetic=%s rows=%d", is_synthetic, len(raw))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/dataset_metadata.json").write_text(
        json.dumps({
            "source": "synthetic" if is_synthetic else "provided_csv",
            "is_synthetic": bool(is_synthetic),
            "rows_loaded": int(len(raw)),
        }, indent=2),
        encoding="utf-8",
    )
    cleaned, quality = preprocess_data(raw)
    LOGGER.info("Preprocessed rows=%d", len(cleaned))
    features = create_features()
    LOGGER.info("Created %d feature rows", len(features))
    stationarity = analyze_stationarity()
    LOGGER.info("ADF p-value=%.6f", stationarity["p_value"])

    results = {}
    series = aggregate_series()

    for name, trainer in [
        ("ARIMA", train_arima),
        ("SARIMA", train_sarima),
        ("Prophet", train_prophet),
    ]:
        try:
            metrics, actual, predicted, timestamps, detail = trainer(series)
            if metrics is not None:
                results[name] = metrics
                LOGGER.info("%s metrics: %s", name, metrics)
        except Exception as exc:
            LOGGER.exception("%s training failed: %s", name, exc)

    rf_metrics, rf_actual, rf_predicted, rf_timestamp = train_random_forest()
    results["Random Forest"] = rf_metrics
    LOGGER.info("Random Forest metrics: %s", rf_metrics)
    save_random_forest_holdout_predictions()

    lstm_metrics, lstm_actual, lstm_predicted, lstm_timestamp, lstm_error = train_lstm()
    if lstm_metrics is not None:
        results["LSTM"] = lstm_metrics
        LOGGER.info("LSTM metrics: %s", lstm_metrics)
    elif lstm_error:
        LOGGER.warning(lstm_error)

    comparison = save_comparison(results)
    LOGGER.info("Model comparison:\n%s", comparison)
    generate_comparison_plots(comparison)

    Path("reports").mkdir(exist_ok=True)
    if comparison.empty:
        report_result = "No model produced an evaluation result in this run."
        best_statistical = "No comparable statistical model results are available."
    else:
        report_result = (
            "The saved scores use different target granularities; the lowest table RMSE "
            f"is {comparison['RMSE'].idxmin()}, but this is not a cross-model ranking."
        )
        statistical = comparison.loc[
            comparison.index.astype(str).str.casefold().isin(["arima", "sarima"])
        ]
        best_statistical = (
            f"Lowest RMSE among the hourly ARIMA/SARIMA models: {statistical['RMSE'].idxmin()}."
            if not statistical.empty else
            "A shared hourly statistical-model comparison is not available."
        )
    report = [
        "# SMARTTRANSIT AI Model Comparison Report",
        "",
        f"**Data source:** {'Synthetic transit data' if is_synthetic else 'Provided real transit CSV'}",
        "",
        "## Evaluation",
        "",
        comparison.reset_index().to_string(index=False),
        "",
        "## Interpretation",
        "",
        report_result,
        best_statistical,
        "",
        "The LSTM should not be considered better unless it has the lowest verified RMSE",
        "and is evaluated on a comparable holdout period.",
        "",
        "## Limitations",
        "",
        "- Synthetic data does not represent real passenger or operator outcomes.",
        "- Comparable holdout periods can differ for route-level and aggregate models.",
        "- Random Forest is evaluated at record resolution; ARIMA/SARIMA use an hourly aggregate target.",
        "- Missing observations and resampling introduce estimation uncertainty.",
        "",
        "## Future improvements",
        "",
        "- Add exogenous weather and event variables.",
        "- Tune horizons and hyperparameters.",
        "- Add uncertainty intervals and live GTFS feeds.",
    ]
    Path("MODEL_COMPARISON_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    LOGGER.info("Pipeline completed successfully")


if __name__ == "__main__":
    main()
