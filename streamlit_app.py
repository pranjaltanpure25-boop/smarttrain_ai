from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_loader import (
    filter_identifier,
    get_identifier_options,
    load_cleaned_data,
    load_comparison,
    load_dataset_metadata,
)
from app.prediction_engine import predict_with_random_forest
from app.visualizations import (
    plot_daily,
    plot_delay_distribution,
    plot_feature_importance,
    plot_forecast,
    plot_hourly,
    plot_missing,
    plot_model_comparison,
    plot_route,
    plot_stop,
)


MODEL_NAMES = ("Random Forest", "ARIMA", "SARIMA", "Prophet", "LSTM")
METRIC_COLUMNS = ("MAE", "RMSE", "R2")


@st.cache_data(show_spinner=False)
def _dashboard_data():
    return load_cleaned_data()


@st.cache_data(show_spinner=False)
def _model_metrics():
    return load_comparison()


@st.cache_data(show_spinner=False)
def _forecast_file(path: str):
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def _importance_file(path: str):
    return pd.read_csv(path)


def _model_status_table(metrics: pd.DataFrame) -> pd.DataFrame:
    available_metrics = {
        str(row["Model"]).strip().casefold(): row
        for _, row in metrics.iterrows()
    }
    results = []
    artifact_paths = {
        "Random Forest": ROOT / "models" / "random_forest.joblib",
        "ARIMA": ROOT / "results" / "predictions" / "arima_predictions.csv",
        "SARIMA": ROOT / "results" / "predictions" / "sarima_predictions.csv",
        "Prophet": ROOT / "models" / "prophet_model.joblib",
        "LSTM": ROOT / "models" / "lstm_model.keras",
    }
    for model_name in MODEL_NAMES:
        row = available_metrics.get(model_name.casefold())
        has_artifact = artifact_paths[model_name].is_file()
        if row is not None:
            status = "Model and saved evaluation available" if has_artifact else "Saved evaluation/forecast available; fitted model artifact unavailable"
            score_values = {metric: float(row[metric]) for metric in METRIC_COLUMNS}
        elif has_artifact:
            status = "Model artifact available; evaluation metrics unavailable"
            score_values = {metric: np.nan for metric in METRIC_COLUMNS}
        else:
            status = "No trained model or saved evaluation available"
            score_values = {metric: np.nan for metric in METRIC_COLUMNS}
        results.append({"Model": model_name, **score_values, "Availability": status})
    return pd.DataFrame(results)


def _statistical_holdout_is_comparable() -> bool:
    paths = [
        ROOT / "results" / "predictions" / "arima_predictions.csv",
        ROOT / "results" / "predictions" / "sarima_predictions.csv",
    ]
    try:
        first, second = (_forecast_file(str(path)) for path in paths)
        required = {"timestamp", "actual_delay_seconds"}
        if not required.issubset(first.columns) or not required.issubset(second.columns):
            return False
        first_times = pd.to_datetime(first["timestamp"], errors="coerce")
        second_times = pd.to_datetime(second["timestamp"], errors="coerce")
        return (
            first_times.equals(second_times)
            and len(first) == len(second)
            and np.allclose(
                pd.to_numeric(first["actual_delay_seconds"], errors="coerce"),
                pd.to_numeric(second["actual_delay_seconds"], errors="coerce"),
                equal_nan=False,
            )
        )
    except (OSError, pd.errors.ParserError, ValueError):
        return False


st.set_page_config(
    page_title="SMARTTRANSIT AI",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 75% 0%, #102d54 0, #07182e 42%);
        color: #eaf2ff;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b2347 0%, #07182e 100%);
        border-right: 1px solid #1d4e89;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #102d54 0%, #0c2343 100%);
        border: 1px solid #1d4e89;
        border-radius: 12px;
        padding: 14px 16px;
    }
    h1, h2, h3 { color: #78b4ff; letter-spacing: -0.02em; }
    div.stButton > button[kind="primary"] {
        background: #1677e8;
        border: 0;
        border-radius: 9px;
        font-weight: 650;
        min-height: 2.8rem;
    }
    .stCaption { color: #b6c8df; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("SMARTTRANSIT AI")
st.sidebar.caption("Delay forecasting and transit operations analytics")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction Center", "Model Comparison", "Data Analytics",
     "Forecast Visualization", "About"],
)

try:
    with st.spinner("Loading validated transit data..."):
        data = _dashboard_data()
except (FileNotFoundError, ValueError, OSError, pd.errors.ParserError) as exc:
    st.error(f"Transit data is unavailable: {exc}")
    data = pd.DataFrame(columns=[
        "timestamp", "route_id", "stop_id", "vehicle_id", "direction",
        "delay_seconds",
    ])

try:
    comparison = _model_metrics()
except (OSError, pd.errors.ParserError, ValueError) as exc:
    st.warning(f"Saved model metrics could not be loaded: {exc}")
    comparison = pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])
metadata = load_dataset_metadata()
synthetic = metadata.get("is_synthetic")

if page == "Home":
    st.title("SMARTTRANSIT AI")
    st.markdown("### Real-time public transport delay prediction")
    st.write(
        "Explore historical service patterns and estimate delay directly from "
        "the selected vehicle's observed delay history."
    )
    if data.empty:
        st.info("No valid transit observations are loaded. Run the pipeline or provide a compatible CSV.")
    mean_delay = pd.to_numeric(data.get("delay_seconds", pd.Series(dtype=float)), errors="coerce").mean()
    cards = st.columns(5)
    cards[0].metric("Valid records", f"{len(data):,}")
    cards[1].metric("Routes", int(data["route_id"].nunique()) if "route_id" in data else 0)
    cards[2].metric("Stops", int(data["stop_id"].nunique()) if "stop_id" in data else 0)
    cards[3].metric("Vehicles", int(data["vehicle_id"].nunique()) if "vehicle_id" in data else 0)
    cards[4].metric("Mean delay", f"{mean_delay / 60:.1f} min" if pd.notna(mean_delay) else "Unavailable")

    source_label = "Synthetic data" if synthetic is True else "Real CSV data" if synthetic is False else "Source not recorded"
    st.info(f"Dataset source: **{source_label}**. Synthetic results are demonstration data, not real operator measurements.")
    if data.attrs.get("deployment_sample_used"):
        st.warning("A compact synthetic deployment sample is in use because the full processed dataset is not present.")
    invalid_count = int(data.attrs.get("invalid_records_dropped", 0))
    if invalid_count:
        st.caption(f"Excluded {invalid_count:,} rows with invalid timestamps or delay values.")

    st.subheader("Model performance overview")
    if comparison.empty:
        st.info("No saved evaluation metrics are available yet.")
    else:
        display = comparison.loc[:, ["Model", *METRIC_COLUMNS]]
        st.dataframe(
            display.style.format({metric: "{:.2f}" for metric in METRIC_COLUMNS}, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )
        if _statistical_holdout_is_comparable():
            statistical = comparison[
                comparison["Model"].astype(str).str.casefold().isin(["arima", "sarima"])
            ]
            if not statistical.empty:
                best = statistical.loc[statistical["RMSE"].idxmin(), "Model"]
                st.metric("Best on the shared hourly statistical holdout", str(best))
        st.caption("Model scores can use different temporal resolution and holdout targets; compare only models evaluated on the same target and period.")

elif page == "Prediction Center":
    st.title("Prediction Center")
    st.write("Generate a delay estimate using the saved Random Forest and valid historical observations.")
    route_options = get_identifier_options(data, "route_id")
    if not route_options:
        st.info("No valid route identifiers are available for prediction.")
    else:
        route = st.selectbox("Route", route_options)
        route_data = filter_identifier(data, "route_id", route)
        stop_options = get_identifier_options(route_data, "stop_id")
        if not stop_options:
            st.info("No valid stops are available for the selected route.")
        else:
            stop = st.selectbox("Stop", stop_options)
            stop_data = filter_identifier(route_data, "stop_id", stop)
            direction_options = get_identifier_options(stop_data, "direction")
            if not direction_options:
                st.info("No valid direction values are available for the selected stop.")
            else:
                direction = st.selectbox("Direction", direction_options)
                direction_data = filter_identifier(stop_data, "direction", direction)
                vehicle_options = get_identifier_options(direction_data, "vehicle_id")
                if not vehicle_options:
                    st.info("No valid vehicle is available for this route, stop, and direction.")
                else:
                    vehicle = st.selectbox("Vehicle", vehicle_options)
                    model_path = ROOT / "models" / "random_forest.joblib"
                    if not model_path.is_file():
                        st.info("Random Forest is not available. Add the trained model artifact before predicting.")
                    else:
                        st.selectbox("Forecasting model", ["Random Forest"])
                        current_time = pd.Timestamp.now().floor("min")
                        prediction_date = st.date_input("Prediction date", value=current_time.date())
                        prediction_clock = st.time_input("Prediction time", value=current_time.time())
                        prediction_time = pd.Timestamp.combine(prediction_date, prediction_clock)
                        st.caption(
                            "The model predicts the dataset's `delay_seconds` target from historical delay "
                            "lags and conditions. It does not treat travel time as delay or subtract runtime "
                            "from a schedule. The selected direction is validated against the dataset, but "
                            "this saved model was not trained with direction as a feature."
                        )
                        if st.button("Generate delay prediction", type="primary"):
                            try:
                                with st.spinner("Generating model prediction..."):
                                    seconds = predict_with_random_forest(
                                        route, stop, vehicle, prediction_time, data,
                                        direction=direction,
                                    )
                                result_columns = st.columns(2)
                                result_columns[0].metric("Predicted delay", f"{seconds:,.1f} seconds")
                                result_columns[1].metric("Predicted delay", f"{seconds / 60:,.2f} minutes")
                                if seconds < 0:
                                    st.info("The model predicts an early-arrival deviation relative to its signed delay target.")
                                elif seconds >= 300:
                                    st.warning("Prediction status: high delay.")
                                elif seconds >= 120:
                                    st.info("Prediction status: moderate delay.")
                                else:
                                    st.success("Prediction status: low delay.")
                                st.caption(
                                    f"Selected: route {route!r}, stop {stop!r}, direction {direction!r}, "
                                    f"vehicle {vehicle!r}, prediction time {prediction_time}."
                                )
                            except (RuntimeError, ValueError, KeyError, OSError) as exc:
                                st.error(f"Prediction could not be generated: {exc}")

elif page == "Model Comparison":
    st.title("Model Comparison")
    table = _model_status_table(comparison)
    st.dataframe(
        table.style.format({metric: "{:.2f}" for metric in METRIC_COLUMNS}, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Only saved evaluation values are shown. Blank metrics mean no recorded evaluation; "
        "no demonstration scores are substituted."
    )
    if _statistical_holdout_is_comparable():
        statistical = comparison[
            comparison["Model"].astype(str).str.casefold().isin(["arima", "sarima"])
        ]
        if not statistical.empty:
            best = statistical.loc[statistical["RMSE"].idxmin(), "Model"]
            st.success(f"Lowest RMSE on the shared hourly ARIMA/SARIMA holdout: {best}.")
    if not comparison.empty:
        metric_choice = st.selectbox("Metric chart", list(METRIC_COLUMNS), index=1)
        st.plotly_chart(
            plot_model_comparison(comparison, metric_choice),
            use_container_width=True,
            key="comparison_metric_chart",
        )
    rf_forecast = ROOT / "results" / "predictions" / "random_forest_predictions.csv"
    if rf_forecast.is_file():
        st.warning(
            "Random Forest metrics are record-level (5-minute observations), while ARIMA/SARIMA "
            "metrics are hourly aggregate forecasts. Their scores are not a direct leaderboard."
        )
    importance_path = ROOT / "results" / "metrics" / "feature_importance.csv"
    if importance_path.is_file():
        try:
            importance = _importance_file(str(importance_path))
            st.plotly_chart(
                plot_feature_importance(importance),
                use_container_width=True,
                key="feature_importance_chart",
            )
        except (OSError, pd.errors.ParserError, ValueError) as exc:
            st.info(f"Feature importance is unavailable: {exc}")

elif page == "Data Analytics":
    st.title("Data Analytics")
    if data.empty:
        st.info("No valid transit observations are available for analytics.")
    else:
        delay = pd.to_numeric(data["delay_seconds"], errors="coerce")
        valid_timestamps = pd.to_datetime(data["timestamp"], errors="coerce").dropna()
        summary = st.columns(4)
        summary[0].metric("Records", f"{len(data):,}")
        summary[1].metric("Routes", int(data["route_id"].nunique()))
        summary[2].metric("Stops", int(data["stop_id"].nunique()))
        summary[3].metric("Vehicles", int(data["vehicle_id"].nunique()))
        if not valid_timestamps.empty:
            st.caption(
                f"Observation period: {valid_timestamps.min():%Y-%m-%d %H:%M} "
                f"to {valid_timestamps.max():%Y-%m-%d %H:%M}"
            )
        st.subheader("Route and stop analysis")
        route_column, stop_column = st.columns(2)
        route_column.plotly_chart(plot_route(data), use_container_width=True, key="route_chart")
        stop_column.plotly_chart(plot_stop(data), use_container_width=True, key="stop_chart")
        st.subheader("Delay and travel patterns")
        hourly_delay, hourly_travel = st.columns(2)
        hourly_delay.plotly_chart(plot_hourly(data), use_container_width=True, key="hourly_delay")
        if "travel_time_seconds" in data:
            hourly_travel.plotly_chart(
                plot_hourly(data, "travel_time_seconds"),
                use_container_width=True,
                key="hourly_travel_time",
            )
        else:
            hourly_travel.info("Travel-time field is not present in this dataset.")
        daily_column, distribution_column = st.columns(2)
        daily_column.plotly_chart(plot_daily(data), use_container_width=True, key="daily_delay")
        distribution_column.plotly_chart(
            plot_delay_distribution(data),
            use_container_width=True,
            key="delay_distribution",
        )
        st.subheader("Missing data")
        missing_counts = data.isna().sum().rename("Missing records").to_frame()
        missing_counts["Missing percent"] = missing_counts["Missing records"] / max(len(data), 1) * 100
        st.dataframe(missing_counts, use_container_width=True)
        st.plotly_chart(plot_missing(data), use_container_width=True, key="missing_chart")

elif page == "Forecast Visualization":
    st.title("Forecast Visualization")
    prediction_dir = ROOT / "results" / "predictions"
    forecast_paths = sorted(prediction_dir.glob("*_predictions.csv"), key=lambda path: path.name.casefold())
    if not forecast_paths:
        st.info("No saved forecast files are available. Run the pipeline or generate the Random Forest holdout forecast.")
    else:
        forecast_by_name = {
            path.stem.removesuffix("_predictions"): path for path in forecast_paths
        }
        name = st.selectbox("Saved model forecast", list(forecast_by_name))
        try:
            forecast = _forecast_file(str(forecast_by_name[name]))
            required = {"timestamp", "actual_delay_seconds", "predicted_delay_seconds"}
            missing = required.difference(forecast.columns)
            if missing:
                st.error(f"Forecast file is missing required fields: {sorted(missing)}")
            else:
                forecast["timestamp"] = pd.to_datetime(forecast["timestamp"], errors="coerce")
                for column in ("actual_delay_seconds", "predicted_delay_seconds"):
                    forecast[column] = pd.to_numeric(forecast[column], errors="coerce")
                forecast = forecast.dropna(
                    subset=["timestamp", "actual_delay_seconds", "predicted_delay_seconds"]
                ).sort_values("timestamp")
                if forecast.empty:
                    st.info("This forecast has no valid timestamped observations.")
                else:
                    start = forecast["timestamp"].iloc[0]
                    end = forecast["timestamp"].iloc[-1]
                    points = st.columns(3)
                    points[0].metric("Holdout observations", f"{len(forecast):,}")
                    points[1].metric("Holdout start", start.strftime("%Y-%m-%d %H:%M"))
                    points[2].metric("Holdout end", end.strftime("%Y-%m-%d %H:%M"))
                    st.warning(
                        "These are saved chronological holdout predictions, not a live forecast from today. "
                        "The 24-hour view shows the first day of this model's saved evaluation period."
                    )
                    first_day = forecast.loc[
                        forecast["timestamp"] < start + pd.Timedelta(hours=24)
                    ]
                    tab_day, tab_full = st.tabs(["First 24 hours", "Full holdout"])
                    with tab_day:
                        st.plotly_chart(
                            plot_forecast(first_day, name.upper(), "First 24 Hours: Actual vs Forecast"),
                            use_container_width=True,
                            key="forecast_first_day",
                        )
                    with tab_full:
                        st.plotly_chart(
                            plot_forecast(forecast, name.upper(), "Actual vs Forecast — Full Holdout"),
                            use_container_width=True,
                            key="forecast_full_holdout",
                        )
        except (OSError, pd.errors.ParserError, ValueError) as exc:
            st.error(f"Saved forecast could not be displayed: {exc}")
    if not comparison.empty:
        st.subheader("Saved model comparison")
        st.plotly_chart(
            plot_model_comparison(comparison, "RMSE"),
            use_container_width=True,
            key="forecast_comparison",
        )

else:
    st.title("About SMARTTRANSIT AI")
    st.markdown(
        """
        ### Project overview
        SMARTTRANSIT AI demonstrates delay forecasting from time-stamped public transport observations.

        ### Problem and objectives
        Delays make trips less predictable. This project prepares transit observations, engineers
        chronological features, evaluates candidate models, and presents saved forecasts and
        a model-based delay estimate.

        ### Methodology
        The pipeline validates and cleans CSV data, resamples observations, creates lag and rolling
        features, then uses chronological holdouts. Evaluation uses MAE, RMSE, and R2. The dashboard
        loads saved artifacts and does not train models during page visits.

        ### Models and technologies
        - **Random Forest:** available fitted regression model for interactive delay prediction.
        - **ARIMA / SARIMA:** saved aggregate holdout forecasts and metrics; no fitted model files
          are currently available for new interactive forecasts.
        - **Prophet / LSTM:** optional model paths; no fitted artifacts or saved metrics are currently present.
        - Python, Pandas, Scikit-Learn, Statsmodels, Plotly, and Streamlit.

        ### Limitations
        Current results use synthetic data unless a real CSV is supplied. Synthetic evaluations do
        not represent actual transit performance. Random Forest is trained on record-level delay,
        while ARIMA/SARIMA use an hourly aggregate target, so their scores should not be treated as
        one directly comparable leaderboard. The app is not connected to a live vehicle or GTFS feed.

        ### Future scope
        Evaluate all models on the same target, holdout interval, and prediction horizon; incorporate
        reliable schedule, weather, event, and live-feed inputs; add uncertainty intervals; and
        retrain/evaluate Prophet and LSTM when supported model artifacts are available.
        """
    )
