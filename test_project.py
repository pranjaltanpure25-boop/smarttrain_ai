import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_preprocessing import generate_synthetic_data, preprocess_data, validate_columns
from src.feature_engineering import create_features
from src.identifier_utils import identifier_options
from src.model_evaluation import evaluate_predictions
from src.identifier_utils import identifier_key
from app.data_loader import (
    filter_identifier,
    load_cleaned_data,
    load_comparison,
)
from app import data_loader
from app import prediction_engine
from app.visualizations import (
    plot_daily,
    plot_delay_distribution,
    plot_forecast,
    plot_hourly,
    plot_route,
    plot_stop,
)


def test_synthetic_dataset_required_columns(tmp_path):
    path = tmp_path / "synthetic.csv"
    df = generate_synthetic_data(path, days=2)
    validate_columns(df)
    assert len(df) > 100
    assert "synthetic" not in df.columns


def test_preprocess_and_features(tmp_path):
    raw_path = tmp_path / "raw.csv"
    cleaned_path = tmp_path / "cleaned.csv"
    feature_path = tmp_path / "features.csv"
    df = generate_synthetic_data(raw_path, days=2)
    cleaned, quality = preprocess_data(df, cleaned_path)
    assert len(cleaned) > 0
    assert cleaned["delay_seconds"].isna().sum() == 0
    features = create_features(cleaned_path, feature_path)
    assert {"lag_1", "rolling_mean"}.issubset(features.columns)


def test_feature_engineering(tmp_path):
    cleaned_path = tmp_path / "cleaned.csv"
    output_path = tmp_path / "features.csv"
    df = generate_synthetic_data(tmp_path / "raw.csv", days=2)
    cleaned, _ = preprocess_data(df, cleaned_path)
    result = create_features(cleaned_path, output_path)
    required = {"lag_1", "lag_2", "lag_3", "rolling_mean", "rolling_std",
                "route_enc", "stop_enc", "vehicle_enc"}
    assert required.issubset(result.columns)
    assert result["timestamp"].is_monotonic_increasing


def test_feature_engineering_accepts_mixed_identifier_types(tmp_path):
    rows = []
    for route, stop, vehicle in [(7, "S1", 101), ("R2", 8, "V2")]:
        for step in range(8):
            timestamp = pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=5 * step)
            rows.append({
                "timestamp": timestamp,
                "route_id": route,
                "stop_id": stop,
                "vehicle_id": vehicle,
                "delay_seconds": 30 + step * 2,
                "is_holiday": 0,
                "rainfall": 0.0,
                "temperature": 20.0,
            })
    cleaned_path = tmp_path / "mixed_identifiers.csv"
    output_path = tmp_path / "features.csv"
    pd.DataFrame(rows).to_csv(cleaned_path, index=False)
    result = create_features(cleaned_path, output_path)
    assert len(result) > 0
    assert result["route_enc"].nunique() == 2
    assert result["stop_enc"].nunique() == 2
    assert result["vehicle_enc"].nunique() == 2


def test_evaluation_metrics():
    actual = np.array([10, 20, 30])
    metrics = evaluate_predictions(actual, np.array([12, 18, 33]))
    assert set(metrics) == {"MAE", "RMSE", "R2"}
    assert all(np.isfinite(v) for v in metrics.values())


def test_identifier_options_sort_mixed_types_and_drop_missing():
    values = pd.Series(["R2", 3, np.nan, "R1", 1.5, None], dtype=object)
    options = identifier_options(values)
    assert options == [1.5, 3, "R1", "R2"]
    assert [type(value) for value in options] == [float, int, str, str]


def test_identifier_filter_preserves_selected_value_type():
    values = pd.DataFrame({"route_id": pd.Series([7, "7", np.nan], dtype=object)})
    selected = filter_identifier(values, "route_id", 7)
    assert selected["route_id"].tolist() == [7]


def test_loader_drops_invalid_timestamp_and_delay_rows(tmp_path):
    source = tmp_path / "cleaned.csv"
    pd.DataFrame({
        "timestamp": ["2025-01-01 00:00:00", "not-a-date", "2025-01-01 00:10:00"],
        "route_id": [7, 7, 7],
        "stop_id": ["S", "S", "S"],
        "vehicle_id": [11, 11, 11],
        "direction": ["Outbound", "Outbound", "Outbound"],
        "delay_seconds": [10, 20, "invalid"],
    }).to_csv(source, index=False)
    loaded = load_cleaned_data(source)
    assert len(loaded) == 1
    assert loaded.iloc[0]["route_id"] == 7
    assert loaded.attrs["invalid_records_dropped"] == 2


def test_comparison_missing_file_is_empty(tmp_path):
    comparison = load_comparison(tmp_path / "missing.csv")
    assert comparison.empty
    assert list(comparison.columns) == ["Model", "MAE", "RMSE", "R2"]


def test_loader_uses_deployment_sample_when_full_data_is_missing(tmp_path, monkeypatch):
    sample_path = tmp_path / "data" / "deployment_sample.csv"
    sample_path.parent.mkdir()
    pd.DataFrame({
        "timestamp": ["2025-01-01"],
        "route_id": ["R1"],
        "stop_id": ["S1"],
        "vehicle_id": ["V1"],
        "direction": ["Outbound"],
        "delay_seconds": [25],
    }).to_csv(sample_path, index=False)
    monkeypatch.setattr(data_loader, "PROJECT_ROOT", tmp_path)
    loaded = load_cleaned_data()
    assert len(loaded) == 1
    assert loaded.attrs["deployment_sample_used"] is True


def test_loader_reports_missing_data(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "PROJECT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="No cleaned dataset"):
        load_cleaned_data()


def test_prediction_uses_selected_direction_and_real_history(monkeypatch):
    class Model:
        def predict(self, frame):
            self.frame = frame
            return np.array([87.5])

    model = Model()
    monkeypatch.setattr(prediction_engine, "load_random_forest", lambda: model)
    monkeypatch.setattr(
        prediction_engine,
        "_load_identifier_encoders",
        lambda data: {
            "route_id": {identifier_key(7): 2},
            "stop_id": {identifier_key("S"): 0},
            "vehicle_id": {identifier_key(11): 1},
        },
    )
    observations = []
    for index, delay in enumerate([10, 20, 30, 40]):
        observations.append({
            "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=5 * index),
            "route_id": 7,
            "stop_id": "S",
            "vehicle_id": 11,
            "direction": "Outbound",
            "delay_seconds": delay,
            "is_holiday": 0,
            "rainfall": 0,
            "temperature": 18,
        })
    observations.append({
        **observations[-1],
        "timestamp": pd.Timestamp("2025-01-01 01:00"),
        "direction": "Inbound",
        "delay_seconds": 999,
    })
    result = prediction_engine.predict_with_random_forest(
        7, "S", 11, pd.Timestamp("2025-01-01 02:00"),
        pd.DataFrame(observations), direction="Outbound",
    )
    assert result == 87.5
    assert model.frame.loc[0, "lag_1"] == 999
    assert model.frame.loc[0, "lag_2"] == 40
    assert model.frame.loc[0, "lag_3"] == 30
    assert model.frame.loc[0, "rolling_mean"] == 219.8


def test_prediction_rejects_insufficient_history(monkeypatch):
    class Model:
        def predict(self, frame):
            return np.array([1.0])

    monkeypatch.setattr(prediction_engine, "load_random_forest", lambda: Model())
    monkeypatch.setattr(
        prediction_engine,
        "_load_identifier_encoders",
        lambda data: {},
    )
    data = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=2, freq="5min"),
        "route_id": ["R", "R"],
        "stop_id": ["S", "S"],
        "vehicle_id": ["V", "V"],
        "delay_seconds": [1, 2],
    })
    with pytest.raises(ValueError, match="three valid historical"):
        prediction_engine.predict_with_random_forest(
            "R", "S", "V", pd.Timestamp("2025-01-02"), data
        )


def test_prediction_rejects_non_future_time(monkeypatch):
    class Model:
        def predict(self, frame):
            return np.array([1.0])

    monkeypatch.setattr(prediction_engine, "load_random_forest", lambda: Model())
    data = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=4, freq="5min"),
        "route_id": ["R"] * 4,
        "stop_id": ["S"] * 4,
        "vehicle_id": ["V"] * 4,
        "delay_seconds": [10, 20, 30, 40],
        "is_holiday": [0] * 4,
        "rainfall": [0.0] * 4,
        "temperature": [18.0] * 4,
    })
    with pytest.raises(ValueError, match="later than the latest"):
        prediction_engine.predict_with_random_forest(
            "R", "S", "V", pd.Timestamp("2024-12-31"), data
        )


def test_plotly_analytics_charts_render_mixed_identifiers():
    data = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=4, freq="h"),
        "route_id": pd.Series([7, "R", None, "R"], dtype=object),
        "stop_id": pd.Series(["S", 2, None, 2], dtype=object),
        "delay_seconds": [20, 40, 30, 50],
        "travel_time_seconds": [100, 120, 110, 130],
    })
    for figure in (
        plot_route(data), plot_stop(data), plot_hourly(data),
        plot_hourly(data, "travel_time_seconds"), plot_daily(data),
        plot_delay_distribution(data),
    ):
        assert figure is not None
        assert figure.layout.template is not None
    forecast = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=2, freq="h"),
        "actual_delay_seconds": [10, 20],
        "predicted_delay_seconds": [11, 19],
    })
    assert len(plot_forecast(forecast, "Test", "Holdout").data) == 2


def test_saved_random_forest_matches_application_feature_contract():
    model = prediction_engine.load_random_forest()
    if model is None:
        pytest.skip("No trained Random Forest artifact in this checkout")
    assert list(model.feature_names_in_) == prediction_engine.PREDICTION_FEATURES


def test_all_dashboard_sections_render_without_uncaught_errors():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=120).run()
    for section in [
        "Prediction Center",
        "Model Comparison",
        "Data Analytics",
        "Forecast Visualization",
        "About",
        "Home",
    ]:
        app.sidebar.radio[0].set_value(section).run(timeout=120)
        assert not app.exception, f"{section}: {[str(item.value) for item in app.exception]}"
        if section == "Prediction Center":
            prediction_button = [
                button for button in app.button
                if button.label == "Generate delay prediction"
            ]
            if prediction_button:
                prediction_button[0].click().run(timeout=120)
                assert not app.exception, [
                    str(item.value) for item in app.exception
                ]
                assert not app.error, [item.value for item in app.error]


def test_application_import():
    import app.streamlit_app
