"""Exercise inputs, output units, logs and real Streamlit interactions."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.inference import load_bundle, log_prediction, make_input, monitoring_summary, predict_percent


def test_official_model_predicts_from_raw_schema():
    model, schema = load_bundle(ROOT)
    values = {field["name"]: field["default"] for field in schema["fields"]}
    frame = make_input(values, schema)
    assert list(frame.columns) == schema["required_columns"]
    assert schema["target"] not in frame.columns
    assert 0 <= predict_percent(model, frame) <= 100
    values["Year"] = -1
    with pytest.raises(ValueError, match="Year"):
        make_input(values, schema)
    with pytest.raises(FileNotFoundError):
        load_bundle(ROOT / "missing-test-folder")


def test_out_of_range_prediction_is_not_clipped():
    class InvalidRegressor:
        def predict(self, frame):
            return [110]

    with pytest.raises(RuntimeError, match="outside"):
        predict_percent(InvalidRegressor(), None)


def test_monitoring_stores_no_raw_inputs(tmp_path):
    location = tmp_path / "predictions.csv"
    log_prediction(location, "test", "success", 3, 9.5)
    log_prediction(location, "test", "invalid", 1)
    log_prediction(location, "test", "error", 2)
    summary = monitoring_summary(location)
    assert summary["Predictions"] == summary["Invalid inputs"] == summary["Prediction errors"] == 1
    assert summary["Mean prediction (%)"] == 9.5
    assert summary["Mean latency (ms)"] == 2
    assert "Country" not in location.read_text()


def test_all_pages_and_prediction_button(tmp_path, monkeypatch):
    log_path = tmp_path / "app_predictions.csv"
    monkeypatch.setenv("HEALTH_LOG_PATH", str(log_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert any(metric.label == "Cleaned records" for metric in app.metric)
    app.sidebar.radio[0].set_value("Prediction").run()
    assert not app.exception
    assert len(app.selectbox) + len(app.number_input) == 11
    app.button[0].click().run()
    assert not app.exception
    assert any(metric.label == "Estimated prevalence" and metric.value.endswith("%") for metric in app.metric)
    assert monitoring_summary(log_path)["Predictions"] == 1
    for page in ("Model performance", "Data insights"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
