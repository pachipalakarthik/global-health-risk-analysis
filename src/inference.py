"""Validate raw inputs, run the trusted pipeline and keep aggregate-friendly logs."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import pickle
from threading import Lock

import pandas as pd
import sklearn

LOG_FIELDS = ["timestamp_utc", "model_version", "prediction_percent", "latency_ms", "status"]
LOG_LOCK = Lock()


def load_bundle(root):
    schema = json.loads((root / "models/input_schema.json").read_text(encoding="utf-8"))
    if schema["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"This model requires scikit-learn {schema['sklearn_version']}.")
    with (root / "models/best_pipeline.pkl").open("rb") as file:
        model = pickle.load(file)
    return model, schema


def make_input(values, schema):
    row = {}
    for field in schema["fields"]:
        name = field["name"]
        if name not in values:
            raise ValueError(f"Missing input: {name}")
        value = values[name]
        if field["type"] == "string":
            if value not in field["choices"]:
                raise ValueError(f"Choose a listed value for {name}.")
        else:
            try:
                value = float(value)
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"Enter a number for {name}.") from error
            if not math.isfinite(value) or not field["minimum"] <= value <= field["maximum"]:
                raise ValueError(f"{name} must be between {field['minimum']:g} and {field['maximum']:g}.")
            if name == "Year" and not value.is_integer():
                raise ValueError("Year must be a whole number.")
        row[name] = value
    return pd.DataFrame([row], columns=schema["required_columns"])


def predict_percent(model, frame):
    result = float(model.predict(frame)[0])
    if not math.isfinite(result) or not 0 <= result <= 100:
        raise RuntimeError("The model returned a value outside the valid 0–100% range. No prediction was displayed.")
    return result


def log_prediction(path, model_version, status, latency_ms, prediction=None):
    path = Path(path)
    with LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
            if not exists:
                writer.writeheader()
            writer.writerow({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_version": model_version, "status": status,
                "latency_ms": round(latency_ms, 3),
                "prediction_percent": "" if prediction is None else round(prediction, 6),
            })


def monitoring_summary(path):
    path = Path(path)
    if not path.is_file():
        return {}
    with LOG_LOCK, path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return {}
    predictions = [float(row["prediction_percent"]) for row in rows if row["status"] == "success"]
    return {
        "Predictions": len(predictions),
        "Mean prediction (%)": sum(predictions) / len(predictions) if predictions else None,
        "Min prediction (%)": min(predictions, default=None),
        "Max prediction (%)": max(predictions, default=None),
        "Invalid inputs": sum(row["status"] == "invalid" for row in rows),
        "Prediction errors": sum(row["status"] == "error" for row in rows),
        "Mean latency (ms)": sum(float(row["latency_ms"]) for row in rows) / len(rows),
    }
