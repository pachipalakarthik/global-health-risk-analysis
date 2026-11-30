"""Verify fold-only transformations and the checked-in deployment pipeline."""
import pickle

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, read_json
from src.inference import load_bundle, make_input
from src.model_building import ESTIMATORS, make_pipeline
from src.model_evaluation import regression_metrics


def test_all_estimators_fit_and_reload_with_unknown_categories():
    config = load_config()
    contract = read_json(ROOT / config["data"]["contract"])
    _, schema = load_bundle(ROOT)
    row = {field["name"]: field["default"] for field in schema["fields"]}
    X = pd.concat([make_input(row, schema)] * 12, ignore_index=True)
    X.loc[9:, "Country"] = "Unseen label"
    X["Per Capita Income (USD)"] = np.arange(12, dtype=float) * 100
    y = np.arange(12, dtype=float)
    for name in ESTIMATORS:
        model = make_pipeline(name, contract, 42).fit(X.iloc[:9], y[:9])
        numeric = model.named_steps["preprocess"].named_transformers_["numeric"]
        if name == "Linear Regression":
            income_index = contract["numeric_features"].index("Per Capita Income (USD)")
            assert numeric.named_steps["scale"].mean_[income_index] == X.iloc[:9]["Per Capita Income (USD)"].mean()
        else:
            assert "scale" not in numeric.named_steps
        predictions = model.predict(X.iloc[9:])
        assert np.isfinite(predictions).all()
        np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict(X.iloc[9:]), predictions)


def test_report_winner_is_selected_using_cv_only():
    reports = ROOT / "reports"
    table = pd.read_csv(reports / "model_comparison.csv")
    report = read_json(reports / "metrics.json")
    assert set(table["Model"]) == set(ESTIMATORS)
    assert report["selected_model"] == table.loc[table["CV RMSE"].idxmin(), "Model"]
    assert report["evaluation_rows"] == 40_000
    assert report["mode"] == "full"


def test_error_metrics_known_values():
    assert regression_metrics([1, 2, 3], [1, 2, 3]) == {"mae": 0.0, "rmse": 0.0, "r2": 1.0}
