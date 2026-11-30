"""Check the deterministic Sprint 1 cleaning and split contract."""
import numpy as np
import pandas as pd
import pytest

from src.data_ingestion import CATEGORICAL, EXPECTED, read_health_csv
from src.data_preprocessing import clean, make_splits


def test_clean_normalizes_and_keeps_valid_extremes():
    row = {field: 1 for field in EXPECTED}
    row.update({field: "category" for field in CATEGORICAL})
    row.update(Country=" India ", Year=2020, **{"Prevalence Rate (%)": 100})
    frame = pd.DataFrame([row, row, {**row, "Prevalence Rate (%)": -1},
                          {**row, "Education Index": 2, "Prevalence Rate (%)": 0}])
    cleaned, audit = clean(frame, "Prevalence Rate (%)")
    assert cleaned["Country"].tolist() == ["India", "India"]
    assert cleaned["Prevalence Rate (%)"].tolist() == [100, 0]
    assert np.isnan(cleaned.iloc[1]["Education Index"])
    assert audit["dropped_targets"] == audit["duplicates_removed"] == 1


def test_sample_split_is_repeatable_and_disjoint():
    data = pd.DataFrame({"row": range(60)})
    first = make_splits(data, 40, 42, 0.2)
    second = make_splits(data, 40, 42, 0.2)
    assert [len(table) for table in first] == [40, 32, 8]
    for actual, expected in zip(first, second):
        pd.testing.assert_frame_equal(actual, expected)
    assert first[1].index.intersection(first[2].index).empty


def test_ingestion_fails_clearly_for_wrong_schema(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("Country\nIndia\n")
    with pytest.raises(ValueError, match="Invalid dataset columns"):
        read_health_csv(path)
