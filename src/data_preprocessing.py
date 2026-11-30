"""Reproduce the deterministic cleaning, sample and split from Sprint 1."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT, load_config, read_json, write_json
from src.data_ingestion import CATEGORICAL, NONNEGATIVE, NUMERIC, RATE_COLUMNS, read_health_csv


def clean(frame, target):
    cleaned = frame.copy()
    for column in CATEGORICAL:
        cleaned[column] = cleaned[column].astype("object").str.strip().replace("", np.nan)
    for column in NUMERIC:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid_values = {}
    bounds = {column: (0, 100) for column in RATE_COLUMNS}
    bounds.update({column: (0, np.inf) for column in NONNEGATIVE})
    bounds.update({"Education Index": (0, 1), "Year": (1, 9999)})
    for column, (lower, upper) in bounds.items():
        invalid = cleaned[column].notna() & ~cleaned[column].between(lower, upper)
        if column == "Year":
            invalid |= cleaned[column].notna() & cleaned[column].mod(1).ne(0)
        invalid_values[column] = int(invalid.sum())
        cleaned.loc[invalid, column] = np.nan
    before = len(cleaned)
    cleaned.dropna(subset=[target], inplace=True)
    missing_target = before - len(cleaned)
    before_duplicates = len(cleaned)
    cleaned.drop_duplicates(inplace=True, ignore_index=True)
    return cleaned, {
        "raw_rows": len(frame), "cleaned_rows": len(cleaned), "columns": len(frame.columns),
        "missing_cells_before": int(frame.isna().sum().sum()),
        "missing_cells_after": int(cleaned.isna().sum().sum()),
        "dropped_targets": missing_target, "duplicates_removed": before_duplicates - len(cleaned),
        "invalid_by_field": invalid_values,
        "improvement_outside_review_range": int(cleaned["Improvement in 5 Years (%)"].abs().gt(100).sum()),
        "rows_labelled_covid_before_2020": int((cleaned["Disease Name"].eq("COVID-19") & cleaned["Year"].lt(2020)).sum()),
    }


def make_splits(cleaned, size, seed, test_size):
    if len(cleaned) < size:
        raise ValueError(f"Sampling requires {size:,} valid rows. Found {len(cleaned):,}.")
    sample = cleaned.sample(n=size, random_state=seed).reset_index(drop=True)
    train, test = train_test_split(sample, test_size=test_size, random_state=seed, shuffle=True)
    return sample, train, test


def run(config):
    data = config["data"]
    contract = read_json(ROOT / data["contract"])
    target = data["target"]
    frame = read_health_csv(ROOT / data["ingested"])
    cleaned, summary = clean(frame, target)
    del frame
    sample, train, test = make_splits(cleaned, data["sample_size"], data["seed"], data["test_size"])
    features = contract["feature_columns"]
    keys = contract["audit_key_columns"]
    train_keys = pd.MultiIndex.from_frame(train[keys].drop_duplicates())
    test_keys = pd.MultiIndex.from_frame(test[keys])
    summary.update({
        "modeling_rows": len(sample), "train_rows": len(train), "test_rows": len(test),
        "shared_test_key_fraction": float(test_keys.isin(train_keys).mean()),
        "disease_count": int(cleaned["Disease Name"].nunique()), "country_count": int(cleaned["Country"].nunique()),
        "year_min": int(cleaned["Year"].min()), "year_max": int(cleaned["Year"].max()),
    })
    out = ROOT / data["processed"]
    out.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "cleaned_health_data": cleaned, "modeling_data": sample, "X_train": train[features],
        "X_test": test[features], "y_train": train[[target]], "y_test": test[[target]],
    }.items():
        table.to_csv(out / f"{name}.csv", index=False)
    quartiles = train.select_dtypes("number").quantile([0.25, 0.75])
    low, high = quartiles.loc[0.25], quartiles.loc[0.75]
    width = high - low
    numeric = train[quartiles.columns]
    summary["training_iqr_flags"] = (numeric.lt(low - 1.5 * width) | numeric.gt(high + 1.5 * width)).sum().to_dict()
    write_json(out / "quality.json", summary)
    print(f"Cleaned {len(cleaned):,} rows. Approved sample: {len(sample):,}. Split: {len(train):,}/{len(test):,}.")


if __name__ == "__main__":
    run(load_config())
