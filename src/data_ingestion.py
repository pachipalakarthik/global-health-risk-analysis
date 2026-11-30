"""Validate and copy the supplied source CSV."""
import shutil

import pandas as pd

from src.config import ROOT, load_config

CATEGORICAL = [
    "Country", "Disease Name", "Disease Category", "Age Group", "Gender",
    "Treatment Type", "Availability of Vaccines/Treatment",
]
RATE_COLUMNS = [
    "Prevalence Rate (%)", "Incidence Rate (%)", "Mortality Rate (%)",
    "Healthcare Access (%)", "Recovery Rate (%)", "Urbanization Rate (%)",
]
NONNEGATIVE = [
    "Population Affected", "Doctors per 1000", "Hospital Beds per 1000",
    "Average Treatment Cost (USD)", "DALYs", "Per Capita Income (USD)",
]
NUMERIC = RATE_COLUMNS + NONNEGATIVE + ["Education Index", "Year", "Improvement in 5 Years (%)"]
EXPECTED = CATEGORICAL + NUMERIC


def read_health_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Place the supplied CSV at {path}")
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"Could not read {path.name} as a CSV: {error}") from error
    frame.columns = frame.columns.str.strip().str.replace(r"\s+", " ", regex=True)
    if not frame.columns.is_unique or set(frame.columns) != set(EXPECTED):
        missing = sorted(set(EXPECTED) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(EXPECTED))
        raise ValueError(f"Invalid dataset columns. Missing {missing}. Extra {extra}.")
    return frame


def run(config):
    source = ROOT / config["data"]["raw"]
    destination = ROOT / config["data"]["ingested"]
    frame = read_health_csv(source)
    print(f"Ingested {len(frame):,} rows and {len(frame.columns)} columns. Target: {config['data']['target']}.")
    print(frame.dtypes.to_string())
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


if __name__ == "__main__":
    run(load_config())
