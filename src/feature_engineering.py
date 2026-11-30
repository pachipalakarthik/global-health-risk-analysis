"""Keep the approved features and prepare compact descriptive artifacts."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ROOT, load_config, read_json, write_json

DESCRIPTIONS = {
    "Country": ("category", "Country label recorded in the dataset."),
    "Year": ("year", "Recorded observation year."),
    "Disease Name": ("category", "Disease label recorded in the dataset."),
    "Age Group": ("category", "Age-band label."),
    "Gender": ("category", "Gender label as recorded."),
    "Healthcare Access (%)": ("percent", "Recorded measure of healthcare access."),
    "Doctors per 1000": ("per 1,000 people", "Recorded doctor availability."),
    "Hospital Beds per 1000": ("per 1,000 people", "Recorded hospital-bed availability."),
    "Per Capita Income (USD)": ("USD per person", "Recorded income per person."),
    "Education Index": ("index", "Recorded education index."),
    "Urbanization Rate (%)": ("percent", "Recorded urbanization rate."),
}


def make_preprocessor(contract, scale=False):
    number_steps = [("impute", SimpleImputer(strategy=contract["numeric_imputation"]))]
    if scale:
        number_steps.append(("scale", StandardScaler()))
    category_steps = Pipeline([
        ("impute", SimpleImputer(strategy=contract["categorical_imputation"])),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(number_steps), contract["numeric_features"]),
        ("categorical", category_steps, contract["categorical_features"]),
    ], sparse_threshold=1.0)


def build_schema(X, contract):
    fields = []
    for name in contract["feature_columns"]:
        unit, description = DESCRIPTIONS[name]
        column = X[name].dropna()
        field = {"name": name, "unit": unit, "description": description}
        if name in contract["categorical_features"]:
            choices = sorted(str(value) for value in column.unique())
            field.update(type="string", choices=choices, default=str(column.mode().iloc[0]))
        else:
            field.update(type="number", minimum=float(column.min()), maximum=float(column.max()),
                         default=float(column.median()))
        fields.append(field)
    return {"target": contract["target"], "prediction_unit": "percent", "fields": fields,
            "required_columns": contract["feature_columns"]}


def run(config):
    data = config["data"]
    contract = read_json(ROOT / data["contract"])
    location = ROOT / data["processed"]
    reports = ROOT / config["outputs"]["reports"]
    X = pd.read_csv(location / "X_train.csv")
    y = pd.read_csv(location / "y_train.csv")[data["target"]]
    if list(X.columns) != contract["feature_columns"] or len(X) != len(y):
        raise ValueError("Training files do not match the approved feature contract.")
    summary = read_json(location / "quality.json")
    summary["retained_features"] = contract["feature_columns"]
    summary["excluded_features"] = contract["excluded_features"]
    summary["engineered_features"] = []
    summary["feature_decision"] = "Sprint 3 tested two products and a feature filter. The original 11 fields were retained."
    train = X.assign(**{data["target"]: y})
    for name, field in [("country", "Country"), ("disease", "Disease Name"), ("year", "Year")]:
        grouped = train.groupby(field)[data["target"]].agg(["mean", "size"]).reset_index()
        summary[f"by_{name}"] = grouped.rename(columns={field: "label", "size": "rows"}).to_dict("records")
    summary["training_indicator_means"] = train[contract["numeric_features"]].mean().to_dict()
    summary["training_target_correlations"] = train[contract["numeric_features"]].corrwith(y).to_dict()
    write_json(reports / "data_summary.json", summary)
    write_json(reports / "training_feature_schema.json", build_schema(X, contract))
    print(f"Prepared insights and the schema for {len(X.columns)} raw inputs.")


if __name__ == "__main__":
    run(load_config())
