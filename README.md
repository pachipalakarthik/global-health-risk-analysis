# Global Health Risk Analysis & Prediction System

An educational regression project that tests whether demographic and healthcare features help estimate **Prevalence Rate (%)**. It carries forward the three completed Colab notebooks and adds a Windows-friendly machine learning pipeline and inference application.

## Data and pipeline

The original and cleaned datasets each have 1,000,000 rows and 22 fields. The regenerated cleaned, modeling and split CSVs match Sprint 1 byte for byte. Seed 42 reproduces the approved 200,000-row sample and the 160,000/40,000 split. Cleaning standardizes headings and text and checks for invalid targets, invalid inputs and duplicates. Valid extremes are retained.

The deployed input contract keeps 11 raw fields. Sprint 3's engineered products and feature filter were rejected after cross-validation. Numeric and categorical imputation and one-hot encoding are fitted in each fold. Scaling is used for Linear Regression. The tree pipelines retain the numeric scale. Five models use three identical shuffled training folds, and Optuna tests ten configurations per tunable tree model. MLflow tracks models and nested trials, and DVC connects the five stages. The winning fitted pipeline and raw schema are saved in `models/`.

| Path | Purpose |
|---|---|
| `src/`, `main.py`, `params.yaml` | Ingestion, cleaning, feature preparation, training, evaluation and configuration |
| `dvc.yaml`, `dvc.lock`, `.dvc/` | Reproducible run with local data versioning |
| `reports/`, `mlflow.db`, `mlruns/` | Actual model comparisons, holdout metrics, plots and tracked runs |
| `app.py`, `models/`, `src/inference.py` | Local Streamlit and trusted Pickle inference |
| `Dockerfile`, `.github/workflows/ci.yaml`, `tests/` | Container configuration, CI and automated verification |

## Official results

| Model | Mean training CV RMSE |
|---|---:|
| DummyRegressor | 5.742435 |
| Gradient Boosting | 5.742480 |
| Random Forest | 5.742631 |
| Decision Tree | 5.743323 |
| Linear Regression | 5.743925 |

The **mean DummyRegressor** had the lowest cross-validation RMSE and was evaluated after selection was locked. On the previously evaluated Sprint 3 holdout, it had MAE **5.017988**, RMSE **5.780846**, and R² **−0.0000009**. Sprint 3’s Gradient Boosting had RMSE **5.781036** on the same rows. The difference is too small to suggest a useful improvement. The selected pipeline predicts the training mean for every valid input, so its feature permutation importance is zero.

The CSV has inconsistent disease-category and date labels. Its provenance remains unverified. About 73.82% of test rows share a country, year, disease, age group and gender key with the training partition. These results describe held-out records from the same dataset. Clinical or forecasting use would require suitable, independently verified data.

## Start here

Use Python 3.12. Inference dependencies are in `requirements.txt`. Training and tests use `requirements-dev.txt`. [Run it on Windows](EXECUTION_GUIDE.md), then use the [mentor demo guide](MENTOR_DEMO_GUIDE.md) and the [deployment guide](DEPLOYMENT_GUIDE.md). The [test report](TEST_REPORT.md) and [file manifest](FILE_MANIFEST.md) document what was executed and included.

The app loads the saved model and reports without accessing the training data. Its local prediction log records timing, status, model version and prediction value. Accuracy monitoring requires observed outcomes.
