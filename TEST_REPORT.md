# Sprint 4 verification report

**Test environment** — Linux, Python 3.12.14, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3, Streamlit 1.54.0, MLflow 3.9.0, Optuna 4.7.0, DVC 3.66.1 and pytest 8.4.2. Windows setup is documented for the laptop demonstration.

| Check | Command or method | Status and actual result |
|---|---|---|
| Python syntax and imports | `python -m compileall -q src tests app.py main.py`, import `app` | Passed. |
| Git and data tracking | `git init`, `dvc init`, `dvc add 'data/raw/Global Health Statistics.csv'`, `git check-ignore` | Passed locally. The raw data is DVC-tracked and the deployment model and reports are stageable with Git. |
| DVC execution | `dvc dag`, `dvc repro`, `dvc status`, `dvc metrics show` | Passed. Five stages generated the lock and model reports. A second reproduction reported the pipeline up to date. |
| Ingestion and preprocessing | DVC ingestion and preprocessing plus byte-for-byte comparison to Sprint 1 | Passed. 1,000,000 cleaned rows, 200,000 modeling rows, 160,000 train and 40,000 test. All six CSVs matched. |
| Feature workflow | DVC feature engineering, schema and fold-transformation tests | Passed. Retained the 11 raw fields and no engineered columns. |
| Full models and Optuna | `dvc repro` | Passed. Five model candidates and 30 Optuna trials, using three common training CV folds. Mean DummyRegressor won by CV RMSE before holdout scoring. |
| Quick demo | `python main.py --mode demo` | Passed. Five candidates and six trials. Random Forest won demo CV. Demo holdout RMSE was 5.755619 on 2,000 rehearsal rows. These are separate from the official model and metrics. |
| MLflow | SQLite, MLflow client search and artifact listing, `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Passed. 30 completed full trials, six completed demo trials, model files listed from the relocated database, local UI HTTP 200. |
| Pickle and raw inference | Automated tests plus a separate production-only environment | Passed. Trusted model loaded and estimated 10.063% on the default form. All five pipeline types passed the round-trip test. |
| Automated tests | `python -m pytest tests -v` | Passed. Ten tests in the project and ten in a Git-staged checkout that excluded the datasets. |
| Streamlit | Streamlit AppTest plus `python -m streamlit run app.py` with production dependencies | Passed. Four pages loaded, prediction generated a CSV event, and the health endpoint returned HTTP 200. Inference worked without datasets and without Optuna, MLflow or DVC installed. |
| Docker image | Dockerfile and production dependency smoke test | Docker execution pending. The workspace had no Docker CLI or daemon socket. On a machine with Docker, run `docker build -t global-health-app .`, then `docker run --rm -p 8502:8501 global-health-app`. Verify HTTP 200 at `http://localhost:8502/_stcore/health` and submit a prediction. |
| GitHub Actions | Workflow YAML parsed, equivalent local Python checks executed from Git-staged files | Local checks passed. Hosted Actions remains pending until the repository is pushed. The workflow includes a real container build and health check. |
| Streamlit Community Cloud | Prepared deployment files and verified the documented account flow | Deployment pending. Requires GitHub and Streamlit authorization. Open the deployed URL, visit Prediction and check the default result after your deployment succeeds. |

## Fixes made during execution

The first DVC run reached model building and failed on a missing JSON import. The import was added and the full DVC run then completed. The initial production-only UI harness timed out at the default cold-start limit. The verification used a 20-second AppTest timeout and limited BLAS threads, and the real form and HTTP checks passed. The generated MLflow database was copied with relative artifact paths for use in the extracted project. The tracking client and HTTP check were repeated against the relocated copy.
