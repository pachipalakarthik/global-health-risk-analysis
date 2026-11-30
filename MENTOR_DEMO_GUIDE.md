# Mentor demonstration

## 10–15 minute sequence

| Time | Show | What to say |
|---|---|---|
| 0–2 min | Home and the three notebooks | “I estimate disease prevalence as a percentage. Sprint 1 audited one million records, Sprint 2 compared five regressors, and Sprint 3 froze a Gradient Boosting pipeline for evaluation.” |
| 2–4 min | VS Code, `params.yaml` and `dvc dag` | “The approved 200,000-row sample was reproduced exactly. DVC connects ingestion, preprocessing, feature engineering, training and evaluation.” |
| 4–6 min | `src/data_preprocessing.py`, `src/feature_engineering.py` | “The deterministic cleaning kept all rows. Two engineered products and a feature filter were tested earlier. The final contract keeps 11 raw inputs and uses training-only imputation and encoding.” |
| 6–8 min | `reports/model_comparison.csv`, MLflow, Optuna child runs | “All candidates see the same three training folds. Optuna chooses the parameters for each tree model. I use mean cross-validation RMSE to lock the overall winner before scoring the holdout.” |
| 8–10 min | Prediction form and monitoring | “The app loads the trusted Pickle pipeline and checks the raw inputs. The mean baseline won, so changing a valid feature does not change this model's estimate. The logs record aggregate operational signals without recording raw inputs.” |
| 10–12 min | Model performance and data insights | “The holdout was already inspected in Sprint 3. The scores remain near the mean baseline, with little usable predictive signal for these records.” |
| 12–15 min | Docker, GitHub Actions or Community Cloud if verified | “The same inference artifacts serve each environment. I verified any target I'm showing before the presentation.” |

For a 5-minute demonstration, show the DVC DAG and the preserved split, one MLflow comparison, then run one Streamlit prediction and explain why it is a constant. Keep the local app and MLflow open before the meeting. Start `python main.py --mode demo` only if there is time to show training. Demo results are labeled and saved separately.

## Code tour

| File | Purpose |
|---|---|
| `src/config.py` | Loads YAML settings and checks the approved data contract. |
| `src/data_ingestion.py` | Verifies the source CSV and copies it into the pipeline. |
| `src/data_preprocessing.py` | Reproduces deterministic cleaning and the approved random sample and split. |
| `src/feature_engineering.py` | Builds the input schema, descriptive summaries and fold-fitted preprocessing. |
| `src/model_building.py` | Compares five regressors on the same folds, runs Optuna and logs to MLflow. |
| `src/model_evaluation.py` | Scores the locked winner and creates saved reports and plots. |
| `src/inference.py` | Validates raw inputs, loads the trusted pipeline, and writes compact monitoring logs. |
| `main.py` and `app.py` | Run the workflow or local inference and display the Streamlit interface. |

## Viva questions

1. **What is the target?** Prevalence Rate (%), expressed directly in percentage units.
2. **Why regression?** The target is continuous.
3. **What is MAE?** The average absolute error in percentage points.
4. **What is RMSE?** The square root of mean squared error. It emphasizes larger errors.
5. **What is R²?** A comparison of squared errors with the error from predicting the evaluation mean.
6. **Can R² be negative?** Yes. It happens when the model has more error than that reference.
7. **Why use a dummy model?** It tells us whether inputs improve predictions over the training average.
8. **Why did the dummy win?** It had the lowest mean cross-validation RMSE. The dataset shows weak feature signal.
9. **What is leakage?** Information reaches training or validation that would not be available at prediction time.
10. **What did you exclude?** Fields such as recovery rate and five-year improvement had questionable timing. Disease category was inconsistent.
11. **What did you do about duplicates?** The cleaning rules checked exact duplicates. None were removed in the supplied dataset.
12. **Did you remove extreme prevalence?** Valid extremes were retained. The IQR check flagged no original training values.
13. **Why use 200,000 rows?** It was the approved modeling budget. The complete one-million-row cleaned file was saved separately.
14. **What does seed 42 do?** It makes probabilistic steps repeatable with equivalent data and library versions.
15. **What is a pipeline?** It fits and applies preprocessing and regression in one object.
16. **What does ColumnTransformer do?** It sends different columns through their appropriate transformations.
17. **What does OneHotEncoder do?** It creates category indicator columns and can accept unseen categories via its ignore setting.
18. **Why use StandardScaler selectively?** It is used for Linear Regression. Tree splits rely on ordering.
19. **Why use cross-validation?** It checks candidates on multiple portions of the training data under a shared evaluation procedure.
20. **What is Optuna?** It runs trials over configured hyperparameters and records the best objective value.
21. **What is the tuning objective?** Minimize mean validation RMSE across three folds.
22. **Why are DummyRegressor and Linear Regression untuned?** The chosen baseline configurations have no meaningful tuning space here.
23. **What is MLflow?** A tracker for runs, parameters, scores and files.
24. **What is a nested run?** A child run representing one trial inside the parent model run.
25. **What is DVC?** A tool that tracks data versions and reruns stages when their dependencies or parameters change.
26. **What is `dvc.lock` for?** It records the inputs, outputs and parameter values from a successful execution.
27. **What is Git?** Version control for code and small project files.
28. **What is GitHub?** The host for the repository, collaboration, and CI runs.
29. **What does GitHub Actions do here?** It checks dependencies, syntax, tests, and whether the app image and health endpoint work.
30. **What is Pickle?** Python object serialization. The app loads the project's trusted artifact using its matching scikit-learn version.
31. **What is Streamlit?** The Python framework that renders the input form and saved reports.
32. **What is a Docker image?** A package with the application, dependencies and runtime.
33. **What is a container?** An executing instance of an image.
34. **How does Community Cloud deploy?** It reads the connected GitHub repository and runs its Streamlit entry point.
35. **What does monitoring show?** Prediction counts, range, latency and errors. Accuracy requires observed future outcomes.
36. **Why is the holdout qualified?** It was inspected in Sprint 3 and shares grouped keys with many training rows. It represents rows drawn from the same source.
37. **Is the model clinically validated?** The project demonstrates an educational ML workflow. Its scores and dataset limitations provide little evidence for clinical use.
