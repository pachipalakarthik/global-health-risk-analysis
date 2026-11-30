"""Train and compare independent regression pipelines on identical folds."""
import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import ROOT, load_config, output_paths, read_json, write_json
from src.feature_engineering import build_schema, make_preprocessor

ESTIMATORS = {
    "DummyRegressor": DummyRegressor,
    "Linear Regression": LinearRegression,
    "Decision Tree": DecisionTreeRegressor,
    "Random Forest": RandomForestRegressor,
    "Gradient Boosting": GradientBoostingRegressor,
}
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def make_pipeline(name, contract, seed, params=None):
    parameters = dict(params or {})
    if name in ("Decision Tree", "Random Forest", "Gradient Boosting"):
        parameters["random_state"] = seed
    if name == "Random Forest":
        parameters["n_jobs"] = 1
    return Pipeline([
        ("preprocess", make_preprocessor(contract, scale=name == "Linear Regression")),
        ("regressor", ESTIMATORS[name](**parameters)),
    ])


def cv_scores(pipeline, X, y, folds, jobs):
    scores = cross_validate(pipeline, X, y, cv=folds, n_jobs=jobs, scoring=SCORING,
                            return_train_score=True, error_score="raise")
    return {
        "CV RMSE": float(-scores["test_rmse"].mean()),
        "Validation MAE": float(-scores["test_mae"].mean()),
        "Validation R²": float(scores["test_r2"].mean()),
        "CV fit R²": float(scores["train_r2"].mean()),
        "CV RMSE std": float(scores["test_rmse"].std()),
    }


def objective_dt(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 100, 800),
        "min_samples_split": trial.suggest_int("min_samples_split", 200, 1500),
    }


def objective_rf(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 12, 28, step=4),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 150, 900),
        "max_features": trial.suggest_categorical("max_features", [0.4, 0.7, 1.0]),
    }


def objective_gb(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 10, 30, step=5),
        "max_depth": trial.suggest_int("max_depth", 1, 2),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 100, 700),
        "subsample": trial.suggest_categorical("subsample", [0.85, 1.0]),
    }


SEARCH_SPACES = {"Decision Tree": objective_dt, "Random Forest": objective_rf,
                 "Gradient Boosting": objective_gb}


def tracking_experiment(config, mode):
    settings = config["tracking"]
    mlflow.set_tracking_uri(settings["uri"])
    name = settings["experiment"] + ("_Demo" if mode == "demo" else "")
    experiment = mlflow.get_experiment_by_name(name)
    if experiment:
        return experiment.experiment_id
    location = (Path(settings["artifact_root"]) / name).as_posix()
    return mlflow.create_experiment(name, artifact_location=location)


def load_training(config, mode):
    data = config["data"]
    path = ROOT / data["processed"]
    contract = read_json(ROOT / data["contract"])
    X = pd.read_csv(path / "X_train.csv")
    y = pd.read_csv(path / "y_train.csv")[data["target"]]
    if list(X.columns) != contract["feature_columns"] or len(X) != len(y) or len(X) != contract["train_rows"]:
        raise ValueError("Training files must match the Sprint 1 schema and row counts. Run preparation first.")
    if mode == "demo":
        X = X.sample(n=config["training"]["demo_rows"], random_state=data["seed"])
        return train_test_split(X, y.loc[X.index], test_size=config["training"]["demo_validation_size"],
                                random_state=data["seed"])
    return X, None, y, None


def log_scores(scores):
    metrics = {
        "cv_rmse": scores["CV RMSE"], "cv_mae": scores["Validation MAE"],
        "cv_r2": scores["Validation R²"], "cv_fit_r2": scores["CV fit R²"],
        "cv_rmse_std": scores["CV RMSE std"],
    }
    mlflow.log_metrics(metrics)


def run(config, mode):
    X_train, _, y_train, _ = load_training(config, mode)
    contract = read_json(ROOT / config["data"]["contract"])
    train = config["training"]
    seed = config["data"]["seed"]
    n_trials = train["demo_trials"] if mode == "demo" else train["trials"]
    folds = list(KFold(n_splits=train["folds"], shuffle=True, random_state=seed).split(X_train))
    model_dir, reports = output_paths(config, mode)
    work = reports / "training"
    work.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    experiment = tracking_experiment(config, mode)

    comparison, trial_rows = [], []
    best_rmse = np.inf
    for name in ESTIMATORS:
        with mlflow.start_run(experiment_id=experiment, run_name=name):
            mlflow.log_params({
                "model": name, "mode": mode, "approved_modeling_rows": config["data"]["sample_size"],
                "train_rows": len(X_train), "validation": "Shuffled KFold", "folds": len(folds),
                "seed": seed, "numeric_imputation": contract["numeric_imputation"],
                "numeric_scaling": name == "Linear Regression", "categorical_imputation": contract["categorical_imputation"],
                "one_hot_unknown": "ignore", "features": json.dumps(contract["feature_columns"]),
                "engineered_features": "[]",
            })
            start = perf_counter()
            if name in SEARCH_SPACES:
                def objective(trial):
                    parameters = SEARCH_SPACES[name](trial)
                    with mlflow.start_run(experiment_id=experiment, nested=True, run_name=f"trial-{trial.number}"):
                        mlflow.log_params({"trial_number": trial.number, "model": name, **parameters})
                        pipeline = make_pipeline(name, contract, seed, parameters)
                        scores = cv_scores(pipeline, X_train, y_train, folds, train["jobs"])
                        log_scores(scores)
                    trial.set_user_attr("scores", scores)
                    trial_rows.append({"Model": name, "Trial": trial.number,
                                       "Parameters": json.dumps(parameters), **scores})
                    return scores["CV RMSE"]

                study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
                study.optimize(objective, n_trials=n_trials)
                parameters = study.best_params
                scores = study.best_trial.user_attrs["scores"]
                optimization_seconds = perf_counter() - start
            else:
                parameters = {}
                scores = cv_scores(make_pipeline(name, contract, seed), X_train, y_train, folds, train["jobs"])
                optimization_seconds = 0.0

            pipeline = make_pipeline(name, contract, seed, parameters)
            start = perf_counter()
            pipeline.fit(X_train, y_train)
            fit_time = perf_counter() - start
            start = perf_counter()
            pipeline.predict(X_train.iloc[:1000])
            predict_time = perf_counter() - start
            train_r2 = float(r2_score(y_train, pipeline.predict(X_train)))
            serialized = pickle.dumps(pipeline, protocol=pickle.HIGHEST_PROTOCOL)
            row = {
                "Model": name, **scores, "Training R²": train_r2, "Fit seconds": fit_time,
                "Optimization seconds": optimization_seconds, "Prediction seconds (1000 rows)": predict_time,
                "Pickle bytes": len(serialized), "CV R² gap": scores["CV fit R²"] - scores["Validation R²"],
                "Parameters": json.dumps(parameters),
            }
            comparison.append(row)
            mlflow.log_params(parameters)
            log_scores(scores)
            mlflow.log_metrics({"train_r2": train_r2, "fit_seconds": fit_time, "predict_seconds": predict_time,
                                "pickle_bytes": len(serialized), "optimization_seconds": optimization_seconds})
            if scores["CV RMSE"] < best_rmse:
                best_rmse = scores["CV RMSE"]
                winner = name
                winner_parameters = parameters
                best_pickle = serialized

    table = pd.DataFrame(comparison).sort_values("CV RMSE", kind="stable")
    table["Overfitting observation"] = np.where(table["CV R² gap"].ge(0.02),
                                               "Larger fit-validation gap", "Small fit-validation gap")
    table.to_csv(work / "cv_model_comparison.csv", index=False)
    pd.DataFrame(trial_rows).to_csv(work / "optuna_trials.csv", index=False)
    lock = {
        "mode": mode, "winner": winner, "best_params": winner_parameters, "cv_rmse": best_rmse,
        "train_rows": len(X_train), "seed": seed, "folds": len(folds), "trials_per_tunable_model": n_trials,
        "selection_basis": "Minimum mean 3-fold CV RMSE on training rows".replace("3-fold", f"{len(folds)}-fold"),
        "sklearn_version": sklearn.__version__,
    }
    write_json(work / "selection_lock.json", lock)
    schema = build_schema(X_train, contract)
    schema["sklearn_version"] = sklearn.__version__
    model_path = model_dir / config["outputs"]["model"]
    temporary = model_path.with_suffix(".tmp")
    temporary.write_bytes(best_pickle)
    temporary.replace(model_path)
    write_json(model_dir / "input_schema.json", schema)
    with mlflow.start_run(experiment_id=experiment, run_name="Selection locked"):
        mlflow.log_params({"winner": winner, "mode": mode})
        mlflow.log_metric("cv_rmse", best_rmse)
        mlflow.log_artifacts(str(work), artifact_path="training")
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(model_dir / "input_schema.json"), artifact_path="model")
    print(table[["Model", "CV RMSE", "Validation MAE", "Validation R²"]].to_string(index=False))
    print(f"{mode} winner: {winner}. CV RMSE: {best_rmse:.8f}. Selection locked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "demo"], default="full")
    run(load_config(), parser.parse_args().mode)
