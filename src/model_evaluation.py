"""Score the frozen winner and generate the actual evaluation reports."""
import argparse
import hashlib
import pickle

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import ROOT, load_config, output_paths, read_json, write_json
from src.model_building import load_training, tracking_experiment


def regression_metrics(actual, prediction):
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "r2": float(r2_score(actual, prediction)),
    }


def save_figures(reports, table, actual, predicted, importance, seed):
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    bars = ax.barh(table["Model"], table["CV RMSE"], color="#157b79")
    ax.bar_label(bars, fmt="%.7f", padding=3, fontsize=8)
    ax.set_xlim(0, table["CV RMSE"].max() * 1.23)
    ax.invert_yaxis()
    ax.set(title="Model comparison", xlabel="Training cross-validation RMSE (percentage points)")
    fig.savefig(figures / "comparison.png", dpi=125)
    plt.close(fig)

    view = pd.DataFrame({"actual": np.asarray(actual), "predicted": predicted})
    view["residual"] = view["actual"] - view["predicted"]
    sample = view.sample(n=min(len(view), 2000), random_state=seed)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    axes[0].scatter(sample["actual"], sample["predicted"], s=9, alpha=0.3)
    limits = [float(view[["actual", "predicted"]].min().min()), float(view[["actual", "predicted"]].max().max())]
    axes[0].plot(limits, limits, "--", color="#61727d")
    axes[0].set(title="Actual vs predicted", xlabel="Actual prevalence (%)", ylabel="Predicted prevalence (%)")
    axes[1].hist(view["residual"], bins=24, color="#157b79")
    axes[1].set(title="Residual distribution", xlabel="Residual (percentage points)", ylabel="Rows")
    axes[2].scatter(sample["predicted"], sample["residual"], s=9, alpha=0.3)
    axes[2].axhline(0, color="#61727d", linestyle="--")
    axes[2].set(title="Residuals vs predicted", xlabel="Predicted prevalence (%)", ylabel="Residual (percentage points)")
    fig.savefig(figures / "evaluation.png", dpi=125)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.barh(importance["Feature"], importance["Mean RMSE increase"], color="#157b79")
    ax.axvline(0, color="#61727d")
    ax.invert_yaxis()
    if importance["Mean RMSE increase"].eq(0).all():
        ax.text(0.5, 0.5, "All input shuffles changed RMSE by 0", transform=ax.transAxes,
                ha="center", color="#375963", bbox={"facecolor": "white", "edgecolor": "none", "pad": 5})
    ax.set(title="Permutation importance after model selection", xlabel="RMSE increase (percentage points)")
    fig.savefig(figures / "feature_importance.png", dpi=125)
    plt.close(fig)


def run(config, mode):
    models, reports = output_paths(config, mode)
    lock = read_json(reports / "training/selection_lock.json")
    if lock["mode"] != mode:
        raise ValueError("The evaluation mode does not match the frozen model.")
    data = config["data"]
    if mode == "full":
        location = ROOT / data["processed"]
        X_eval = pd.read_csv(location / "X_test.csv")
        y_eval = pd.read_csv(location / "y_test.csv")[data["target"]]
        if len(X_eval) != len(y_eval) or len(X_eval) != 40_000:
            raise ValueError("Expected the approved 40,000-row holdout.")
        eval_source = "Approved 40,000-row holdout previously scored in Sprint 3"
    else:
        _, X_eval, _, y_eval = load_training(config, "demo")
        eval_source = "Demo evaluation subset drawn only from the original training partition"
    model_file = models / config["outputs"]["model"]
    with model_file.open("rb") as file:
        pipeline = pickle.load(file)
    prediction = pipeline.predict(X_eval)
    if not np.isfinite(prediction).all():
        raise ValueError("Model returned non-finite predictions.")
    metrics = regression_metrics(y_eval, prediction)
    data_out = {
        "mode": mode, "selected_model": lock["winner"], "model_version": hashlib.sha256(model_file.read_bytes()).hexdigest()[:12],
        "evaluation_source": eval_source, "evaluation_rows": len(y_eval), "training_rows": lock["train_rows"],
        "cv_rmse": lock["cv_rmse"], "metrics": metrics,
    }
    if mode == "full":
        prior = joblib.load(ROOT / "prior_sprints/final_health_prevalence_model.joblib")
        data_out["sprint_3_same_holdout"] = regression_metrics(y_eval, prior.predict(X_eval))

    view = X_eval.sample(n=min(2000, len(X_eval)), random_state=data["seed"])
    labels = y_eval.loc[view.index]
    shuffled = permutation_importance(pipeline, view, labels, n_repeats=3,
                                      random_state=data["seed"], scoring="neg_root_mean_squared_error")
    importance = pd.DataFrame({
        "Feature": X_eval.columns, "Mean RMSE increase": shuffled.importances_mean,
        "Repeat std": shuffled.importances_std,
    }).sort_values("Mean RMSE increase", ascending=False, kind="stable")
    table = pd.read_csv(reports / "training/cv_model_comparison.csv")
    table.to_csv(reports / "model_comparison.csv", index=False)
    importance.to_csv(reports / "feature_importance.csv", index=False)
    write_json(reports / "metrics.json", data_out)
    write_json(reports / "best_params.json", lock)
    save_figures(reports, table, y_eval, prediction, importance, data["seed"])
    experiment = tracking_experiment(config, mode)
    with mlflow.start_run(experiment_id=experiment, run_name=f"{mode} evaluation"):
        mlflow.log_params({"model": lock["winner"], "mode": mode, "evaluation_rows": len(y_eval)})
        mlflow.log_metrics(metrics)
        for name in ["metrics.json", "best_params.json", "model_comparison.csv", "feature_importance.csv"]:
            mlflow.log_artifact(str(reports / name))
        mlflow.log_artifacts(str(reports / "figures"), artifact_path="figures")
    print(f"{eval_source}. {lock['winner']}: {metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "demo"], default="full")
    run(load_config(), parser.parse_args().mode)
