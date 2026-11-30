"""Streamlit interface for the frozen prevalence pipeline and saved reports."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from src.inference import load_bundle, log_prediction, make_input, monitoring_summary, predict_percent

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
DISCLAIMER = "Educational use only. This model has not been clinically validated."


@st.cache_resource
def cached_model(root, revision):
    model, schema = load_bundle(root)
    model_file = root / "models/best_pipeline.pkl"
    version = hashlib.sha256(model_file.read_bytes()).hexdigest()[:12]
    return model, schema, version


@st.cache_data
def read_report(path, modified):
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return json.loads(path.read_text(encoding="utf-8"))


def report(filename):
    path = REPORTS / filename
    try:
        return read_report(path, path.stat().st_mtime_ns)
    except (OSError, ValueError):
        st.info(f"Saved report unavailable: {filename}. Run the full pipeline to regenerate it.")
        return None


def figure(filename):
    path = REPORTS / "figures" / filename
    if path.is_file():
        st.image(str(path), width="stretch")


def home():
    st.title("Global Health Risk Analysis")
    st.markdown("Explore the global health dataset, review how the regressors performed, and try a prevalence prediction.")
    st.markdown("**Prevalence** is the proportion of a population recorded as having a condition. "
                "This project explores whether recorded demographic and healthcare indicators help estimate that percentage. "
                "Understanding these patterns can inform questions about population health and resource access.")
    summary = report("data_summary.json")
    if summary:
        a, b, c = st.columns(3)
        a.metric("Cleaned records", f"{summary['cleaned_rows']:,}")
        b.metric("Modeling sample", f"{summary['modeling_rows']:,}")
        c.metric("Country labels", summary["country_count"])
        st.caption(f"{summary['disease_count']} disease labels · Recorded years {summary['year_min']}–{summary['year_max']}")
    st.caption(DISCLAIMER)


def prediction_page(log_path):
    st.title("Disease prevalence prediction")
    st.markdown("Enter the raw inputs. Defaults and allowed ranges are based on the training records.")
    try:
        files = [ROOT / "models/best_pipeline.pkl", ROOT / "models/input_schema.json"]
        revision = tuple(path.stat().st_mtime_ns for path in files)
        model, schema, version = cached_model(ROOT, revision)
    except Exception:
        st.error("The saved model could not be loaded. Check model files and the installed scikit-learn version.")
        return

    with st.form("prediction"):
        values = {}
        columns = st.columns(2)
        for index, field in enumerate(schema["fields"]):
            name = field["name"]
            widget = columns[index % 2]
            if field["type"] == "string":
                values[name] = widget.selectbox(name, field["choices"], index=field["choices"].index(field["default"]),
                                               help=field["description"])
            elif name == "Year":
                values[name] = widget.number_input(name, int(field["minimum"]), int(field["maximum"]),
                                                   int(field["default"]), step=1, help=field["description"])
            else:
                values[name] = widget.number_input(name, field["minimum"], field["maximum"],
                                                   field["default"], help=field["description"])
        submitted = st.form_submit_button("Predict prevalence", type="primary")

    if submitted:
        start = perf_counter()
        value = None
        status = "success"
        try:
            frame = make_input(values, schema)
            value = predict_percent(model, frame)
        except ValueError as error:
            status = "invalid"
            st.error(str(error))
        except Exception:
            status = "error"
            st.error("A valid prevalence estimate could not be produced for these inputs.")
        if value is not None:
            st.metric("Estimated prevalence", f"{value:.3f}%")
            metrics = report("metrics.json")
            if metrics and metrics["selected_model"] == "DummyRegressor":
                st.info("The selected model predicts the training average for every valid input.")
        try:
            log_prediction(log_path, version, status, (perf_counter() - start) * 1000, value)
        except OSError:
            st.caption("Prediction logging is unavailable in this session.")
    st.caption(DISCLAIMER)


def performance(log_path):
    st.title("Model performance")
    results = report("metrics.json")
    if results:
        st.subheader(results["selected_model"])
        st.caption(results["evaluation_source"])
        a, b, c = st.columns(3)
        a.metric("MAE (percentage points)", f"{results['metrics']['mae']:.5f}")
        b.metric("RMSE (percentage points)", f"{results['metrics']['rmse']:.5f}")
        c.metric("R²", f"{results['metrics']['r2']:.7f}")
    table = report("model_comparison.csv")
    if table is not None:
        st.dataframe(table[["Model", "CV RMSE", "Validation MAE", "Validation R²", "Training R²"]],
                     hide_index=True, width="stretch")
        figure("comparison.png")
    figure("evaluation.png")
    figure("feature_importance.png")
    st.caption("The approved split contains related country, year, disease, age, and gender groups on both sides. "
               "Results describe held-out records from this source.")
    with st.expander("Local prediction monitoring"):
        try:
            summary = monitoring_summary(log_path)
            if summary:
                st.json(summary)
            else:
                st.write("No prediction logs are available yet.")
        except (OSError, ValueError, KeyError):
            st.info("The prediction log could not be read.")
        st.caption("These logs describe predictions and latency. Accuracy monitoring requires observed outcomes.")


def insights():
    st.title("Data insights")
    summary = report("data_summary.json")
    if not summary:
        return
    st.caption("Descriptive averages from the Sprint 1 training partition. The recorded values are unweighted.")
    left, right = st.columns(2)
    for panel, name, label in [(left, "country", "Mean prevalence by country"), (right, "disease", "Mean prevalence by disease")]:
        panel.subheader(label)
        panel.bar_chart(pd.DataFrame(summary[f"by_{name}"]).set_index("label")["mean"])
    st.subheader("Mean recorded prevalence by year")
    st.line_chart(pd.DataFrame(summary["by_year"]).set_index("label")["mean"])
    healthcare = {key: value for key, value in summary["training_indicator_means"].items()
                  if key in {"Healthcare Access (%)", "Doctors per 1000", "Hospital Beds per 1000"}}
    st.subheader("Healthcare indicators")
    st.dataframe(pd.Series(healthcare, name="Training mean"))
    st.subheader("Correlation with prevalence")
    st.bar_chart(pd.Series(summary["training_target_correlations"], name="Pearson r"))
    st.caption("Disease–category combinations and dates contain inconsistencies. The CSV’s provenance remains unverified.")


def main():
    st.set_page_config(page_title="Global Health Risk Analysis", page_icon="📊", layout="wide")
    log_path = Path(os.environ.get("HEALTH_LOG_PATH", ROOT / "logs/predictions.csv"))
    page = st.sidebar.radio("Navigate", ["Home", "Prediction", "Model performance", "Data insights"])
    if page == "Home":
        home()
    elif page == "Prediction":
        prediction_page(log_path)
    elif page == "Model performance":
        performance(log_path)
    else:
        insights()


if __name__ == "__main__":
    main()
