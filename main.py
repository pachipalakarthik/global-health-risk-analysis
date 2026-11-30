"""Run the complete workflow, a training-only demo, or local prediction."""
import argparse
import os
import subprocess
import sys

from src.config import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["full", "demo", "prediction"])
    options = parser.parse_args()
    os.chdir(ROOT)
    if options.mode == "prediction":
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"])
    config = load_config()
    mode = options.mode or config["training"]["mode"]
    if mode not in {"full", "demo"}:
        parser.error("training.mode must be full or demo")
    from src import data_ingestion, data_preprocessing, feature_engineering, model_building, model_evaluation

    if mode == "full":
        data_ingestion.run(config)
        data_preprocessing.run(config)
        feature_engineering.run(config)
    model_building.run(config, mode)
    model_evaluation.run(config, mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
