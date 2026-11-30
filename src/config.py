"""Project paths and configuration shared by the pipeline stages."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_config():
    import yaml

    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    data = config["data"]
    training = config["training"]
    contract = read_json(ROOT / data["contract"])
    approved = (contract["target"], contract["sample_size"], contract["test_size"], contract["random_state"])
    configured = (data["target"], data["sample_size"], data["test_size"], data["seed"])
    if configured != approved:
        raise ValueError("Target, sample size, split ratio and seed must match the approved Sprint 1 contract.")
    if min(training["trials"], training["demo_trials"], training["jobs"]) < 1 or training["folds"] < 2:
        raise ValueError("Use positive trial and worker counts, with at least two validation folds.")
    if not 0 < training["demo_validation_size"] < 1 or not 100 <= training["demo_rows"] <= contract["train_rows"]:
        raise ValueError("Demo sample size and evaluation fraction are outside supported bounds.")
    return config


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def output_paths(config, mode):
    paths = config["outputs"]
    if mode == "demo":
        root = ROOT / paths["demo"]
        return root / "models", root / "reports"
    return ROOT / paths["models"], ROOT / paths["reports"]
