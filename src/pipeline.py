"""Prefect orchestration for preprocessing, training, evaluation and registration."""

import os
from pathlib import Path

from src.preprocessing import PROJECT_ROOT

# Keep orchestration state separate from the existing .prefect database and
# suppress the analytics sender implicated in the prior SQLite lock report.
os.environ.setdefault("PREFECT_HOME", str(PROJECT_ROOT / ".runtime" / "prefect"))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")
Path(os.environ["PREFECT_HOME"]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault(
    "PREFECT_SERVER_MEMO_STORE_PATH",
    str(Path(os.environ["PREFECT_HOME"]) / "memo_store.toml"),
)

from prefect import flow, task
import mlflow

from src.preprocessing import load_datasets, save_engineered_features, validate_dataset_integrity
from src.train import evaluate_models, fit_final_models, _log_and_register, persist_results


@task(name="load-and-preprocess-existing-csvs")
def preprocessing_task():
    datasets = load_datasets()
    validate_dataset_integrity(datasets)
    return datasets


@task(name="generate-and-store-features")
def feature_generation_task(datasets):
    paths = save_engineered_features(datasets)
    # Training and evaluation consume the persisted feature CSVs so the
    # stored training representation is the one actually fitted and scored.
    import pandas as pd

    return {key: pd.read_csv(path) for key, path in paths.items()}


@task(name="train-and-select-models")
def model_training_task(datasets):
    return fit_final_models({"v1": datasets["v1"], "v2": datasets["v2"]})


@task(name="evaluate-models-on-common-heldout")
def model_evaluation_task(fitted, datasets):
    return evaluate_models(fitted, datasets["heldout"])


@task(name="register-models-with-mlflow")
def mlflow_registration_task(fitted, comparison):
    registrations = _log_and_register(fitted, comparison)
    outputs = persist_results(fitted, comparison, registrations)
    return {"registrations": registrations, "outputs": {key: str(value) for key, value in outputs.items()}}


@flow(name="public-bus-demand-mlops")
def bus_demand_flow():
    mlflow.set_experiment("BusPassengerDemand")
    datasets = preprocessing_task()
    featured = feature_generation_task(datasets)
    fitted = model_training_task(featured)
    comparison = model_evaluation_task(fitted, featured)
    return mlflow_registration_task(fitted, comparison)


if __name__ == "__main__":
    bus_demand_flow()
