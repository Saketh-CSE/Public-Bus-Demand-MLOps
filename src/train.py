"""Train, compare and register the two bus passenger demand models."""

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from src.preprocessing import (
    DERIVED_FEATURES,
    PROJECT_ROOT,
    TARGET_COLUMN,
    model_features,
    validate_dataset_integrity,
)

MODEL_REGISTRY_NAME = "BusPassengerDemand"
MODEL_SPECS = {
    "V1": {"algorithm": "DecisionTreeRegressor", "dataset_version": "v1", "estimator": DecisionTreeRegressor},
    "V2": {"algorithm": "RandomForestRegressor", "dataset_version": "v2", "estimator": RandomForestRegressor},
}
NUMERIC_COLUMNS = [
    "departure_hour", "day_of_week", "route_distance", "historical_demand",
    "is_peak_hour", "is_festival", "local_activity", *DERIVED_FEATURES,
]
CATEGORICAL_COLUMNS = ["route"]


def make_preprocessor() -> ColumnTransformer:
    """Build imputing, encoding and scaling steps fitted only on training rows."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ])


def make_model(algorithm: str, random_state: int = 42) -> Pipeline:
    """Create a complete model pipeline with consistent inference preprocessing."""
    if algorithm == "DecisionTreeRegressor":
        estimator = DecisionTreeRegressor(random_state=random_state)
    elif algorithm == "RandomForestRegressor":
        estimator = RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return Pipeline([("preprocessor", make_preprocessor()), ("regressor", estimator)])


def validation_mae(records: pd.DataFrame, algorithm: str, random_state: int = 42) -> float:
    """Measure model selection MAE on a split from this version's training set."""
    train_rows, validation_rows = train_test_split(records, test_size=0.2, random_state=random_state)
    model = make_model(algorithm, random_state)
    model.fit(model_features(train_rows), train_rows[TARGET_COLUMN])
    predictions = model.predict(model_features(validation_rows))
    return float(mean_absolute_error(validation_rows[TARGET_COLUMN], predictions))


def fit_final_models(training: dict[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    """Select using per-version validation MAE, then refit each model on all its rows."""
    results: dict[str, dict[str, Any]] = {}
    for name, spec in MODEL_SPECS.items():
        records = training[spec["dataset_version"]]
        score = validation_mae(records, spec["algorithm"])
        model = make_model(spec["algorithm"])
        model.fit(model_features(records), records[TARGET_COLUMN])
        results[name] = {"model": model, "validation_mae": score, **spec}

    selected_name = min(results, key=lambda item: results[item]["validation_mae"])
    results["selected_model"] = selected_name
    return results


def evaluate_models(
    fitted: dict[str, dict[str, Any]], heldout: pd.DataFrame
) -> pd.DataFrame:
    """Evaluate final fitted models once against the shared held-out records."""
    target = heldout[TARGET_COLUMN]
    features = model_features(heldout)
    rows: list[dict[str, Any]] = []
    for name in MODEL_SPECS:
        model = fitted[name]["model"]
        predictions = model.predict(features)
        row: dict[str, Any] = {
            "model": name,
            "algorithm": fitted[name]["algorithm"],
            "dataset_version": fitted[name]["dataset_version"],
            "validation_mae": fitted[name]["validation_mae"],
            "mae": float(mean_absolute_error(target, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(target, predictions))),
            "r2": float(r2_score(target, predictions)),
        }
        for festival_value, label in ((0, "routine"), (1, "festival")):
            mask = heldout["is_festival"].eq(festival_value)
            row[f"{label}_mae"] = (
                float(mean_absolute_error(target[mask], predictions[mask])) if mask.any() else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _log_and_register(fitted: dict[str, dict[str, Any]], comparison: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Log both fitted pipelines and create model versions in the shared registry."""
    client = MlflowClient()
    registrations: dict[str, dict[str, str]] = {}
    for name in MODEL_SPECS:
        item = fitted[name]
        metrics = comparison.loc[comparison["model"] == name].iloc[0]
        with mlflow.start_run(run_name=f"bus-demand-{item['dataset_version']}") as run:
            mlflow.log_param("algorithm", item["algorithm"])
            mlflow.log_param("dataset_version", item["dataset_version"])
            mlflow.log_metrics({
                "validation_mae": float(item["validation_mae"]),
                **{
                    key: float(metrics[key])
                    for key in ("mae", "rmse", "r2", "routine_mae", "festival_mae")
                },
            })
            mlflow.sklearn.log_model(
                item["model"],
                name="model",
                registered_model_name=MODEL_REGISTRY_NAME,
                # These are the standard NumPy scalar dtype and sklearn's
                # tree-node storage used by our locally trained estimators.
                skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
            )
            versions = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}'")
            matching = [version for version in versions if version.run_id == run.info.run_id]
            if not matching:
                raise RuntimeError(f"MLflow did not create a registry version for model {name}")
            registered = max(matching, key=lambda version: int(version.version))
            registrations[name] = {"version": str(registered.version), "run_id": run.info.run_id}
    return registrations


def persist_results(
    fitted: dict[str, dict[str, Any]], comparison: pd.DataFrame,
    registrations: dict[str, dict[str, str]],
) -> dict[str, Path]:
    """Persist comparison, selected inference pipeline, and its registry details."""
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = models_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    selected = fitted["selected_model"]
    model_path = models_dir / "best_model.pkl"
    joblib.dump(fitted[selected]["model"], model_path)
    details_path = models_dir / "production_model.json"
    details_path.write_text(json.dumps({
        "selected_model": selected,
        "algorithm": fitted[selected]["algorithm"],
        "dataset_version": fitted[selected]["dataset_version"],
        "validation_mae": fitted[selected]["validation_mae"],
        "registry_name": MODEL_REGISTRY_NAME,
        "registry_version": registrations[selected]["version"],
        "run_id": registrations[selected]["run_id"],
    }, indent=2), encoding="utf-8")
    registry_path = models_dir / "mlflow_registry_evidence.json"
    registry_path.write_text(json.dumps({
        "registry_name": MODEL_REGISTRY_NAME,
        "registered_models": {
            name: {
                "algorithm": fitted[name]["algorithm"],
                "dataset_version": fitted[name]["dataset_version"],
                "registry_version": registrations[name]["version"],
                "run_id": registrations[name]["run_id"],
            }
            for name in MODEL_SPECS
        },
    }, indent=2), encoding="utf-8")
    return {
        "comparison": comparison_path,
        "model": model_path,
        "details": details_path,
        "registry": registry_path,
    }


def train_evaluate_register(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Run the full train, held-out evaluation, and MLflow registration sequence."""
    validate_dataset_integrity(datasets)
    mlflow.set_experiment("BusPassengerDemand")
    fitted = fit_final_models({"v1": datasets["v1"], "v2": datasets["v2"]})
    comparison = evaluate_models(fitted, datasets["heldout"])
    registrations = _log_and_register(fitted, comparison)
    outputs = persist_results(fitted, comparison, registrations)
    return {"fitted": fitted, "comparison": comparison, "registrations": registrations, "outputs": outputs}
