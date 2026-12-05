"""Loading and feature engineering for the existing bus demand datasets."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_DATA = PROJECT_ROOT.parent / "data"
DATA_FILENAMES = {
    "v1": "v1_training_records.csv",
    "v2": "v2_training_records.csv",
    "heldout": "heldout_evaluation.csv",
}
DERIVED_FEATURES = ["route_demand_index", "peak_activity_score", "is_weekend"]
TARGET_COLUMN = "passengers"
ID_COLUMN = "record_id"


def data_directory() -> Path:
    """Use project-local data when supplied, otherwise the workspace datasets."""
    local_data = PROJECT_ROOT / "data"
    if all((local_data / name).is_file() for name in DATA_FILENAMES.values()):
        return local_data
    if all((WORKSPACE_DATA / name).is_file() for name in DATA_FILENAMES.values()):
        return WORKSPACE_DATA
    raise FileNotFoundError(
        "Expected existing training and held-out CSV files in project/data or ../data."
    )


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load the two training sets and common held-out set without changing them."""
    root = data_directory()
    return {key: pd.read_csv(root / filename) for key, filename in DATA_FILENAMES.items()}


def validate_dataset_integrity(datasets: dict[str, pd.DataFrame]) -> None:
    """Fail early if the supplied split sizes or held-out isolation are wrong."""
    v1 = datasets["v1"]
    v2 = datasets["v2"]
    heldout = datasets["heldout"]
    for label, frame in (("v1", v1), ("v2", v2), ("heldout", heldout)):
        required = {ID_COLUMN, TARGET_COLUMN, "is_festival"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} dataset is missing columns: {', '.join(sorted(missing))}")
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{label} dataset contains duplicate record IDs")
    if len(v1) < 250 or not v1["is_festival"].eq(0).all():
        raise ValueError("V1 must contain at least 250 routine training records")
    if not v2["is_festival"].eq(0).any() or int(v2["is_festival"].eq(1).sum()) < 100:
        raise ValueError("V2 must contain routine records and at least 100 festival records")
    heldout_ids = set(heldout[ID_COLUMN])
    if heldout_ids.intersection(v1[ID_COLUMN]) or heldout_ids.intersection(v2[ID_COLUMN]):
        raise ValueError("Held-out record IDs overlap a training dataset")


def engineer_features(records: pd.DataFrame) -> pd.DataFrame:
    """Add input-only features; the passenger target is never used as an input."""
    required = {
        "route", "departure_hour", "day_of_week", "route_distance",
        "historical_demand", "is_peak_hour", "is_festival", "local_activity",
    }
    missing = sorted(required.difference(records.columns))
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing)}")

    features = records.copy()
    safe_distance = features["route_distance"].where(features["route_distance"] != 0)
    features["route_demand_index"] = features["historical_demand"] / safe_distance
    features["peak_activity_score"] = features["is_peak_hour"] * features["local_activity"]
    features["is_weekend"] = features["day_of_week"].isin([5, 6]).astype("int64")
    return features


def model_features(records: pd.DataFrame) -> pd.DataFrame:
    """Return engineered predictors, excluding identifiers and passenger labels."""
    if set(DERIVED_FEATURES).issubset(records.columns):
        engineered = records.copy()
    else:
        engineered = engineer_features(records)
    return engineered.drop(columns=[ID_COLUMN, TARGET_COLUMN], errors="ignore")


def save_engineered_features(datasets: dict[str, pd.DataFrame]) -> dict[str, Path]:
    """Write the requested engineered CSVs under features/; source CSVs stay intact."""
    output_dir = PROJECT_ROOT / "features"
    output_dir.mkdir(parents=True, exist_ok=True)
    names = {"v1": "train_features_v1.csv", "v2": "train_features_v2.csv", "heldout": "test_features.csv"}
    paths: dict[str, Path] = {}
    for key, filename in names.items():
        if key not in datasets:
            raise KeyError(f"Dataset '{key}' was not loaded")
        output_path = output_dir / filename
        engineer_features(datasets[key]).to_csv(output_path, index=False)
        paths[key] = output_path
    return paths


def preprocess_existing_data() -> dict[str, pd.DataFrame]:
    """Load available CSVs, engineer features and persist derived feature files."""
    datasets = load_datasets()
    validate_dataset_integrity(datasets)
    save_engineered_features(datasets)
    return {key: engineer_features(frame) for key, frame in datasets.items()}

if __name__ == "__main__":
    processed = preprocess_existing_data()

    print("Preprocessing completed successfully!")

    for name, frame in processed.items():
        print(f"{name}: {len(frame)} records processed")

    print("Feature files saved in:", PROJECT_ROOT / "features")

