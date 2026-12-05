"""Regression tests for source-data isolation and feature consistency."""

import pandas as pd
import pytest

from src.preprocessing import (
    DERIVED_FEATURES,
    engineer_features,
    load_datasets,
    model_features,
    validate_dataset_integrity,
)


def test_supplied_splits_have_expected_sizes_and_no_heldout_overlap():
    datasets = load_datasets()
    validate_dataset_integrity(datasets)
    assert len(datasets["v1"]) >= 250
    assert int(datasets["v2"]["is_festival"].eq(1).sum()) >= 100
    assert set(datasets["heldout"]["record_id"]).isdisjoint(datasets["v1"]["record_id"])
    assert set(datasets["heldout"]["record_id"]).isdisjoint(datasets["v2"]["record_id"])


def test_feature_generation_is_reusable_for_training_and_inference():
    raw = load_datasets()["v2"].head(5).drop(columns="passengers")
    engineered = engineer_features(raw)
    assert set(DERIVED_FEATURES).issubset(engineered.columns)
    pd.testing.assert_frame_equal(model_features(raw), model_features(engineered))
    assert "passengers" not in model_features(engineered).columns
    assert "record_id" not in model_features(engineered).columns


def test_dataset_validation_rejects_heldout_id_leakage():
    datasets = {name: frame.copy() for name, frame in load_datasets().items()}
    datasets["heldout"].loc[datasets["heldout"].index[0], "record_id"] = datasets["v1"].iloc[0]["record_id"]
    with pytest.raises(ValueError, match="overlap"):
        validate_dataset_integrity(datasets)
