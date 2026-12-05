"""Tests that the fitted preprocessing pipeline handles real missing values."""

import numpy as np

from src.preprocessing import load_datasets, model_features
from src.train import make_model


def test_model_pipeline_imputes_missing_numeric_and_categorical_values():
    records = load_datasets()["v2"].head(40).copy()
    records.loc[records.index[0], "historical_demand"] = np.nan
    records.loc[records.index[1], "local_activity"] = np.nan
    records.loc[records.index[2], "route"] = np.nan
    predictors = model_features(records)
    model = make_model("DecisionTreeRegressor")
    model.fit(predictors, records["passengers"])
    predictions = model.predict(predictors.iloc[:3])
    assert len(predictions) == 3
    assert np.isfinite(predictions).all()
