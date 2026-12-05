"""FastAPI application exposing passenger demand predictions."""

from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.preprocessing import PROJECT_ROOT, model_features

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
app = FastAPI(title="Public Bus Passenger Demand API", version="1.0.0")


class PredictionRequest(BaseModel):
    model_config = {"extra": "forbid"}

    route: str = Field(min_length=1)
    departure_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    route_distance: float = Field(gt=0)
    historical_demand: float = Field(ge=0)
    is_peak_hour: Literal[0, 1]
    is_festival: Literal[0, 1]
    local_activity: int = Field(ge=1, le=10)


@lru_cache(maxsize=1)
def load_production_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Production model not found at {MODEL_PATH}. Run the training workflow first."
        )
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    try:
        load_production_model()
    except (FileNotFoundError, OSError, ValueError) as error:
        raise HTTPException(status_code=503, detail=f"Production model is unavailable: {error}") from error
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        model = load_production_model()
        raw = pd.DataFrame([request.model_dump()])
        prediction = float(model.predict(model_features(raw))[0])
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "predicted_passengers": prediction,
        "travel_condition": "festival" if request.is_festival else "routine",
    }
