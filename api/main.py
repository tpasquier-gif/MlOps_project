"""FastAPI prediction service. Serves the production model (Registry alias "champion").

Run:
    uvicorn api.main:app --reload
Docs (try requests in the browser):
    http://localhost:8000/docs
"""
from datetime import datetime

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from src.config import CHAMPION, FEATURES, MODEL_NAME, setup_mlflow

app = FastAPI(title="NYC Taxi Demand Forecast", version="1.0")
state = {"model": None, "version": None}


class PredictRequest(BaseModel):
    zone: int = Field(..., ge=1, le=265, description="NYC TLC pickup zone id (PULocationID)")
    hour: datetime = Field(..., description="current hour, e.g. 2019-12-02T08:00:00")
    lag_1: float = Field(..., ge=0, description="pickups in this hour")
    lag_2: float = Field(..., ge=0, description="pickups in the previous hour")
    lag_3: float = Field(..., ge=0, description="pickups 2 hours ago")
    lag_24: float = Field(..., ge=0, description="pickups 23 hours ago (= target hour, yesterday)")
    lag_168: float = Field(..., ge=0, description="pickups 167 hours ago (= target hour, last week)")

    model_config = {"json_schema_extra": {"example": {
        "zone": 161, "hour": "2019-12-02T08:00:00",
        "lag_1": 180, "lag_2": 150, "lag_3": 90, "lag_24": 175, "lag_168": 170}}}


class PredictResponse(BaseModel):
    zone: int
    target_hour: datetime
    predicted_pickups: float
    model_version: str


def load_model() -> None:
    """Load the model behind the 'champion' alias and remember its version."""
    setup_mlflow("serving")
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    state["version"] = str(MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version)


@app.on_event("startup")
def startup() -> None:
    """Load the production model when the API starts; start anyway if there is none."""
    try:
        load_model()
    except Exception as e:  # API starts anyway; /health reports the problem
        print(f"WARNING: no production model loaded: {e}")


@app.get("/health")
def health():
    """Say whether a model is loaded, and which version."""
    return {"status": "ok" if state["model"] is not None else "no_model", "model_version": state["version"]}


@app.get("/model")
def model_info():
    """Return the served model's version, MLflow run id and tags (its lineage)."""
    if state["model"] is None:
        raise HTTPException(503, "no production model loaded")
    mv = MlflowClient().get_model_version(MODEL_NAME, state["version"])
    return {"name": MODEL_NAME, "version": mv.version, "run_id": mv.run_id, "tags": mv.tags}


@app.post("/reload")
def reload_model():
    """Reload the model behind the 'champion' alias (after a retrain or a rollback)."""
    old = state["version"]
    try:
        load_model()
    except Exception as e:
        raise HTTPException(503, f"could not load model: {e}")
    return {"previous_version": old, "current_version": state["version"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict the pickups in the next hour for one zone, from its recent hours."""
    if state["model"] is None:
        raise HTTPException(503, "no production model loaded")
    h = pd.Timestamp(req.hour).floor("h")
    row = pd.DataFrame([{
        "PULocationID": req.zone, "lag_1": req.lag_1, "lag_2": req.lag_2, "lag_3": req.lag_3,
        "lag_24": req.lag_24, "lag_168": req.lag_168,
        "hour_of_day": h.hour, "day_of_week": h.dayofweek, "is_weekend": int(h.dayofweek >= 5),
    }])[FEATURES]
    pred = float(np.clip(state["model"].predict(row)[0], 0, None))
    return PredictResponse(zone=req.zone, target_hour=h + pd.Timedelta(hours=1),
                           predicted_pickups=round(pred, 2), model_version=str(state["version"]))
