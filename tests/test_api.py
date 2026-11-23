"""Integration tests: real FastAPI app + real MLflow registry (throw-away copy)."""
import pytest
from fastapi.testclient import TestClient

VALID = {"zone": 132, "hour": "2019-12-02T08:00:00",
         "lag_1": 80, "lag_2": 70, "lag_3": 60, "lag_24": 85, "lag_168": 82}


@pytest.fixture(scope="module")
def client(trained_model):
    """Start the real API once for these tests, with the trained model loaded."""
    from api.main import app
    with TestClient(app) as c:  # "with" runs the startup event -> loads the champion
        yield c


def test_health_reports_loaded_model(client, trained_model):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": trained_model["version"]}


def test_predict_returns_positive_number(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_pickups"] >= 0
    assert body["target_hour"].startswith("2019-12-02T09:00")


def test_predict_rejects_bad_input(client):
    assert client.post("/predict", json={**VALID, "lag_1": -5}).status_code == 422
    assert client.post("/predict", json={**VALID, "zone": 999}).status_code == 422
    assert client.post("/predict", json={"zone": 132}).status_code == 422


def test_model_info_has_lineage(client):
    r = client.get("/model")
    assert r.status_code == 200
    assert r.json()["run_id"]


def test_reload_follows_rollback(client, trained_model):
    """Train v2, promote it, reload -> API serves v2. Roll back, reload -> API serves v1 again."""
    from src.config import PARAMS
    from src.registry import rollback
    from src.train import train

    r = PARAMS["reference"]
    v2 = train(r["train_start"], r["train_end"], r["valid_start"], r["valid_end"], promote=True)
    assert client.post("/reload").json()["current_version"] == v2["version"]
    assert client.post("/predict", json=VALID).json()["model_version"] == v2["version"]

    rolled_to = rollback()
    assert rolled_to == trained_model["version"]
    assert client.post("/reload").json()["current_version"] == trained_model["version"]
