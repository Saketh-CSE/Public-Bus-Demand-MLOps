"""API contract tests; CI runs these after training a production model."""

import pytest
from fastapi.testclient import TestClient

from api.app import app


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        yield test_client


def sample_input(is_festival: int = 0) -> dict:
    return {
        "route": "Vijayawada-Mangalagiri",
        "departure_hour": 17,
        "day_of_week": 5,
        "route_distance": 15,
        "historical_demand": 101,
        "is_peak_hour": 1,
        "is_festival": is_festival,
        "local_activity": 8,
    }


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_routine_passenger_prediction(client):
    response = client.post("/predict", json=sample_input(0))
    assert response.status_code == 200
    result = response.json()
    assert isinstance(result["predicted_passengers"], float)
    assert result["travel_condition"] == "routine"


def test_festival_passenger_prediction(client):
    response = client.post("/predict", json=sample_input(1))
    assert response.status_code == 200
    result = response.json()
    assert isinstance(result["predicted_passengers"], float)
    assert result["travel_condition"] == "festival"


def test_negative_historical_demand_is_rejected(client):
    payload = sample_input()
    payload["historical_demand"] = -1
    assert client.post("/predict", json=payload).status_code == 422


def test_invalid_departure_hour_is_rejected(client):
    payload = sample_input()
    payload["departure_hour"] = 24
    assert client.post("/predict", json=payload).status_code == 422


def test_nonpositive_route_distance_is_rejected(client):
    payload = sample_input()
    payload["route_distance"] = 0
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_required_input_is_rejected(client):
    payload = sample_input()
    del payload["route"]
    assert client.post("/predict", json=payload).status_code == 422


def test_invalid_travel_flags_and_local_activity_are_rejected(client):
    invalid_flag = sample_input()
    invalid_flag["is_festival"] = 2
    invalid_activity = sample_input()
    invalid_activity["local_activity"] = 11
    assert client.post("/predict", json=invalid_flag).status_code == 422
    assert client.post("/predict", json=invalid_activity).status_code == 422
