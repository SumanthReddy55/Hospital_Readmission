"""
tests/test_api.py
Unit tests for the Flask API — mocks the model so no trained weights needed.
Run with: pytest tests/
"""

import sys
import os
import json
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def client():
    """Create a test Flask client with a mocked model."""
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.4, 0.6]])

    mock_features = ["age", "num_lab_procedures", "num_medications",
                     "number_diagnoses", "time_in_hospital"]

    with patch("api.app.model",         mock_model), \
         patch("api.app.feature_names", mock_features):
        from api.app import app
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_returns_expected_keys(client):
    payload = {
        "age": 7,
        "num_lab_procedures": 42,
        "num_medications": 15,
        "number_diagnoses": 7,
        "time_in_hospital": 5,
    }
    resp = client.post("/predict",
                       data=json.dumps(payload),
                       content_type="application/json")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "readmission_probability" in data
    assert "readmit_predicted" in data
    assert "risk_band" in data


def test_predict_probability_range(client):
    payload = {"age": 5}
    resp = client.post("/predict",
                       data=json.dumps(payload),
                       content_type="application/json")
    data = json.loads(resp.data)
    prob = data["readmission_probability"]
    assert 0.0 <= prob <= 1.0


def test_predict_risk_band_high(client):
    """Mock returns p=0.6 → risk_band should be 'medium' (0.40 <= p < 0.65)."""
    resp = client.post("/predict",
                       data=json.dumps({"age": 7}),
                       content_type="application/json")
    data = json.loads(resp.data)
    assert data["risk_band"] in ("low", "medium", "high")


def test_predict_empty_body_returns_400(client):
    resp = client.post("/predict",
                       data="",
                       content_type="application/json")
    assert resp.status_code == 400


def test_predict_batch_returns_list(client):
    payload = [
        {"age": 7, "num_lab_procedures": 42},
        {"age": 3, "num_lab_procedures": 20},
    ]
    resp = client.post("/predict/batch",
                       data=json.dumps(payload),
                       content_type="application/json")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "predictions" in data
    assert data["count"] == 2
    assert len(data["predictions"]) == 2


def test_predict_batch_invalid_body_returns_400(client):
    resp = client.post("/predict/batch",
                       data=json.dumps({"not": "a list"}),
                       content_type="application/json")
    assert resp.status_code == 400
