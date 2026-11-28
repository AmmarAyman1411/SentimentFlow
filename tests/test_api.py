import pytest  # noqa: F401
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "version": "1.0.0"}


@patch("src.api.main.predictor")
def test_predict_endpoint_valid_input(mock_predictor):
    mock_predictor.predict.return_value = {"sentiment": "POSITIVE", "confidence": 0.95}

    test_text = "I absolutely love this movie!"
    response = client.post("/api/v1/predict", json={"text": test_text})

    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "POSITIVE"
    assert data["confidence"] == 0.95
    mock_predictor.predict.assert_called_once_with(test_text)


def test_predict_endpoint_invalid_input():
    response = client.post("/api/v1/predict", json={"text": ""})
    assert response.status_code == 422
