import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "version": "1.0.0"}

def test_predict_endpoint_valid_input():
    # We'll use a mock if we wanted to avoid loading the model, 
    # but for a small integration test, we can use the default.
    test_text = "I absolutely love this movie!"
    response = client.post(
        "/api/v1/predict",
        json={"text": test_text}
    )
    assert response.status_code == 200
    data = response.json()
    assert "sentiment" in data
    assert "confidence" in data
    assert data["sentiment"] in ["POSITIVE", "NEGATIVE"]
    assert 0 <= data["confidence"] <= 1

def test_predict_endpoint_invalid_input():
    # Test with empty string
    response = client.post(
        "/api/v1/predict",
        json={"text": ""}
    )
    assert response.status_code == 422  # Pydantic validation error
