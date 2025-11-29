from fastapi.testclient import TestClient
from app import app
import os
import pytest

client = TestClient(app)

def test_read_main():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]

def test_predict_positive():
    response = client.post("/predict", json={"text": "I loved this product!"})
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "positive"
    assert "confidence" in data
    assert data["confidence"] > 0.5

def test_predict_negative():
    response = client.post("/predict", json={"text": "I did not like this at all."})
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "negative"
    assert "confidence" in data
    assert data["confidence"] > 0.5

def test_predict_empty_text():
    # Predict.py returns {"error": ...} if text is empty after preprocessing.
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 200
    data = response.json()
    assert "error" in data


def test_static_files():
    response = client.get("/static/style.css")
    assert response.status_code == 200
    assert "text/css" in response.headers["content-type"]

    response = client.get("/static/script.js")
    assert response.status_code == 200
    assert "application/javascript" in response.headers["content-type"] or "text/javascript" in response.headers["content-type"]
