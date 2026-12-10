import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import main as api_main

VALID_RISK_CLASSES = {"low", "normal", "moderate", "high"}


@pytest.fixture
def client():
    return TestClient(api_main.app)


class TestHealthEndpoint:
    def test_health_returns_healthy_status(self, client):
        response = client.get("/health")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["model_name"].endswith(".pkl")


class TestPredictEndpoint:
    def test_predict_returns_valid_risk_class(self, client):
        payload = {
            "voltage": 220.5,
            "current": 4.2,
            "temperature": 65.3,
            "vibration": 1.8,
        }

        response = client.post("/predict", json=payload)

        assert response.status_code == 200
        body = response.json()
        assert set(body.keys()) == {"risk"}
        assert isinstance(body["risk"], str)
        assert body["risk"] in VALID_RISK_CLASSES

    def test_predict_high_temp_and_vibration_returns_high_risk(self, client):
        payload = {
            "voltage": 440.0,
            "current": 45.0,
            "temperature": 115.0,
            "vibration": 28.0,
        }

        response = client.post("/predict", json=payload)

        assert response.status_code == 200
        assert response.json()["risk"] == "high"

    def test_predict_coerces_numpy_scalar_output_to_str(self, client, monkeypatch):
        class NumpyStubModel:
            def predict(self, df):
                return np.array([np.str_("moderate")])

        monkeypatch.setattr(api_main, "model", NumpyStubModel())

        response = client.post(
            "/predict",
            json={"voltage": 300.0, "current": 10.0, "temperature": 75.0, "vibration": 8.0},
        )

        assert response.status_code == 200
        assert response.json() == {"risk": "moderate"}

    @pytest.mark.parametrize(
        "invalid_payload",
        [
            {"voltage": -10.0, "current": 10.0, "temperature": 60.0, "vibration": 2.0},
            {"voltage": 220.0, "current": -1.0, "temperature": 60.0, "vibration": 2.0},
            {"voltage": 220.0, "current": 10.0, "temperature": 60.0, "vibration": -0.5},
            {"voltage": 220.0, "current": 10.0, "temperature": 500.0, "vibration": 2.0},
            {"voltage": 220.0, "current": 10.0, "temperature": -100.0, "vibration": 2.0},
            {"voltage": 220.0, "current": 10.0},
            {"voltage": "invalid", "current": 10.0, "temperature": 60.0, "vibration": 2.0},
        ],
    )
    def test_predict_rejects_invalid_sensor_inputs(self, client, invalid_payload):
        response = client.post("/predict", json=invalid_payload)

        assert response.status_code == 422


class TestObservability:
    def test_metrics_endpoint_exposes_prometheus_ml_metrics(self, client):
        client.post(
            "/predict",
            json={"voltage": 230.0, "current": 8.0, "temperature": 55.0, "vibration": 2.0},
        )

        response = client.get("/metrics")

        assert response.status_code == 200
        text = response.text
        assert "motor_predictions_total" in text
        assert "motor_prediction_inference_seconds" in text
        assert "motor_sensor_temperature_celsius" in text
        assert "motor_sensor_vibration_mms" in text

    def test_prediction_increments_prometheus_counter(self, client, monkeypatch):
        class FixedModel:
            def predict(self, df):
                return np.array(["low"])

        monkeypatch.setattr(api_main, "model", FixedModel())
        before = api_main.PREDICTIONS_TOTAL.labels(risk="low")._value.get()

        response = client.post(
            "/predict",
            json={"voltage": 220.0, "current": 5.0, "temperature": 40.0, "vibration": 1.0},
        )

        assert response.status_code == 200
        after = api_main.PREDICTIONS_TOTAL.labels(risk="low")._value.get()
        assert after == before + 1

    def test_json_log_formatter_emits_valid_structured_json(self):
        formatter = api_main.JsonLogFormatter()
        record = logging.LogRecord(
            name="motor_risk_api",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="prediction_served",
            args=(),
            exc_info=None,
        )
        record.event = "prediction_served"
        record.risk = "normal"
        record.latency_ms = 1.25

        parsed = json.loads(formatter.format(record))

        assert parsed["level"] == "INFO"
        assert parsed["message"] == "prediction_served"
        assert parsed["event"] == "prediction_served"
        assert parsed["risk"] == "normal"
        assert parsed["latency_ms"] == 1.25
        assert "timestamp" in parsed
