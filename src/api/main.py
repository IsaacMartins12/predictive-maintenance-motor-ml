import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "random_forest.pkl")))


class JsonLogFormatter(logging.Formatter):
    """Formats log records as structured JSON for log aggregation systems."""

    _RESERVED = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "asctime",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging() -> logging.Logger:
    log = logging.getLogger("motor_risk_api")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        log.addHandler(handler)
    log.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    log.propagate = False
    return log


logger = configure_logging()

# Prometheus domain metrics for ML observability
PREDICTIONS_TOTAL = Counter(
    "motor_predictions_total",
    "Total number of motor risk predictions grouped by predicted risk level",
    ["risk"],
)
INFERENCE_LATENCY = Histogram(
    "motor_prediction_inference_seconds",
    "Model inference execution time in seconds",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
INPUT_TEMPERATURE = Histogram(
    "motor_sensor_temperature_celsius",
    "Distribution of motor temperature inputs (°C)",
    buckets=(30, 50, 70, 90, 110, 130, 150),
)
INPUT_VIBRATION = Histogram(
    "motor_sensor_vibration_mms",
    "Distribution of motor vibration inputs (mm/s)",
    buckets=(1, 3, 5, 10, 15, 20, 30, 50),
)

model = joblib.load(MODEL_PATH)
logger.info("model_loaded", extra={"event": "model_loaded", "model_path": str(MODEL_PATH)})

app = FastAPI(
    title="Industrial Motor Risk Predictor",
    version="1.1.0",
)

Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


class MotorData(BaseModel):
    voltage: float = Field(..., ge=0.0, le=1000.0, description="Voltage in Volts (V)")
    current: float = Field(..., ge=0.0, le=500.0, description="Current in Amperes (A)")
    temperature: float = Field(..., ge=-50.0, le=300.0, description="Temperature in °C")
    vibration: float = Field(..., ge=0.0, le=200.0, description="Vibration in mm/s")


class PredictionResult(BaseModel):
    risk: str


class HealthResult(BaseModel):
    status: str
    model_loaded: bool
    model_name: str


@app.get("/health", response_model=HealthResult)
def health():
    return HealthResult(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        model_name=MODEL_PATH.name,
    )


@app.post("/predict", response_model=PredictionResult)
def predict(data: MotorData):
    sample = pd.DataFrame([{
        "Voltage (V)": data.voltage,
        "Current (A)": data.current,
        "Temperature (°C)": data.temperature,
        "Vibration (mm/s)": data.vibration,
    }])

    start = time.perf_counter()
    prediction = model.predict(sample)
    elapsed = time.perf_counter() - start

    risk_value = str(prediction[0])

    PREDICTIONS_TOTAL.labels(risk=risk_value).inc()
    INFERENCE_LATENCY.observe(elapsed)
    INPUT_TEMPERATURE.observe(data.temperature)
    INPUT_VIBRATION.observe(data.vibration)

    logger.info(
        "prediction_served",
        extra={
            "event": "prediction_served",
            "risk": risk_value,
            "latency_ms": round(elapsed * 1000, 3),
            "voltage": data.voltage,
            "current": data.current,
            "temperature": data.temperature,
            "vibration": data.vibration,
        },
    )

    return PredictionResult(risk=risk_value)
