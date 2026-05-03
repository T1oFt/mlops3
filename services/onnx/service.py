from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import bentoml
from prometheus_client import Counter, Histogram

from deployment_config import DeploymentConfig
from model_inference import (
    bert_class_labels,
    collapse_multiclass_to_binary,
    load_bert_onnx_model,
    load_lr_onnx_model,
    predict_bert_onnx,
    predict_lr_onnx,
)

INFERENCE_REQUESTS = Counter(
    "mlops3_inference_requests_total",
    "Total number of inference requests processed by the ONNX service.",
    ["service", "model", "status"],
)
PROCESSED_SAMPLES = Counter(
    "mlops3_processed_samples_total",
    "Total number of input samples processed by the ONNX service.",
    ["service", "model", "status"],
)
INFERENCE_DURATION = Histogram(
    "mlops3_inference_duration_seconds",
    "Inference duration in seconds for the ONNX service.",
    ["service", "model", "status"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, float("inf")),
)


def _sample_count(samples: Any) -> int:
    if isinstance(samples, (list, tuple)):
        return len(samples)
    if isinstance(samples, (str, bytes)):
        return 1
    if hasattr(samples, "__len__"):
        return len(samples)
    return 1


def _load_config() -> DeploymentConfig:
    default_path = Path(__file__).with_name("deployment.yaml")
    config_path = Path(os.getenv("MODEL_DEPLOYMENT_CONFIG", str(default_path)))
    if not config_path.exists():
        raise RuntimeError(f"Deployment config not found at {config_path}.")
    return DeploymentConfig.from_file(config_path)


def _payload(result, model: str, mode: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": model,
        "backend": "onnx",
        "predictions": result.labels,
        "probabilities": result.scores,
    }
    if mode:
        data["mode"] = mode
    return data


@bentoml.service(
    resources={"cpu": "2"},
    traffic={"timeout": 120},
    metrics={"enabled": True, "namespace": "mlops3_gateway"},
)
class OnnxGateway:
    def __init__(self) -> None:
        self.deployment_config = _load_config()
        self.registry: dict[tuple[str, str], Any] = {}
        self._load_models()

    def _load_models(self) -> None:
        for family in self.deployment_config.enabled_families():
            for backend in self.deployment_config.enabled_backends(family):
                path = self.deployment_config.get_path(family, backend)
                if family == "lr" and backend == "onnx":
                    self.registry[(family, backend)] = load_lr_onnx_model(path)
                elif family.startswith("bert") and backend == "onnx":
                    self.registry[(family, backend)] = load_bert_onnx_model(path)
                else:
                    raise RuntimeError(f"Unsupported ONNX deployment target: {family}:{backend}")

    @bentoml.api(route="/models")
    def models(self) -> dict[str, Any]:
        return {
            "config": self.deployment_config.as_dict(),
            "loaded_models": [{"family": f, "backend": b} for f, b in sorted(self.registry.keys())],
        }

    @bentoml.api(route="/predict")
    def predict(self, model: str, samples: list[str]) -> dict[str, Any]:
        started_at = time.perf_counter()
        model = str(model).lower()
        sample_count = _sample_count(samples) if samples is not None else 0
        if not model:
            raise ValueError("Request must include 'model'.")
        key = (model, "onnx")
        if key not in self.registry:
            raise ValueError(f"Model '{model}' is not deployed in this service.")

        status = "success"
        try:
            loaded = self.registry[key]
            if model == "lr":
                response = _payload(predict_lr_onnx(loaded, samples), model)
            elif model.startswith("bert"):
                mode = self.deployment_config.bert_output_default
                raw = predict_bert_onnx(loaded, samples)
                if mode == "raw":
                    response = _payload(raw, model, mode=mode)
                elif mode == "binary":
                    labels = bert_class_labels(loaded)
                    if labels is None:
                        raise ValueError("BERT binary postprocessing requires class labels.")
                    response = _payload(collapse_multiclass_to_binary(raw, labels), model, mode=mode)
                else:
                    raise ValueError("BERT output must be 'binary' or 'raw'.")
            else:
                raise ValueError(f"Unsupported model: {model}")
            return response
        except Exception:
            status = "error"
            raise
        finally:
            elapsed = time.perf_counter() - started_at
            INFERENCE_REQUESTS.labels(service="onnx", model=model or "unknown", status=status).inc()
            if status == "success":
                PROCESSED_SAMPLES.labels(service="onnx", model=model or "unknown", status=status).inc(sample_count)
            INFERENCE_DURATION.labels(service="onnx", model=model or "unknown", status=status).observe(elapsed)
