from __future__ import annotations

import json
import os
import time
from itertools import cycle
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task
from prometheus_client import Counter, Histogram, start_http_server


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw)


SERVICE = _env("LOADTEST_SERVICE", "unknown")
SCENARIO = _env("LOADTEST_SCENARIO", "unknown")
MODELS = tuple(model.strip() for model in _env("LOADTEST_MODELS", "lr").split(",") if model.strip())
SAMPLE_COUNT = _int_env("LOADTEST_SAMPLE_COUNT", 1)
SAMPLE_TEXT = _env("LOADTEST_SAMPLE_TEXT", "you are disgusting")
SUMMARY_PATH_RAW = os.getenv("LOADTEST_SUMMARY_PATH")
METRICS_PORT = os.getenv("LOADTEST_METRICS_PORT")

if METRICS_PORT:
    start_http_server(int(METRICS_PORT))

LOADTEST_REQUESTS = Counter(
    "mlops3_loadtest_requests_total",
    "Total number of load-test requests executed by Locust.",
    ["service", "scenario", "model", "status"],
)
LOADTEST_SAMPLES = Counter(
    "mlops3_loadtest_samples_total",
    "Total number of samples sent during load testing.",
    ["service", "scenario", "model", "status"],
)
LOADTEST_DURATION = Histogram(
    "mlops3_loadtest_request_duration_seconds",
    "Client-side request duration observed by Locust.",
    ["service", "scenario", "model", "status"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, float("inf")),
)


def _build_samples() -> list[str]:
    return [SAMPLE_TEXT for _ in range(SAMPLE_COUNT)]


def _stats_summary(environment) -> dict[str, Any]:
    stats = environment.stats.total
    return {
        "service": SERVICE,
        "scenario": SCENARIO,
        "models": list(MODELS),
        "sample_count": SAMPLE_COUNT,
        "num_requests": stats.num_requests,
        "num_failures": stats.num_failures,
        "fail_ratio": stats.fail_ratio,
        "avg_response_time": stats.avg_response_time,
        "median_response_time": stats.median_response_time,
        "min_response_time": stats.min_response_time,
        "max_response_time": stats.max_response_time,
        "p95_response_time": stats.get_response_time_percentile(0.95),
        "p99_response_time": stats.get_response_time_percentile(0.99),
        "current_rps": stats.current_rps,
        "current_fail_per_sec": stats.current_fail_per_sec,
        "processed_samples_total": max(stats.num_requests - stats.num_failures, 0) * SAMPLE_COUNT,
    }


@events.test_stop.add_listener
def write_summary(environment, **kwargs):
    if not SUMMARY_PATH_RAW:
        return
    summary_path = Path(SUMMARY_PATH_RAW)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(_stats_summary(environment), ensure_ascii=False, indent=2), encoding="utf-8")


class MLOps3User(HttpUser):
    wait_time = between(0.05, 0.2)

    def on_start(self) -> None:
        self._models = cycle(MODELS or ("lr",))

    @task
    def predict(self) -> None:
        model = next(self._models)
        payload = {"model": model, "samples": _build_samples()}
        started_at = time.perf_counter()
        outcome = "success"

        try:
            with self.client.post("/predict", json=payload, name=f"{model}:{SAMPLE_COUNT}", catch_response=True) as response:
                if response.status_code >= 400:
                    outcome = "error"
                    response.failure(f"HTTP {response.status_code}")
                else:
                    response.success()
        except Exception as exc:
            outcome = "error"
            elapsed = time.perf_counter() - started_at
            LOADTEST_REQUESTS.labels(service=SERVICE, scenario=SCENARIO, model=model, status=outcome).inc()
            LOADTEST_SAMPLES.labels(service=SERVICE, scenario=SCENARIO, model=model, status=outcome).inc(SAMPLE_COUNT)
            LOADTEST_DURATION.labels(service=SERVICE, scenario=SCENARIO, model=model, status=outcome).observe(elapsed)
            raise
        else:
            elapsed = time.perf_counter() - started_at
            LOADTEST_REQUESTS.labels(service=SERVICE, scenario=SCENARIO, model=model, status=outcome).inc()
            LOADTEST_SAMPLES.labels(service=SERVICE, scenario=SCENARIO, model=model, status=outcome).inc(SAMPLE_COUNT)
            LOADTEST_DURATION.labels(service=SERVICE, scenario=SCENARIO, model=model, status=outcome).observe(elapsed)
