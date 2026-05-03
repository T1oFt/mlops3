from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kafka import KafkaConsumer
from locust import HttpUser, between, events, task
from prometheus_client import Counter, Histogram, start_http_server


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw is None else int(raw)


SERVICE = _env("LOADTEST_SERVICE", "unknown")
SCENARIO = _env("LOADTEST_SCENARIO", "unknown")
TOPIC = _env("LOADTEST_KAFKA_TOPIC", "unknown")
BOOTSTRAP_SERVERS = _env("LOADTEST_KAFKA_BOOTSTRAP_SERVERS", "localhost:9094")
GROUP_PREFIX = _env("LOADTEST_KAFKA_GROUP_PREFIX", "mlops3-loadtest")
HTTP_HOST = _env("LOADTEST_HTTP_HOST", "http://localhost:3000")
MODELS = tuple(model.strip() for model in _env("LOADTEST_MODELS", "lr").split(",") if model.strip())
SAMPLE_COUNT = _int_env("LOADTEST_SAMPLE_COUNT", 1)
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


@dataclass(frozen=True)
class KafkaRequest:
    model: str
    samples: list[str]


def _sample_count(samples: Any) -> int:
    if isinstance(samples, (list, tuple)):
        return len(samples)
    if isinstance(samples, (str, bytes)):
        return 1
    if hasattr(samples, "__len__"):
        return len(samples)
    return 1


def _load_request(record_value: bytes) -> KafkaRequest:
    raw = json.loads(record_value.decode("utf-8"))
    return KafkaRequest(model=str(raw["model"]), samples=list(raw["samples"]))


def _stats_summary(environment) -> dict[str, Any]:
    stats = environment.stats.total
    return {
        "service": SERVICE,
        "scenario": SCENARIO,
        "topic": TOPIC,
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


class KafkaLoadUser(HttpUser):
    wait_time = between(0.05, 0.2)
    host = HTTP_HOST

    def on_start(self) -> None:
        group_id = f"{GROUP_PREFIX}-{os.getpid()}-{id(self)}"
        self.consumer = KafkaConsumer(
            TOPIC,
            bootstrap_servers=BOOTSTRAP_SERVERS,
            group_id=group_id,
            enable_auto_commit=True,
            auto_offset_reset="earliest",
            value_deserializer=lambda value: value,
            consumer_timeout_ms=1000,
        )

    def on_stop(self) -> None:
        self.consumer.close()

    @task
    def predict(self) -> None:
        started_at = time.perf_counter()
        outcome = "success"

        try:
            record = next(self.consumer)
        except StopIteration:
            time.sleep(0.2)
            return

        request = _load_request(record.value)
        payload = {"model": request.model, "samples": request.samples}
        sample_count = _sample_count(request.samples)

        try:
            with self.client.post("/predict", json=payload, name=f"{request.model}:{sample_count}", catch_response=True) as response:
                if response.status_code >= 400:
                    outcome = "error"
                    response.failure(f"HTTP {response.status_code}")
                else:
                    response.success()
        except Exception:
            outcome = "error"
            elapsed = time.perf_counter() - started_at
            LOADTEST_REQUESTS.labels(service=SERVICE, scenario=SCENARIO, model=request.model, status=outcome).inc()
            LOADTEST_SAMPLES.labels(service=SERVICE, scenario=SCENARIO, model=request.model, status=outcome).inc(sample_count)
            LOADTEST_DURATION.labels(service=SERVICE, scenario=SCENARIO, model=request.model, status=outcome).observe(elapsed)
            raise
        else:
            elapsed = time.perf_counter() - started_at
            LOADTEST_REQUESTS.labels(service=SERVICE, scenario=SCENARIO, model=request.model, status=outcome).inc()
            LOADTEST_SAMPLES.labels(service=SERVICE, scenario=SCENARIO, model=request.model, status=outcome).inc(sample_count)
            LOADTEST_DURATION.labels(service=SERVICE, scenario=SCENARIO, model=request.model, status=outcome).observe(elapsed)
