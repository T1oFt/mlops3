from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from kafka import KafkaAdminClient, KafkaProducer
from kafka.admin import NewTopic
from kafka.errors import TopicAlreadyExistsError

from loadtest.scenarios import build_scenarios


def _host_for_target(target: str) -> str:
    target = target.lower()
    if target == "onnx":
        return os.getenv("LOADTEST_HOST_ONNX", "http://localhost:3000")
    if target == "native":
        return os.getenv("LOADTEST_HOST_NATIVE", "http://localhost:3001")
    raise ValueError(f"Unsupported target '{target}'.")


def _wait_for_ready(url: str, timeout_seconds: int = 180) -> None:
    deadline = time.time() + timeout_seconds
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urlopen(url, timeout=5) as response:
                if response.status < 500:
                    return
        except URLError as exc:
            last_error = exc
            time.sleep(2)
    raise RuntimeError(f"Service at {url} did not become ready in time.") from last_error


def _topic_name(service: str, scenario_name: str) -> str:
    return f"mlops3.{service}.{scenario_name}".replace("_", "-")


def _seed_topic(
    *,
    bootstrap_servers: str,
    topic: str,
    models: tuple[str, ...],
    sample_count: int,
    records: int,
    sample_text: str,
) -> None:
    admin = KafkaAdminClient(bootstrap_servers=bootstrap_servers, client_id="mlops3-cluster")
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        acks="all",
    )
    try:
        try:
            admin.create_topics([NewTopic(name=topic, num_partitions=1, replication_factor=1)])
        except TopicAlreadyExistsError:
            pass

        for idx in range(records):
            model = models[idx % len(models)]
            payload = {
                "model": model,
                "samples": [sample_text for _ in range(sample_count)],
            }
            producer.send(topic, payload)
        producer.flush()
    finally:
        producer.close()
        admin.close()


def _run_locust(
    *,
    target: str,
    host: str,
    scenario_name: str,
    kafka_topic: str,
    models: tuple[str, ...],
    sample_count: int,
    bootstrap_servers: str,
    users: int,
    spawn_rate: float,
    run_time: str,
    output_dir: Path,
    metrics_port: int,
) -> None:
    scenario_dir = output_dir / scenario_name
    scenario_dir.mkdir(parents=True, exist_ok=True)
    summary_path = scenario_dir / "summary.json"
    csv_prefix = scenario_dir / "locust"
    html_report = scenario_dir / "report.html"

    env = os.environ.copy()
    env.update(
        {
            "LOADTEST_SERVICE": target,
            "LOADTEST_SCENARIO": scenario_name,
            "LOADTEST_KAFKA_TOPIC": kafka_topic,
            "LOADTEST_KAFKA_BOOTSTRAP_SERVERS": bootstrap_servers,
            "LOADTEST_HTTP_HOST": host,
            "LOADTEST_MODELS": ",".join(models),
            "LOADTEST_SAMPLE_COUNT": str(sample_count),
            "LOADTEST_SUMMARY_PATH": str(summary_path),
            "LOADTEST_METRICS_PORT": str(metrics_port),
        }
    )

    cmd = [
        "locust",
        "-f",
        str(Path(__file__).with_name("locustfile.py")),
        "--headless",
        "--users",
        str(users),
        "--spawn-rate",
        str(spawn_rate),
        "--run-time",
        run_time,
        "--stop-timeout",
        "5",
        "--csv",
        str(csv_prefix),
        "--html",
        str(html_report),
        "--csv-full-history",
        "--only-summary",
    ]
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("onnx", "native", "all"), default="all")
    parser.add_argument("--users", type=int, default=int(os.getenv("LOADTEST_USERS", "5")))
    parser.add_argument("--spawn-rate", type=float, default=float(os.getenv("LOADTEST_SPAWN_RATE", "2")))
    parser.add_argument("--run-time", default=os.getenv("LOADTEST_RUN_TIME", "1m"))
    parser.add_argument("--sample-text", default=os.getenv("LOADTEST_SAMPLE_TEXT", "you are disgusting"))
    parser.add_argument("--messages-per-scenario", type=int, default=int(os.getenv("LOADTEST_KAFKA_MESSAGES", "1000")))
    parser.add_argument("--output-dir", type=Path, default=Path(os.getenv("LOADTEST_OUTPUT_DIR", "loadtest_kafka/results")))
    parser.add_argument("--metrics-port", type=int, default=int(os.getenv("LOADTEST_METRICS_PORT", "9102")))
    parser.add_argument("--bootstrap-servers", default=os.getenv("LOADTEST_KAFKA_BOOTSTRAP_SERVERS", "localhost:9094"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    matrix_dir = args.output_dir / run_stamp
    matrix_dir.mkdir(parents=True, exist_ok=True)

    targets = ("onnx", "native") if args.target == "all" else (args.target,)
    scenario_count = 0

    for target in targets:
        host = _host_for_target(target)
        _wait_for_ready(f"{host.rstrip('/')}/metrics")
        for scenario in build_scenarios(target):
            scenario_count += 1
            topic = _topic_name(target, scenario.name)
            _seed_topic(
                bootstrap_servers=args.bootstrap_servers,
                topic=topic,
                models=scenario.models,
                sample_count=scenario.sample_count,
                records=args.messages_per_scenario,
                sample_text=args.sample_text,
            )
            _run_locust(
                target=target,
                host=host,
                scenario_name=scenario.name,
                kafka_topic=topic,
                models=scenario.models,
                sample_count=scenario.sample_count,
                bootstrap_servers=args.bootstrap_servers,
                users=args.users,
                spawn_rate=args.spawn_rate,
                run_time=args.run_time,
                output_dir=matrix_dir,
                metrics_port=args.metrics_port,
            )

    report_path = matrix_dir / "report.md"
    report_script = Path(__file__).resolve().parents[1] / "loadtest" / "report.py"
    subprocess.run(
        [
            sys.executable,
            str(report_script),
            "--results-dir",
            str(matrix_dir),
            "--output",
            str(report_path),
        ],
        check=True,
    )

    print(f"Completed {scenario_count} Kafka-backed scenarios. Report: {report_path}")


if __name__ == "__main__":
    main()
