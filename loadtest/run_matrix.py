from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from datetime import datetime, timezone
from pathlib import Path

from loadtest.scenarios import build_scenarios


def _host_for_target(target: str) -> str:
    target = target.lower()
    if target == "onnx":
        return os.getenv("LOADTEST_HOST_ONNX", "http://localhost:3000")
    if target == "native":
        return os.getenv("LOADTEST_HOST_NATIVE", "http://localhost:3001")
    raise ValueError(f"Unsupported target '{target}'.")


def _wait_for_ready(host: str, timeout_seconds: int = 120) -> None:
    deadline = time.time() + timeout_seconds
    url = f"{host.rstrip('/')}/metrics"
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urlopen(url, timeout=5) as response:
                if response.status < 500:
                    return
        except URLError as exc:
            last_error = exc
            time.sleep(2)
    raise RuntimeError(f"Service at {host} did not become ready in time.") from last_error


def _run_locust(
    *,
    target: str,
    host: str,
    scenario_name: str,
    models: tuple[str, ...],
    sample_count: int,
    users: int,
    spawn_rate: float,
    run_time: str,
    output_dir: Path,
    sample_text: str,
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
            "LOADTEST_MODELS": ",".join(models),
            "LOADTEST_SAMPLE_COUNT": str(sample_count),
            "LOADTEST_SAMPLE_TEXT": sample_text,
            "LOADTEST_SUMMARY_PATH": str(summary_path),
            "LOADTEST_METRICS_PORT": str(metrics_port),
        }
    )

    cmd = [
        "locust",
        "-f",
        str(Path(__file__).with_name("locustfile.py")),
        "--headless",
        "--host",
        host,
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
    parser.add_argument("--output-dir", type=Path, default=Path(os.getenv("LOADTEST_OUTPUT_DIR", "loadtest/results")))
    parser.add_argument("--metrics-port", type=int, default=int(os.getenv("LOADTEST_METRICS_PORT", "9101")))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    matrix_dir = args.output_dir / run_stamp
    matrix_dir.mkdir(parents=True, exist_ok=True)

    targets = ("onnx", "native") if args.target == "all" else (args.target,)
    scenario_count = 0
    for target in targets:
        host = _host_for_target(target)
        _wait_for_ready(host)
        for scenario in build_scenarios(target):
            scenario_count += 1
            _run_locust(
                target=target,
                host=host,
                scenario_name=scenario.name,
                models=scenario.models,
                sample_count=scenario.sample_count,
                users=args.users,
                spawn_rate=args.spawn_rate,
                run_time=args.run_time,
                output_dir=matrix_dir,
                sample_text=args.sample_text,
                metrics_port=args.metrics_port,
            )

    report_path = matrix_dir / "report.md"
    report_script = Path(__file__).with_name("report.py")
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

    print(f"Completed {scenario_count} scenarios. Report: {report_path}")


if __name__ == "__main__":
    main()
