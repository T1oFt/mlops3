from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_summaries(results_dir: Path) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("**/*.json")):
        if path.name == "report.json":
            continue
        summaries.append(json.loads(path.read_text(encoding="utf-8")))
    return summaries


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# Load Test Report",
        "",
        "| Scenario | Service | Models | Samples/Request | Requests | Failures | Fail Ratio | Processed Samples | Avg Latency, ms | p95, ms | Max, ms |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    totals = {
        "requests": 0,
        "failures": 0,
        "processed_samples": 0,
    }

    for item in summaries:
        requests = int(item.get("num_requests", 0))
        failures = int(item.get("num_failures", 0))
        processed_samples = int(item.get("processed_samples_total", 0))
        totals["requests"] += requests
        totals["failures"] += failures
        totals["processed_samples"] += processed_samples
        lines.append(
            "| {scenario} | {service} | {models} | {sample_count} | {requests} | {failures} | {fail_ratio} | {processed_samples} | {avg} | {p95} | {max_} |".format(
                scenario=item.get("scenario", "-"),
                service=item.get("service", "-"),
                models=", ".join(item.get("models", [])),
                sample_count=_format_number(item.get("sample_count", "-")),
                requests=requests,
                failures=failures,
                fail_ratio=_format_number(item.get("fail_ratio", 0.0), 4),
                processed_samples=processed_samples,
                avg=_format_number(item.get("avg_response_time", 0.0), 2),
                p95=_format_number(item.get("p95_response_time", 0.0), 2),
                max_=_format_number(item.get("max_response_time", 0.0), 2),
            )
        )

    lines.extend(
        [
            "",
            "## Totals",
            "",
            f"- Requests: {totals['requests']}",
            f"- Failures: {totals['failures']}",
            f"- Processed samples: {totals['processed_samples']}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    summaries = _load_summaries(args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_markdown(summaries), encoding="utf-8")
    report_json = args.output.with_suffix(".json")
    report_json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
