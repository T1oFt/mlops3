from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Scenario:
    service: str
    models: tuple[str, ...]
    sample_count: int

    @property
    def name(self) -> str:
        model_part = "_".join(self.models)
        return f"{self.service}_{model_part}_{self.sample_count}samples"


def service_models(service: str) -> tuple[str, ...]:
    service = service.lower()
    if service == "onnx":
        return ("lr", "bert")
    if service == "native":
        return ("lr", "bert")
    raise ValueError(f"Unsupported service '{service}'. Expected 'onnx' or 'native'.")


def build_scenarios(service: str) -> list[Scenario]:
    models = service_models(service)
    scenarios: list[Scenario] = []

    for model in models:
        scenarios.append(Scenario(service=service, models=(model,), sample_count=1))
        scenarios.append(Scenario(service=service, models=(model,), sample_count=100))

    if service.lower() == "onnx":
        for model in ("bert_o2", "bert_int8"):
            scenarios.append(Scenario(service=service, models=(model,), sample_count=1))
            scenarios.append(Scenario(service=service, models=(model,), sample_count=100))

    return scenarios
