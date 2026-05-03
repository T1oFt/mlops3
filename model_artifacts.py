from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArtifactManifest:
    name: str
    kind: str
    source_path: str
    output_path: str
    input_kind: str
    tokenizer_path: str | None = None
    model_class: str | None = None
    classes: list[Any] | None = None
    n_features_in: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "source_path": self.source_path,
            "output_path": self.output_path,
            "input_kind": self.input_kind,
            "tokenizer_path": self.tokenizer_path,
            "model_class": self.model_class,
            "classes": self.classes,
            "n_features_in": self.n_features_in,
        }


@dataclass(frozen=True)
class PickleArtifact:
    model: Any
    vectorizer: Any | None = None


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def unwrap_pickle_artifact(raw: Any) -> PickleArtifact:
    if isinstance(raw, dict):
        return PickleArtifact(
            model=raw.get("model", raw),
            vectorizer=raw.get("vectorizer"),
        )
    return PickleArtifact(model=raw)


def infer_input_kind(model: Any, vectorizer: Any | None = None) -> str:
    if vectorizer is not None:
        return "text"
    if model.__class__.__module__.startswith("transformers"):
        return "text"
    return "numeric"


def model_class_name(model: Any) -> str:
    return f"{model.__class__.__module__}.{model.__class__.__name__}"
