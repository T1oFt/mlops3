from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


try:
    import yaml
except ImportError as exc:  # pragma: no cover - handled at runtime when dependency missing
    yaml = None  # type: ignore[assignment]
    _yaml_import_error = exc
else:
    _yaml_import_error = None


@dataclass(frozen=True)
class DeploymentConfig:
    model_paths: dict[str, dict[str, Path]]
    bert_output_default: str = "binary"
    source_path: Path | None = None

    @classmethod
    def from_file(cls, path: Path) -> "DeploymentConfig":
        if yaml is None:
            raise RuntimeError("PyYAML is required to load deployment configuration.") from _yaml_import_error

        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        model_paths = payload.get("models", {})
        resolved: dict[str, dict[str, Path]] = {}
        for family, backends in model_paths.items():
            resolved[family.lower()] = {}
            for backend, raw_path in backends.items():
                resolved[family.lower()][backend.lower()] = (path.parent / Path(raw_path)).resolve()

        settings = payload.get("settings", {}) or {}
        bert_output_default = str(settings.get("bert_output_default", "binary")).lower()
        return cls(
            model_paths=resolved,
            bert_output_default=bert_output_default,
            source_path=path.resolve(),
        )

    def enabled_families(self) -> list[str]:
        return sorted(self.model_paths.keys())

    def enabled_backends(self, family: str) -> list[str]:
        return sorted(self.model_paths.get(family.lower(), {}).keys())

    def get_path(self, family: str, backend: str) -> Path:
        family = family.lower()
        backend = backend.lower()
        try:
            return self.model_paths[family][backend]
        except KeyError as exc:
            raise KeyError(f"Model '{family}:{backend}' is not enabled in deployment config.") from exc

    def has_model(self, family: str, backend: str) -> bool:
        return backend.lower() in self.model_paths.get(family.lower(), {})

    def as_dict(self) -> dict[str, Any]:
        return {
            "models": {
                family: {backend: str(path) for backend, path in backends.items()}
                for family, backends in self.model_paths.items()
            },
            "settings": {"bert_output_default": self.bert_output_default},
            "source_path": str(self.source_path) if self.source_path else None,
        }
