from __future__ import annotations

import importlib
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_artifacts import (
    ArtifactManifest,
    infer_input_kind,
    load_pickle,
    model_class_name,
    read_json,
    unwrap_pickle_artifact,
    write_json,
)


@dataclass(frozen=True)
class ConversionResult:
    name: str
    source_path: Path
    output_path: Path
    manifest_path: Path


@dataclass(frozen=True)
class ConversionPlan:
    lr_pickle_path: Path = Path("LRModel")
    lr_onnx_path: Path = Path("onnx_models") / "LRModel.onnx"
    bert_model_dir: Path = Path("bert")
    bert_onnx_dir: Path = Path("onnx_models") / "bert"
    bert_o2_onnx_dir: Path = Path("onnx_models") / "bert_o2"
    bert_int8_onnx_dir: Path = Path("onnx_models") / "bert_int8"


def _require(module_name: str, purpose: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"{purpose} requires the optional dependency '{module_name}'. "
            f"Install it and try again."
        ) from exc


def _sklearn_pipeline(raw: Any):
    pipeline = _require("sklearn.pipeline", "Building sklearn pipelines").Pipeline
    artifact = unwrap_pickle_artifact(raw)
    if artifact.vectorizer is not None:
        return pipeline(
            steps=[
                ("vectorizer", artifact.vectorizer),
                ("model", artifact.model),
            ]
        )
    return artifact.model


def export_lr_to_onnx(pickle_path: Path, onnx_path: Path) -> ConversionResult:
    artifact = unwrap_pickle_artifact(load_pickle(pickle_path))
    skl2onnx = _require("skl2onnx", "Exporting sklearn models")
    data_types = _require("skl2onnx.common.data_types", "Exporting sklearn models")
    artifact_kind = infer_input_kind(artifact.model, artifact.vectorizer)

    estimator = _sklearn_pipeline({"model": artifact.model, "vectorizer": artifact.vectorizer})
    if artifact.vectorizer is not None:
        initial_types = [("input", data_types.StringTensorType([None, 1]))]
    else:
        n_features = getattr(artifact.model, "n_features_in_", None)
        if n_features is None:
            raise RuntimeError("Could not infer numeric feature width for LRModel.")
        initial_types = [("input", data_types.FloatTensorType([None, int(n_features)]))]

    final_step = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    options = {final_step: {"zipmap": False}} if hasattr(final_step, "predict_proba") else None
    kwargs = {"initial_types": initial_types}
    if options is not None:
        kwargs["options"] = options

    onnx_model = skl2onnx.convert_sklearn(estimator, **kwargs)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())

    manifest = ArtifactManifest(
        name="LRModel",
        kind="sklearn_text_pipeline" if artifact.vectorizer is not None else "sklearn_numeric_classifier",
        source_path=str(pickle_path),
        output_path=str(onnx_path),
        input_kind=artifact_kind,
        model_class=model_class_name(artifact.model),
        classes=getattr(artifact.model, "classes_", None).tolist()
        if hasattr(getattr(artifact.model, "classes_", None), "tolist")
        else None,
        n_features_in=int(getattr(artifact.model, "n_features_in_", 0))
        if getattr(artifact.model, "n_features_in_", None) is not None
        else None,
    )
    manifest_path = onnx_path.with_suffix(".json")
    write_json(manifest_path, manifest.to_dict())
    return ConversionResult("LRModel", pickle_path, onnx_path, manifest_path)


def export_bert_to_onnx(model_dir: Path, onnx_dir: Path) -> ConversionResult:
    transformers = _require("transformers", "Exporting transformers models")
    try:
        _require("optimum.exporters.onnx", "Exporting transformers models")
    except RuntimeError as exc:
        raise RuntimeError(
            "BERT ONNX export requires a transformers/optimum version pair that is compatible. "
            "This project is known to work with transformers<5 and optimum 2.x."
        ) from exc
    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)

    optimum_onnx = _require("optimum.exporters.onnx", "Exporting transformers models")
    main_export = optimum_onnx.main_export
    if onnx_dir.exists():
        shutil.rmtree(onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    main_export(
        model_name_or_path=str(model_dir),
        output=str(onnx_dir),
        task="text-classification",
        framework="pt",
        local_files_only=True,
        monolith=True,
        do_validation=False,
    )
    tokenizer.save_pretrained(onnx_dir)
    source_config = model_dir / "config.json"
    if source_config.exists():
        shutil.copy2(source_config, onnx_dir / "config.json")

    manifest = ArtifactManifest(
        name="BERT",
        kind="transformers_text_classifier",
        source_path=str(model_dir),
        output_path=str(onnx_dir / "model.onnx"),
        input_kind="text",
        tokenizer_path=str(onnx_dir),
        model_class="transformers.AutoModelForSequenceClassification",
        classes=[config.id2label[key] for key in sorted(config.id2label)] if getattr(config, "id2label", None) else None,
    )
    manifest_dict = manifest.to_dict()
    if getattr(config, "id2label", None):
        manifest_dict["id2label"] = config.id2label
    if getattr(config, "label2id", None):
        manifest_dict["label2id"] = config.label2id
    manifest_path = onnx_dir / "manifest.json"
    write_json(manifest_path, manifest_dict)
    return ConversionResult("BERT", model_dir, onnx_dir / "model.onnx", manifest_path)


def export_bert_optimized_to_onnx(model_dir: Path, onnx_dir: Path) -> ConversionResult:
    transformers = _require("transformers", "Exporting transformers models")
    try:
        _require("optimum.exporters.onnx", "Exporting transformers models")
    except RuntimeError as exc:
        raise RuntimeError(
            "Optimized BERT ONNX export requires a transformers/optimum version pair that is compatible. "
            "This project is known to work with transformers<5 and optimum 2.x."
        ) from exc
    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)

    optimum_onnx = _require("optimum.exporters.onnx", "Exporting transformers models")
    main_export = optimum_onnx.main_export
    if onnx_dir.exists():
        shutil.rmtree(onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    main_export(
        model_name_or_path=str(model_dir),
        output=str(onnx_dir),
        task="text-classification",
        framework="pt",
        local_files_only=True,
        monolith=True,
        do_validation=False,
        optimize="O2",
    )
    tokenizer.save_pretrained(onnx_dir)
    source_config = model_dir / "config.json"
    if source_config.exists():
        shutil.copy2(source_config, onnx_dir / "config.json")

    manifest = ArtifactManifest(
        name="BERT_O2",
        kind="transformers_text_classifier_optimized",
        source_path=str(model_dir),
        output_path=str(onnx_dir / "model.onnx"),
        input_kind="text",
        tokenizer_path=str(onnx_dir),
        model_class="transformers.AutoModelForSequenceClassification",
        classes=[config.id2label[key] for key in sorted(config.id2label)] if getattr(config, "id2label", None) else None,
    )
    manifest_dict = manifest.to_dict()
    if getattr(config, "id2label", None):
        manifest_dict["id2label"] = config.id2label
    if getattr(config, "label2id", None):
        manifest_dict["label2id"] = config.label2id
    manifest_dict["optimization"] = "O2"
    manifest_path = onnx_dir / "manifest.json"
    write_json(manifest_path, manifest_dict)
    return ConversionResult("BERT_O2", model_dir, onnx_dir / "model.onnx", manifest_path)


def export_bert_quantized_to_onnx(model_dir: Path, onnx_dir: Path) -> ConversionResult:
    transformers = _require("transformers", "Exporting transformers models")
    try:
        _require("optimum.exporters.onnx", "Exporting transformers models")
        optimum_ort = _require("optimum.onnxruntime", "Quantizing transformers models")
        quantization = _require("optimum.onnxruntime.configuration", "Quantizing transformers models")
    except RuntimeError as exc:
        raise RuntimeError(
            "Quantized BERT ONNX export requires a compatible transformers/optimum/onnxruntime stack. "
            "This project is known to work with transformers<5 and optimum 2.x."
        ) from exc

    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    AutoQuantizationConfig = quantization.AutoQuantizationConfig
    ORTQuantizer = optimum_ort.ORTQuantizer

    with tempfile.TemporaryDirectory() as tmpdir:
        base_onnx_dir = Path(tmpdir) / "bert_base_onnx"
        main_export = _require("optimum.exporters.onnx", "Exporting transformers models").main_export
        main_export(
            model_name_or_path=str(model_dir),
            output=str(base_onnx_dir),
            task="text-classification",
            framework="pt",
            local_files_only=True,
            monolith=True,
            do_validation=False,
        )

        quantizer = ORTQuantizer.from_pretrained(str(base_onnx_dir))
        dqconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        if onnx_dir.exists():
            shutil.rmtree(onnx_dir)
        quantizer.quantize(save_dir=str(onnx_dir), quantization_config=dqconfig)

    quantized_path = onnx_dir / "model_quantized.onnx"
    default_path = onnx_dir / "model.onnx"
    if quantized_path.exists() and not default_path.exists():
        quantized_path.rename(default_path)
    elif not default_path.exists():
        onnx_files = sorted(onnx_dir.glob("*.onnx"))
        if len(onnx_files) == 1:
            onnx_files[0].rename(default_path)

    tokenizer.save_pretrained(onnx_dir)
    source_config = model_dir / "config.json"
    if source_config.exists():
        shutil.copy2(source_config, onnx_dir / "config.json")

    manifest = ArtifactManifest(
        name="BERT_INT8",
        kind="transformers_text_classifier_quantized",
        source_path=str(model_dir),
        output_path=str(onnx_dir / "model.onnx"),
        input_kind="text",
        tokenizer_path=str(onnx_dir),
        model_class="transformers.AutoModelForSequenceClassification",
        classes=[config.id2label[key] for key in sorted(config.id2label)] if getattr(config, "id2label", None) else None,
    )
    manifest_dict = manifest.to_dict()
    if getattr(config, "id2label", None):
        manifest_dict["id2label"] = config.id2label
    if getattr(config, "label2id", None):
        manifest_dict["label2id"] = config.label2id
    manifest_dict["quantization"] = "int8_dynamic"
    manifest_path = onnx_dir / "manifest.json"
    write_json(manifest_path, manifest_dict)
    return ConversionResult("BERT_INT8", model_dir, onnx_dir / "model.onnx", manifest_path)


def convert_all(plan: ConversionPlan | None = None) -> list[ConversionResult]:
    plan = plan or ConversionPlan()
    return [
        export_lr_to_onnx(plan.lr_pickle_path, plan.lr_onnx_path),
        export_bert_to_onnx(plan.bert_model_dir, plan.bert_onnx_dir),
        export_bert_optimized_to_onnx(plan.bert_model_dir, plan.bert_o2_onnx_dir),
        export_bert_quantized_to_onnx(plan.bert_model_dir, plan.bert_int8_onnx_dir),
    ]


def read_bert_manifest(onnx_dir: Path) -> dict[str, Any]:
    manifest_path = onnx_dir / "manifest.json"
    if manifest_path.exists():
        return read_json(manifest_path)
    return {}
