from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from model_artifacts import infer_input_kind, load_pickle, read_json, unwrap_pickle_artifact


def _require(module_name: str, purpose: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"{purpose} requires the optional dependency '{module_name}'. "
            f"Install it and try again."
        ) from exc


@dataclass(frozen=True)
class PredictionResult:
    labels: list[Any]
    scores: list[Any] | None = None


@dataclass(frozen=True)
class LoadedLRModel:
    backend: str
    model: Any
    vectorizer: Any | None = None
    session: Any | None = None
    onnx_path: Path | None = None
    input_kind: str = "numeric"


@dataclass(frozen=True)
class LoadedBertModel:
    backend: str
    model: Any | None = None
    tokenizer: Any | None = None
    session: Any | None = None
    onnx_dir: Path | None = None
    model_dir: Path | None = None
    id2label: dict[int, str] | None = None


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _softmax(logits):
    np = _require("numpy", "Running inference")
    logits = np.asarray(logits)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _predict_with_logits(logits, id2label: dict[int, str] | None = None) -> PredictionResult:
    probs = _softmax(logits)
    labels_idx = probs.argmax(axis=-1)
    labels = labels_idx.tolist() if hasattr(labels_idx, "tolist") else list(labels_idx)
    if id2label:
        labels = [id2label[int(idx)] for idx in labels]
    return PredictionResult(labels=labels, scores=probs.tolist())


def _normalize_label_name(value: Any) -> str:
    return str(value).strip().lower()


def collapse_multiclass_to_binary(
    result: PredictionResult,
    class_labels: Sequence[Any],
    negative_label: str = "not_cyberbullying",
) -> PredictionResult:
    np = _require("numpy", "Running binary postprocessing")
    if result.scores is None:
        raise ValueError("Binary postprocessing requires class probabilities.")

    probs = np.asarray(result.scores, dtype=np.float32)
    if probs.ndim != 2:
        raise ValueError("Expected a 2D probability matrix for multiclass postprocessing.")

    labels = [_normalize_label_name(label) for label in class_labels]
    negative_index = next((idx for idx, label in enumerate(labels) if label == negative_label), None)
    if negative_index is None:
        raise ValueError(f"Could not find the negative label '{negative_label}' in class_labels.")

    positive_indices = [idx for idx in range(len(labels)) if idx != negative_index]
    positive_probs = probs[:, positive_indices].sum(axis=1)
    negative_probs = probs[:, negative_index]
    binary_labels = (positive_probs >= negative_probs).astype(int)
    binary_probs = np.stack([negative_probs, positive_probs], axis=1)
    return PredictionResult(labels=_to_list(binary_labels), scores=_to_list(binary_probs))


def load_lr_pickle_model(path: Path) -> LoadedLRModel:
    artifact = unwrap_pickle_artifact(load_pickle(path))
    return LoadedLRModel(
        backend="pickle",
        model=artifact.model,
        vectorizer=artifact.vectorizer,
        input_kind=infer_input_kind(artifact.model, artifact.vectorizer),
    )


def load_lr_onnx_model(path: Path) -> LoadedLRModel:
    ort = _require("onnxruntime", "Running ONNX inference")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    manifest_path = path.with_suffix(".json")
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    input_kind = str(manifest.get("input_kind", "numeric"))
    return LoadedLRModel(backend="onnx", model=None, session=session, onnx_path=path, input_kind=input_kind)


def prepare_lr_input(
    samples: Sequence[Any],
    model: Any | None = None,
    vectorizer: Any | None = None,
    input_kind: str | None = None,
):
    np = _require("numpy", "Preparing inference inputs")
    effective_kind = input_kind or infer_input_kind(model, vectorizer)
    if vectorizer is not None or effective_kind == "text":
        arr = np.asarray(samples, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def predict_lr_pickle(loaded: LoadedLRModel, samples: Sequence[Any]) -> PredictionResult:
    X = prepare_lr_input(samples, loaded.model, loaded.vectorizer)
    if loaded.vectorizer is not None:
        X = loaded.vectorizer.transform([row[0] for row in X])
    labels = loaded.model.predict(X)
    scores = loaded.model.predict_proba(X) if hasattr(loaded.model, "predict_proba") else None
    return PredictionResult(labels=_to_list(labels), scores=_to_list(scores) if scores is not None else None)


def predict_lr_onnx(loaded: LoadedLRModel, samples: Sequence[Any]) -> PredictionResult:
    np = _require("numpy", "Running ONNX inference")
    X = prepare_lr_input(samples, input_kind=loaded.input_kind)
    input_name = loaded.session.get_inputs()[0].name
    outputs = loaded.session.run(None, {input_name: X})
    if len(outputs) == 1:
        return PredictionResult(labels=_to_list(outputs[0]), scores=None)

    labels = outputs[0]
    scores = outputs[1]
    if isinstance(scores, list):
        scores = np.asarray(scores)
    return PredictionResult(labels=_to_list(labels), scores=_to_list(scores))


def load_bert_transformers_model(model_dir: Path) -> LoadedBertModel:
    transformers = _require("transformers", "Running transformer inference")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    id2label = {int(k): v for k, v in model.config.id2label.items()} if getattr(model.config, "id2label", None) else None
    return LoadedBertModel(
        backend="transformers",
        model=model,
        tokenizer=tokenizer,
        model_dir=model_dir,
        id2label=id2label,
    )


def load_bert_onnx_model(onnx_dir: Path) -> LoadedBertModel:
    tokenizers = _require("tokenizers", "Running ONNX inference")
    ort = _require("onnxruntime", "Running ONNX inference")
    tokenizer_path = onnx_dir / "tokenizer.json"
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    model_path = onnx_dir / "model.onnx"
    if not model_path.exists():
        candidates = sorted(onnx_dir.glob("*.onnx"))
        if len(candidates) == 1:
            model_path = candidates[0]
        else:
            quantized = onnx_dir / "model_quantized.onnx"
            if quantized.exists():
                model_path = quantized
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    manifest = read_json(onnx_dir / "manifest.json") if (onnx_dir / "manifest.json").exists() else {}
    id2label = None
    if manifest.get("id2label"):
        id2label = {int(k): v for k, v in manifest["id2label"].items()}
    return LoadedBertModel(
        backend="onnx",
        tokenizer=tokenizer,
        session=session,
        onnx_dir=onnx_dir,
        id2label=id2label,
    )


def prepare_bert_inputs(samples: Sequence[str], tokenizer: Any):
    np = _require("numpy", "Running ONNX inference")
    encodings = tokenizer.encode_batch([str(sample) for sample in samples])
    if not encodings:
        raise ValueError("BERT inference requires at least one sample.")

    input_ids = [encoding.ids for encoding in encodings]
    attention_mask = [encoding.attention_mask for encoding in encodings]
    token_type_ids = [encoding.type_ids for encoding in encodings]

    max_length = max(len(ids) for ids in input_ids)
    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = 0

    def _pad(rows: list[list[int]], fill_value: int) -> Any:
        return np.asarray(
            [row + [fill_value] * (max_length - len(row)) for row in rows],
            dtype=np.int64,
        )

    return {
        "input_ids": _pad(input_ids, pad_id),
        "attention_mask": _pad(attention_mask, 0),
        "token_type_ids": _pad(token_type_ids, 0),
    }


def predict_bert_transformers(loaded: LoadedBertModel, samples: Sequence[str]) -> PredictionResult:
    torch = _require("torch", "Running transformer inference")
    inputs = loaded.tokenizer(list(samples), padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = loaded.model(**inputs)
    return _predict_with_logits(outputs.logits.detach().cpu().numpy(), loaded.id2label)


def predict_bert_onnx(loaded: LoadedBertModel, samples: Sequence[str]) -> PredictionResult:
    inputs = prepare_bert_inputs(samples, loaded.tokenizer)
    # Use the actual input names from the ONNX graph to avoid relying on ordering.
    onnx_inputs = {}
    for meta in loaded.session.get_inputs():
        if meta.name in inputs:
            onnx_inputs[meta.name] = inputs[meta.name]
    outputs = loaded.session.run(None, onnx_inputs)
    logits = outputs[0]
    return _predict_with_logits(logits, loaded.id2label)


def bert_class_labels(loaded: LoadedBertModel) -> list[str] | None:
    if loaded.id2label is None:
        return None
    return [loaded.id2label[idx] for idx in sorted(loaded.id2label)]
