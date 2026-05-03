from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from model_inference import (
    PredictionResult,
    bert_class_labels,
    collapse_multiclass_to_binary,
    load_bert_onnx_model,
    load_bert_transformers_model,
    load_lr_onnx_model,
    load_lr_pickle_model,
    predict_bert_onnx,
    predict_bert_transformers,
    predict_lr_onnx,
    predict_lr_pickle,
)


ModelFamily = str
Backend = str

SUPPORTED_FAMILIES = ("lr", "bert")
SUPPORTED_BACKENDS = {
    "lr": ("pickle", "onnx"),
    "bert": ("transformers", "onnx"),
}
SUPPORTED_BERT_OUTPUTS = ("binary", "raw")


def _load_samples(raw: str) -> list[Any]:
    samples = json.loads(raw)
    if not isinstance(samples, list):
        raise ValueError("input-json must contain a JSON array.")
    return samples


def _prediction_to_dict(result: PredictionResult) -> dict[str, Any]:
    return {
        "predictions": result.labels,
        "probabilities": result.scores,
    }


def run_model(
    family: ModelFamily,
    backend: Backend,
    model_path: Path,
    samples: Sequence[Any],
    bert_output: str = "binary",
) -> PredictionResult:
    family = family.lower()
    backend = backend.lower()
    bert_output = bert_output.lower()

    if family == "lr":
        if backend == "pickle":
            loaded = load_lr_pickle_model(model_path)
            return predict_lr_pickle(loaded, samples)
        if backend == "onnx":
            loaded = load_lr_onnx_model(model_path)
            return predict_lr_onnx(loaded, samples)
        raise ValueError(f"Unsupported backend for lr: {backend}")

    if family == "bert":
        if backend == "transformers":
            loaded = load_bert_transformers_model(model_path)
            result = predict_bert_transformers(loaded, samples)
            if bert_output == "binary":
                labels = bert_class_labels(loaded)
                if labels is None:
                    raise ValueError("BERT binary postprocessing requires class labels.")
                return collapse_multiclass_to_binary(result, labels)
            if bert_output == "raw":
                return result
            raise ValueError(f"Unsupported BERT output mode: {bert_output}")
        if backend == "onnx":
            loaded = load_bert_onnx_model(model_path)
            result = predict_bert_onnx(loaded, samples)
            if bert_output == "binary":
                labels = bert_class_labels(loaded)
                if labels is None:
                    raise ValueError("BERT binary postprocessing requires class labels.")
                return collapse_multiclass_to_binary(result, labels)
            if bert_output == "raw":
                return result
            raise ValueError(f"Unsupported BERT output mode: {bert_output}")
        raise ValueError(f"Unsupported backend for bert: {backend}")
    raise ValueError(f"Unsupported model family: {family}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run inference for LR, BERT, and models in pickle/ONNX/transformers formats."
    )
    parser.add_argument(
        "--family",
        required=True,
        choices=SUPPORTED_FAMILIES,
        help="Model family to run.",
    )
    parser.add_argument(
        "--backend",
        required=True,
        help="Backend/format to use for the selected family.",
    )
    parser.add_argument(
        "--bert-output",
        default="binary",
        choices=SUPPORTED_BERT_OUTPUTS,
        help="For BERT, return binary cyberbullying output or raw multiclass output.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        type=Path,
        help="Path to a pickle file, ONNX file, or transformers model directory.",
    )
    parser.add_argument(
        "--input-json",
        required=True,
        help='JSON array of samples. Use strings for text models or arrays for numeric LR inputs.',
    )
    args = parser.parse_args()

    backend = args.backend.lower()
    if backend not in SUPPORTED_BACKENDS[args.family]:
        allowed = ", ".join(SUPPORTED_BACKENDS[args.family])
        raise SystemExit(f"Backend '{backend}' is not supported for family '{args.family}'. Use one of: {allowed}.")

    samples = _load_samples(args.input_json)
    result = run_model(args.family, backend, args.model_path, samples, bert_output=args.bert_output)
    print(json.dumps(_prediction_to_dict(result), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
