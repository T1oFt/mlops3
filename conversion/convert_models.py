from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_conversion import (
    ConversionPlan,
    convert_all,
    export_bert_optimized_to_onnx,
    export_bert_quantized_to_onnx,
    export_bert_to_onnx,
    export_lr_to_onnx,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert supported models to ONNX.")
    parser.add_argument(
        "--family",
        choices=("lr", "bert", "all"),
        default="all",
        help="Which model family to convert.",
    )
    parser.add_argument(
        "--lr-pickle-path",
        type=Path,
        default=Path("models") / "LRModel",
        help="Path to the LR pickle artifact.",
    )
    parser.add_argument(
        "--lr-onnx-path",
        type=Path,
        default=Path("onnx_models") / "lr" / "LRModel.onnx",
        help="Output path for LR ONNX model.",
    )
    parser.add_argument(
        "--bert-model-dir",
        type=Path,
        default=Path("models") / "bert",
        help="Path to the Hugging Face BERT model directory.",
    )
    parser.add_argument(
        "--bert-onnx-dir",
        type=Path,
        default=Path("onnx_models") / "bert",
        help="Output directory for BERT ONNX model.",
    )
    parser.add_argument(
        "--bert-o2-onnx-dir",
        type=Path,
        default=Path("onnx_models") / "bert_o2",
        help="Output directory for optimized BERT ONNX model.",
    )
    parser.add_argument(
        "--bert-int8-onnx-dir",
        type=Path,
        default=Path("onnx_models") / "bert_int8",
        help="Output directory for quantized BERT ONNX model.",
    )
    args = parser.parse_args()

    if args.family == "lr":
        result = export_lr_to_onnx(args.lr_pickle_path, args.lr_onnx_path)
        print(result)
        return 0

    if args.family == "bert":
        for result in (
            export_bert_to_onnx(args.bert_model_dir, args.bert_onnx_dir),
            export_bert_optimized_to_onnx(args.bert_model_dir, args.bert_o2_onnx_dir),
            export_bert_quantized_to_onnx(args.bert_model_dir, args.bert_int8_onnx_dir),
        ):
            print(result)
        return 0

    plan = ConversionPlan(
        lr_pickle_path=args.lr_pickle_path,
        lr_onnx_path=args.lr_onnx_path,
        bert_model_dir=args.bert_model_dir,
        bert_onnx_dir=args.bert_onnx_dir,
        bert_o2_onnx_dir=args.bert_o2_onnx_dir,
        bert_int8_onnx_dir=args.bert_int8_onnx_dir,
    )
    for result in convert_all(plan):
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
