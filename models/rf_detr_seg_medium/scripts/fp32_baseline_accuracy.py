"""Measure the FP32 baseline: RF-DETR Seg Medium's converted ONNX on a host, scored as accuracy.py scores the MPKs.

The baseline is the accuracy the package would reach without quantization, on the same 432x432 inputs and COCO
val2017 images. model.yaml publishes it as the reference_metrics entry with origin fp32_baseline. Take the
backbone.onnx and decoder.onnx that convert.py publishes, then run them on a host with numpy,
opencv-python-headless, Pillow, faster-coco-eval and onnxruntime, and tools/model_report on PYTHONPATH:

    PYTHONPATH=tools python models/rf_detr_seg_medium/scripts/fp32_baseline_accuracy.py \\
        --backbone backbone.onnx --decoder decoder.onnx --dataset coco-2017-val=<directory> \\
        --output fp32-baseline.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import accuracy
import numpy as np


def onnx_pipeline(backbone: Path, decoder: Path) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return a function that runs one preprocessed image through the backbone and decoder ONNX, selecting the top
    proposals between them as accuracy.py does, with outputs laid out as the MPKs'."""
    import onnxruntime as ort

    backbone_session = ort.InferenceSession(str(backbone), providers=["CPUExecutionProvider"])
    decoder_session = ort.InferenceSession(str(decoder), providers=["CPUExecutionProvider"])
    decoder_inputs = [value.name for value in decoder_session.get_inputs()]

    def infer(image):
        # accuracy.preprocess returns HWC; the backbone takes NCHW, and the decoder returns masks as
        # [1, query, height, width].
        features, scores, boxes = backbone_session.run(None, {"input": image.transpose(2, 0, 1)[None]})
        proposals = accuracy.select_top_proposals(scores, boxes)
        dets, labels, masks = decoder_session.run(None, dict(zip(decoder_inputs, (features, proposals), strict=True)))
        return dets, labels, masks[0].transpose(1, 2, 0)

    return infer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", type=Path, required=True, help="the backbone.onnx convert.py publishes")
    parser.add_argument("--decoder", type=Path, required=True, help="the decoder.onnx convert.py publishes")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of images, for a quick check")
    args = parser.parse_args(argv)
    dataset_dir = args.dataset.split("=", 1)[1]
    # Only the metrics: a model report records the board it ran on, which a host lacks.
    metrics = accuracy.evaluate(onnx_pipeline(args.backbone, args.decoder), Path(dataset_dir), args.limit)["metrics"]
    args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in metrics.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
