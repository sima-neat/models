"""Measure the FP32 baseline: PatchCore Wide ResNet-50-2's converted model.onnx on a host, scored exactly as
accuracy.py scores the MPK.

The baseline is the image AUROC the package would reach without compilation or quantization, on the same MVTec AD
categories, preprocessing, memory bank and scoring. model.yaml publishes the result as the reference_metrics entry
with origin fp32_baseline, scored with the --limit its accuracy.samples sets. Run it on a host with OpenCV,
onnxruntime, and tools on PYTHONPATH:

    PYTHONPATH=tools python models/patchcore_wide_resnet_50_2/scripts/fp32_baseline_accuracy.py \\
        --onnx model.onnx --dataset mvtec-ad-full=<directory> --limit 5 --output fp32-baseline.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np


def onnx_features(onnx: Path) -> accuracy.Extract:
    """Run the converted model.onnx on the CPU; it reads the NCHW layout of the image the MPK reads as HWC."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    (input_name,) = [value.name for value in session.get_inputs()]

    def extract(image: np.ndarray) -> np.ndarray:
        (features,) = session.run(None, {input_name: image.transpose(2, 0, 1)[None]})
        return accuracy.decode(features)

    return extract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument("--dataset", required=True, help="mvtec-ad-full=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many whole categories")
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)

    result = accuracy.evaluate(Path(directory), onnx_features(args.onnx), args.limit)
    rounded = {name: round(value, 4) for name, value in result["metrics"].items()}
    output = {"dataset": dataset_id, "categories": result["details"]["categories"], "metrics": rounded}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
