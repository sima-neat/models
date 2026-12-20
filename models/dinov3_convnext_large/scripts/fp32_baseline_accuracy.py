r"""Score DINOv3 ConvNeXt Large's converted FP32 ONNX on a host, the way accuracy.py scores the compiled package.

The baseline is what the package would score without compilation or quantization, with the same imagenet-2012 val
images, preprocessing and k-NN scoring. model.yaml publishes it as the reference_metrics entry with origin
fp32_baseline, scored with --limit 5000, the sample accuracy.samples sets.

Set dataset to the extracted imagenet-2012-val directory. From the repository root, with convert.py's output in
build/dinov3_convnext_large/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install -r models/dinov3_convnext_large/scripts/requirements-accuracy.txt onnxruntime
    python models/dinov3_convnext_large/scripts/fp32_baseline_accuracy.py \
        --onnx build/dinov3_convnext_large/onnx/model.onnx --dataset "imagenet-2012-val=$dataset" --limit 5000 \
        --output build/dinov3_convnext_large/fp32-baseline.json

It writes build/dinov3_convnext_large/fp32-baseline.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np


def onnx_embedding(onnx: Path) -> accuracy.Embed:
    """Run the converted model.onnx on the CPU; it reads the NCHW layout of the image the MPK reads as HWC."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    (input_name,) = [value.name for value in session.get_inputs()]

    def embed(image: np.ndarray) -> np.ndarray:
        (embedding,) = session.run(["class_embedding"], {input_name: image.transpose(2, 0, 1)[None]})
        return embedding.reshape(-1)

    return embed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score every image of a seeded sample of classes, this many images")
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)

    result = accuracy.evaluate(Path(directory), onnx_embedding(args.onnx), args.limit)
    rounded = {name: round(value, 4) for name, value in result["metrics"].items()}
    output = {"dataset": dataset_id, "images": result["evaluated_samples"], "metrics": rounded}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
