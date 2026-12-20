r"""Score LightGlue's converted FP32 ONNX on a host, the way accuracy.py scores the compiled package.

Around the ONNX Runtime session it uses calibration's input encoding and mutual matching, and it shares the prepared
features and pose evaluation with accuracy.py. The baseline is what the package would score without quantization, on
the same 512-keypoint inputs and yfcc100m-keypoints-val pairs. model.yaml publishes it as the reference_metrics
entry with origin fp32_baseline, scored on every usable pair, which is what the script scores without --limit.

Set dataset to the extracted yfcc100m-keypoints-val directory. From the repository root, with convert.py's output in
build/lightglue_superpoint/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install -r models/lightglue_superpoint/scripts/requirements-accuracy.txt onnxruntime
    python models/lightglue_superpoint/scripts/fp32_baseline_accuracy.py \
        --onnx build/lightglue_superpoint/onnx/model.onnx --dataset "yfcc100m-keypoints-val=$dataset" \
        --output build/lightglue_superpoint/fp32-baseline.json

It writes build/lightglue_superpoint/fp32-baseline.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np
from calibration import INPUT_SHAPES, KEYPOINTS, dataset_root, matcher_inputs, matches, usable_pairs
from model_inputs import subset


def main(argv: list[str] | None = None) -> int:
    import onnxruntime

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument("--dataset", required=True, help="yfcc100m-keypoints-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many usable pairs, for a quick check")
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)
    root = dataset_root(Path(directory))
    pairs = subset.sample(usable_pairs(root), args.limit)

    session = onnxruntime.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    names = [value.name for value in session.get_inputs()]
    if names != list(INPUT_SHAPES):
        raise SystemExit(f"{args.onnx} takes {names}, expected {list(INPUT_SHAPES)}")

    def match_indices(image_a: accuracy.ImageFeatures, image_b: accuracy.ImageFeatures) -> np.ndarray:
        inputs = matcher_inputs(image_a, image_b)
        # The ONNX takes channels-first tensors and writes assignment[i, j] at [0, j, 0, i].
        feed = {name: np.ascontiguousarray(value.transpose(0, 3, 1, 2)) for name, value in inputs.items()}
        (assignment,) = session.run(None, feed)
        if not np.isfinite(assignment).all():
            raise RuntimeError("LightGlue ONNX returned a non-finite assignment")

        return matches(assignment.reshape(KEYPOINTS, KEYPOINTS).T)

    metrics, mean_matches = accuracy.evaluate(root, pairs, match_indices)
    rounded = {name: round(value, 4) for name, value in metrics.items()}
    result = {"dataset": dataset_id, "pairs": len(pairs), "metrics": rounded, "mean_matches": round(mean_matches, 1)}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
