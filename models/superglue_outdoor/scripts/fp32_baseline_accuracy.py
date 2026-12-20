r"""Score SuperGlue Outdoor's converted FP32 ONNX on a host, the way accuracy.py scores the compiled package.

The baseline shares the input encoding, Sinkhorn matching and pose scoring with the compiled model. ONNX Runtime
takes the inputs channels-first and returns the transposed couplings. model.yaml publishes the scores as the
reference_metrics entry with origin fp32_baseline, scored on every usable pair, which is what the script scores
without --limit.

Set dataset to the extracted yfcc100m-keypoints-val directory. From the repository root, with convert.py's output in
build/superglue_outdoor/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install -r models/superglue_outdoor/scripts/requirements-accuracy.txt onnxruntime
    python models/superglue_outdoor/scripts/fp32_baseline_accuracy.py \
        --onnx build/superglue_outdoor/onnx/model.onnx --dataset "yfcc100m-keypoints-val=$dataset" \
        --output build/superglue_outdoor/fp32-baseline.json

It writes build/superglue_outdoor/fp32-baseline.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np
from inference import Features, Matches, SuperglueOutdoor
from model_inputs import subset

# The ONNX returns couplings[1, j, 1, i]: image-1 keypoints on the channel axis, image-0 keypoints on the width axis.
COUPLINGS = accuracy.KEYPOINTS + 1


def couplings_from_onnx(output: np.ndarray) -> np.ndarray:
    """The [i, j] couplings matrix, image-0 keypoints as rows, from the ONNX's [1, j, 1, i] output."""
    if output.shape != (1, COUPLINGS, 1, COUPLINGS):
        raise ValueError(f"unexpected ONNX output: {output.shape}")

    if not np.isfinite(output).all():
        raise ValueError("ONNX output contains non-finite values")

    return output.reshape(COUPLINGS, COUPLINGS).T


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the five metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many usable pairs, for a quick check")
    args = parser.parse_args(argv)

    dataset_id, _, directory = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not directory:
        parser.error(f"--dataset must be {accuracy.DATASET}=<extracted directory>, got {args.dataset}")

    dataset = accuracy.load_dataset(Path(directory))
    pairs = subset.sample(accuracy.usable_pairs(dataset), args.limit)

    import onnxruntime

    session = onnxruntime.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    names = [value.name for value in session.get_inputs()]
    if set(names) != set(SuperglueOutdoor.INPUTS):
        raise SystemExit(f"{args.onnx} takes {names}, expected {list(SuperglueOutdoor.INPUTS)}")

    def infer(features_a: Features, features_b: Features) -> Matches:
        inputs = SuperglueOutdoor.matcher_inputs(features_a, features_b)
        feeds = {
            name: np.ascontiguousarray(value.transpose(0, 3, 1, 2))
            for name, value in zip(SuperglueOutdoor.INPUTS, inputs, strict=True)
        }
        (output,) = session.run(None, feeds)

        return SuperglueOutdoor.sinkhorn_matches(couplings_from_onnx(output))

    metrics, _ = accuracy.evaluate(dataset, pairs, infer)

    rounded = {name: round(value, 4) for name, value in metrics.items()}
    args.output.write_text(json.dumps({"pairs": len(pairs), "metrics": rounded}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
