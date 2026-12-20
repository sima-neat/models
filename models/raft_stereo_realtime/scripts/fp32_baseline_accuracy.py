r"""Score RAFT-Stereo realtime's converted FP32 ONNX on a host, the way accuracy.py scores the compiled package.

Both paths score the same Scene Flow test pairs. The baseline normalizes images on the host with calibration's
ImageNet statistics, where the compiled model uses Neat's ImageNet preset, so the gap between them is not only
quantization loss. The upstream project publishes no Scene Flow score for the realtime model. model.yaml publishes
this baseline as the reference_metrics entry with origin fp32_baseline, scored on all 4,370 test pairs, which is
what the script scores without --limit.

Set dataset to the extracted scene-flow-val directory. From the repository root, with convert.py's output in
build/raft_stereo_realtime/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install -r models/raft_stereo_realtime/scripts/requirements-accuracy.txt onnxruntime
    python models/raft_stereo_realtime/scripts/fp32_baseline_accuracy.py \
        --onnx build/raft_stereo_realtime/onnx/model.onnx --dataset "scene-flow-val=$dataset" \
        --output build/raft_stereo_realtime/fp32-baseline.json

It writes build/raft_stereo_realtime/fp32-baseline.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np
from model_inputs import subset
from scene_flow import INPUT, MEAN, STD


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the model.onnx the conversion publishes")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the two metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of pairs, for a quick check")
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != accuracy.DATASET:
        raise SystemExit(f"--dataset must be {accuracy.DATASET}, got {dataset_id}")
    dataset = Path(directory)
    pairs = subset.sample(accuracy.listed_pairs(dataset), args.limit)

    import onnxruntime

    session = onnxruntime.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

    def disparity_of(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        # The ONNX takes the ImageNet-normalized [left | right] frame channels-first: [1, 3, 540, 1920].
        frame = (np.concatenate([left, right], axis=1).astype(np.float32) / np.float32(255) - MEAN) / STD
        (output,) = session.run(None, {INPUT: np.ascontiguousarray(frame.transpose(2, 0, 1)[None])})
        return output

    metrics = accuracy.evaluate(dataset, pairs, disparity_of)
    rounded = {name: round(value, 4) for name, value in metrics.items()}
    args.output.write_text(json.dumps({"pairs": len(pairs), "metrics": rounded}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
