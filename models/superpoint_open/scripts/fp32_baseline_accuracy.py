"""Measure the FP32 baseline: SuperPoint's ONNX on a host, scored exactly as accuracy.py scores the MPK.

The baseline is the accuracy the package would reach without quantization, on the same hpatches-val pairs and
inputs. surgery.py first cuts the converted ONNX to the raw heads the package ships, which decode() decodes in NumPy as
Neat's LightGlueV1 profile does on the board, with upstream's threshold, NMS radius and border. model.yaml publishes the
result as the reference_metrics entry with origin fp32_baseline. Run it on a host with numpy, onnx,
opencv-python-headless and onnxruntime, and tools/model_report on PYTHONPATH:

    PYTHONPATH=tools python models/superpoint_open/scripts/fp32_baseline_accuracy.py \\
        --onnx model.onnx --dataset hpatches-val=<directory> --output fp32-baseline.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import accuracy
import numpy as np
from keypoints import KEYPOINT_THRESHOLD, sample_descriptors_lightglue
from keypoints import decode as decode_heads


def decode(logits: np.ndarray, raw_descriptors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One image's channels-first heads to (x, y) keypoints, scores and unit descriptors, best first.

    Neat's LightGlueV1 profile: superpoint_pytorch.py's keypoints and scores, with descriptors sampled at LightGlue's
    coordinates. On the same MLA heads it gives Neat's keypoints in Neat's order, scores within 3e-7 and descriptors
    with a cosine of at least 0.9999998.
    """
    return decode_heads(logits, raw_descriptors, KEYPOINT_THRESHOLD, accuracy.TOP_K, sample_descriptors_lightglue)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument("--dataset", required=True, help="hpatches-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many sequences, for a quick check")
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)
    sequences = accuracy.selected_sequences(Path(directory), args.limit)

    import onnxruntime

    # surgery.py needs onnx, which the DevKit test environment lacks; only a baseline run cuts a graph.
    from surgery import prepare_model

    with tempfile.TemporaryDirectory(prefix="superpoint_open-") as temporary:
        heads = prepare_model(args.onnx, Path(temporary))
        session = onnxruntime.InferenceSession(str(heads), providers=["CPUExecutionProvider"])
    (input_name,) = [value.name for value in session.get_inputs()]

    def features_of(image: np.ndarray) -> tuple:
        logits, descriptors = session.run(None, {input_name: image[None, None]})
        return decode(logits[0], descriptors[0])

    metrics, keypoints = accuracy.evaluate(map(accuracy.load_sequence, sequences), len(sequences), features_of)
    rounded = {name: round(value, 4) for name, value in metrics.items()}
    result = {"dataset": dataset_id, "pairs": len(sequences) * len(accuracy.TARGETS), "metrics": rounded,
              "keypoints_per_image": keypoints}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
