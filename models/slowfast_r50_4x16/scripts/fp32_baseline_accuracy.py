"""Measure the FP32 baseline: the cut ONNX on a host, scored exactly as accuracy.py scores the MPK.

The baseline is the accuracy the package would reach without quantization, on the same Kinetics-400 validation
videos, the same single center view and the same ranking. It runs surgery.py on the converted ONNX, so it scores
the graph the compiler receives. model.yaml publishes the result as the reference_metrics entry with origin
fp32_baseline. Run it on a host with onnx, onnxruntime, OpenCV and tools/ on PYTHONPATH:

    PYTHONPATH=tools python models/slowfast_r50_4x16/scripts/fp32_baseline_accuracy.py \\
        --onnx model.onnx --dataset kinetics-400-mini=<directory> --output fp32-baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import accuracy
import numpy as np
from calibration import stacked_pathways
from surgery import FAST_INPUT, SLOW_INPUT, prepare_model


def onnx_inference(graph: Path) -> accuracy.Inference:
    """Run the cut ONNX on the CPU; it reads in (N, C, T*H, W) order the inputs the MPK reads channels last."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    # The CPUs this process may run on, so taskset limits the threads too.
    options.intra_op_num_threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    session = onnxruntime.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])

    def infer(clip: np.ndarray) -> np.ndarray:
        inputs = dict(zip((SLOW_INPUT, FAST_INPUT), stacked_pathways(clip)))
        (logits,) = session.run(None, {name: value.transpose(2, 0, 1)[None] for name, value in inputs.items()})
        return logits

    return infer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the model.onnx convert.py wrote")
    parser.add_argument("--dataset", required=True, help="kinetics-400-mini=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of videos, for a quick check")
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)

    with tempfile.TemporaryDirectory(prefix="slowfast-fp32-") as temporary:
        graph = prepare_model(args.onnx, Path(temporary))
        result = accuracy.evaluate(Path(directory), onnx_inference(graph), args.limit)
    rounded = {name: round(value, 4) for name, value in result["metrics"].items()}
    output = {"dataset": dataset_id, "videos": result["evaluated_samples"], "metrics": rounded}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
