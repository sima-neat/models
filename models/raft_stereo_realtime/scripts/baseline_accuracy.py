r"""Score RAFT-Stereo realtime's converted FP32 graph on the Scene Flow finalpass test pairs, as accuracy.py scores
the MPK.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/raft_stereo_realtime/scripts/requirements-accuracy.txt

    python models/raft_stereo_realtime/scripts/baseline_accuracy.py \
        --model-dir converted --dataset scene-flow-val=/path/to/scene-flow-val --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's test list, pair reader and per-image EPE and D1-all over pixels with true disparity above 0 and
under 192. The model class hands Neat the joined uint8 [left | right] frame, and Neat stretches it to 1920x540 and
applies its ImageNet preset. Scene Flow views are already 960x540, so the stretch keeps every pixel, and the host
scales the frame to [0, 1] and normalizes it with scene_flow's ImageNet mean and std in place of Neat's preset, so
normalized values can round differently from the DevKit's. The frame then moves from HWC to the graph's NCHW layout.
The baseline runs model.onnx, the graph the builds compile, in FP32; the graph pads the rows itself.
"""

from __future__ import annotations

import accuracy
import numpy as np
from model_inputs import subset
from model_report import onnx_baseline
from scene_flow import INPUT, MEAN, STD
from surgery import OUTPUT


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    available = accuracy.listed_pairs(args.dataset_dir)
    pairs = subset.sample(available, args.limit)
    selected = pairs[:1] if args.validate_only else pairs

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def disparity_of(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        frame = (np.concatenate([left, right], axis=1).astype(np.float32) / np.float32(255) - MEAN) / STD
        (disparity,) = session.run([OUTPUT], {INPUT: np.ascontiguousarray(frame.transpose(2, 0, 1)[None])})
        return disparity

    metrics = accuracy.evaluate(args.dataset_dir, selected, disparity_of)

    if args.validate_only:
        return 0

    conditions = (
        "each 960x540 view joined and ImageNet-normalized on the host in place of Neat's preset, "
        "pixels with true disparity above 0 and under 192"
    )
    names = [pair[0] for pair in pairs]
    onnx_baseline.save(args, {graph: session}, names, len(available), metrics, conditions, split=accuracy.SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
