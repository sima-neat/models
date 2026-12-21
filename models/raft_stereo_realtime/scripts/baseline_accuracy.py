"""Score RAFT-Stereo (realtime)'s converted FP32 ONNX graph on the Scene Flow finalpass test pairs.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's test list, pair reader, and OpenStereo
per-image EPE and D1-all scorer; replaces Neat with host ImageNet normalization and FP32 ONNX Runtime on model.onnx.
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
