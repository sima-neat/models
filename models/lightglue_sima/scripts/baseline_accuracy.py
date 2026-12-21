"""Score LightGlue SiMa's converted FP32 ONNX graph on yfcc100m-superpoint-open val.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's usable pairs, pose AUC scorer, and
calibration.py's input encoding and mutual matching; replaces Neat with channels-first FP32 ONNX Runtime on model.onnx.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import calibration
import numpy as np
import onnxruntime as ort
from model_report import onnx_baseline

KEYPOINTS = calibration.KEYPOINTS
SIZE = f"{calibration.IMAGE_WIDTH}x{calibration.IMAGE_HEIGHT}"


def open_matcher(graph: Path) -> ort.InferenceSession:
    session = onnx_baseline.open_session(graph)

    names = [value.name for value in session.get_inputs()]
    if names != list(calibration.INPUT_SHAPES):
        raise ValueError(f"{graph} takes {names}, expected {list(calibration.INPUT_SHAPES)}")

    return session


def matcher(session: ort.InferenceSession) -> accuracy.MatchIndices:
    def match_indices(image0: accuracy.ImageFeatures, image1: accuracy.ImageFeatures) -> np.ndarray:
        inputs = calibration.matcher_inputs(image0, image1)
        # The ONNX takes channels-first tensors and writes assignment[i, j] at [0, j, 0, i].
        feeds = {name: np.ascontiguousarray(value.transpose(0, 3, 1, 2)) for name, value in inputs.items()}
        (assignment,) = session.run(None, feeds)
        if assignment.shape != (1, KEYPOINTS, 1, KEYPOINTS) or not np.isfinite(assignment).all():
            raise ValueError(f"expected a finite [1, {KEYPOINTS}, 1, {KEYPOINTS}] assignment, got {assignment.shape}")

        return calibration.matches(assignment.reshape(KEYPOINTS, KEYPOINTS).T)

    return match_indices


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    root, pairs, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    split = calibration.split_of(root)
    if split != args.pin["variant"]:
        raise ValueError(f"expected {args.pin['variant']} pairs in {root}, found {split}")

    if args.validate_only:
        pairs = pairs[:1]

    graph = args.model_dir / "model.onnx"
    session = open_matcher(graph)

    metrics, mean_matches = accuracy.evaluate(root, pairs, matcher(session))

    if args.validate_only:
        return 0

    conditions = (
        f"{KEYPOINTS} stored SuperPoint Open keypoints per image from the image stretched to {SIZE}; mutual matches "
        f"above {calibration.MATCH_THRESHOLD}, {mean_matches:.1f} per pair; RANSAC at "
        f"{accuracy.RANSAC_PIXELS:g} px of the {SIZE} input; {len(pairs)} of {available} usable pairs"
    )
    selection = [f"{pair.name0} {pair.name1}" for pair in pairs]
    onnx_baseline.save(args, {graph: session}, selection, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
