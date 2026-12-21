r"""Score LightGlue's converted FP32 ONNX on yfcc100m-keypoints val with accuracy.py's pose scorer.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md sets
up, with models/lightglue_superpoint/scripts/requirements-accuracy.txt installed. --model-dir is the directory that step
4 of docs/getting-started.md writes. $dataset is a directory with annotations/images.txt, annotations/pairs_val.txt and
the val/ features.

    python models/lightglue_superpoint/scripts/baseline_accuracy.py \
        --model-dir build/lightglue_superpoint/onnx \
        --dataset "yfcc100m-keypoints-val=$dataset" \
        --output build/lightglue_superpoint/baseline

It writes reference.json and reference-metrics.yaml to build/lightglue_superpoint/baseline.

Use accuracy.py's usable pairs, seeded draw and pose AUC, the stored SuperPoint keypoints and descriptors, and
calibration.py's input encoding and mutual matching, which infer() applies on the DevKit. Only the execution differs:
ONNX Runtime takes the inputs channels-first and returns the assignment transposed.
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
    """Match one pair of stored features, the callable accuracy.evaluate scores."""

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
        f"{KEYPOINTS} stored SuperPoint keypoints per image from the image stretched to {SIZE}; mutual matches "
        f"above {calibration.MATCH_THRESHOLD}, {mean_matches:.1f} per pair; RANSAC at "
        f"{accuracy.RANSAC_PIXELS:g} px of the {SIZE} input; {len(pairs)} of {available} usable pairs"
    )
    selection = [f"{pair.name0} {pair.name1}" for pair in pairs]
    onnx_baseline.save(args, {graph: session}, selection, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
