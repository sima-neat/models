"""Score a LightGlue matcher's converted FP32 ONNX on the host as its accuracy.py scores the MPK on a DevKit.

The LightGlue packages share one matcher interface, input encoding, mutual-match extraction and pose scorer, and
differ only in their weights and the stored keypoints they match. Each model's baseline_accuracy.py passes its own
accuracy and calibration modules here: accuracy.py's usable pairs, seeded draw and pose AUC, and calibration.py's
input encoding and mutual matching, which LightGlue's infer() applies on the DevKit.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np

from . import onnx_baseline

GRAPH = "model.onnx"


def main(script: str, description: str, argv: list[str] | None, accuracy: ModuleType, calibration: ModuleType,
         extractor: str) -> int:
    """Score the declared dataset's usable pairs, extractor naming the keypoints the dataset stores."""
    args = onnx_baseline.parse_args(script, description, argv)

    root, pairs, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    split = calibration.split_of(root)
    if split != args.pin["variant"]:
        raise ValueError(f"expected {args.pin['variant']} pairs in {root}, found {split}")

    if args.validate_only:
        pairs = pairs[:1]

    graph = args.model_dir / GRAPH
    session = onnx_baseline.open_session(graph)
    names = [value.name for value in session.get_inputs()]
    if names != list(calibration.INPUT_SHAPES):
        raise ValueError(f"{graph} takes {names}, expected {list(calibration.INPUT_SHAPES)}")

    keypoints = calibration.KEYPOINTS

    def match_indices(image0: tuple, image1: tuple) -> np.ndarray:
        inputs = calibration.matcher_inputs(image0, image1)
        # The ONNX takes channels-first tensors and writes assignment[i, j] at [0, j, 0, i].
        feeds = {name: np.ascontiguousarray(value.transpose(0, 3, 1, 2)) for name, value in inputs.items()}
        (assignment,) = session.run(None, feeds)
        if assignment.shape != (1, keypoints, 1, keypoints) or not np.isfinite(assignment).all():
            raise ValueError(f"expected a finite [1, {keypoints}, 1, {keypoints}] assignment, got {assignment.shape}")

        return calibration.matches(assignment.reshape(keypoints, keypoints).T)

    metrics, mean_matches = accuracy.evaluate(root, pairs, match_indices)

    if args.validate_only:
        return 0

    size = f"{calibration.IMAGE_WIDTH}x{calibration.IMAGE_HEIGHT}"
    conditions = (
        f"{keypoints} stored {extractor} keypoints per image from the image stretched to {size}; mutual matches above "
        f"{calibration.MATCH_THRESHOLD}, {mean_matches:.1f} per pair; RANSAC at {accuracy.RANSAC_PIXELS:g} px of the "
        f"{size} input; {len(pairs)} of {available} usable pairs"
    )
    selection = [f"{pair.name0} {pair.name1}" for pair in pairs]
    onnx_baseline.save(args, {graph: session}, selection, available, metrics, conditions)

    return 0
