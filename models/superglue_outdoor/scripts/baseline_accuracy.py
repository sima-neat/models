"""Score SuperGlue Outdoor's converted FP32 ONNX graph on YFCC100M val pairs.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's usable pairs and pose/epipolar scorer plus
SuperglueOutdoor's input encoding and Sinkhorn matching; replaces Neat with channels-first FP32 ONNX Runtime on
model.onnx.
"""

from __future__ import annotations

import accuracy
import numpy as np
import onnxruntime as ort
from inference import Features, Matches, SuperglueOutdoor
from model_inputs import subset
from model_report import onnx_baseline

# The ONNX returns couplings[1, j, 1, i]: image-1 keypoints on the channel axis, image-0 keypoints on the width axis.
COUPLINGS = accuracy.KEYPOINTS + 1


def couplings_from_onnx(output: np.ndarray) -> np.ndarray:
    """The [i, j] couplings matrix, image-0 keypoints as rows, from the ONNX's [1, j, 1, i] output."""
    if output.shape != (1, COUPLINGS, 1, COUPLINGS):
        raise ValueError(f"unexpected ONNX output: {output.shape}")

    if not np.isfinite(output).all():
        raise ValueError("ONNX output contains non-finite values")

    return output.reshape(COUPLINGS, COUPLINGS).T


def matcher(session: ort.InferenceSession) -> accuracy.Infer:
    def infer(features_a: Features, features_b: Features) -> Matches:
        inputs = SuperglueOutdoor.matcher_inputs(features_a, features_b)
        feeds = {
            name: np.ascontiguousarray(value.transpose(0, 3, 1, 2))
            for name, value in zip(SuperglueOutdoor.INPUTS, inputs, strict=True)
        }
        (output,) = session.run(None, feeds)

        return SuperglueOutdoor.sinkhorn_matches(couplings_from_onnx(output))

    return infer


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    dataset = accuracy.load_dataset(args.dataset_dir)
    usable = accuracy.usable_pairs(dataset)
    pairs = subset.sample(usable, args.limit)
    if args.validate_only:
        pairs = pairs[:1]

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    metrics, details = accuracy.evaluate(dataset, pairs, matcher(session))

    if args.validate_only:
        return 0

    conditions = (
        f"{accuracy.KEYPOINTS} stored SuperPoint keypoints per image from the image stretched to "
        f"{accuracy.SUPERPOINT_WIDTH}x{accuracy.SUPERPOINT_HEIGHT}; {SuperglueOutdoor.SINKHORN_ITERATIONS} Sinkhorn "
        f"iterations, {SuperglueOutdoor.MATCH_THRESHOLD} match threshold, {details['matches']} matches per pair; "
        f"{len(pairs)} of {accuracy.PAIRS} pairs"
    )
    onnx_baseline.save(args, {graph: session}, pairs, len(usable), metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
