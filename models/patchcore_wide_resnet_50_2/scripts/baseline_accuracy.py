"""Score PatchCore Wide ResNet-50-2's converted FP32 graph on MVTec AD with accuracy.py's PatchCore protocol.

See docs/local-accuracy-development.md for host setup and commands. Shares accuracy.py's seeded category sample,
memory bank and scorer. Replaces Neat with calibration.py's OpenCV bilinear stretch and NCHW ONNX Runtime inference on
the host.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import SIZE, preprocess_image
from model_report import onnx_baseline
from model_report.accuracy import prefetched
from surgery import INPUT, OUTPUTS


def patch_features(session: ort.InferenceSession) -> accuracy.Extract:
    def extract(paths: Sequence[Path]) -> np.ndarray:
        features = np.empty((len(paths) * accuracy.PATCHES, accuracy.FEATURES), dtype=np.float32)
        with contextlib.closing(prefetched(lambda path: preprocess_image(path.read_bytes()), paths)) as images:
            for index, image in enumerate(images):
                (grid,) = session.run(list(OUTPUTS), {INPUT: image.transpose(2, 0, 1)[None]})
                # The graph returns the grid channels first, the MPK channels last: one row per patch either way.
                rows = grid[0].reshape(accuracy.FEATURES, accuracy.PATCHES).T
                features[index * accuracy.PATCHES : (index + 1) * accuracy.PATCHES] = rows
        return features

    return extract


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    evaluated, available = accuracy.load_dataset(args.dataset_dir, args.limit)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)
    extract = patch_features(session)

    # A category's score needs its whole bank, so validation extracts the first image of the first category only.
    if args.validate_only:
        image = sorted((args.dataset_dir / evaluated[0] / "train" / "good").glob("*.png"))[:1]
        features = extract(image)
        if not np.isfinite(features).all() or not features.any():
            raise ValueError(f"unexpected patch features for {image}")

        return 0

    result = accuracy.evaluate(args.dataset_dir, extract, args.limit)
    conditions = (
        f"{SIZE}x{SIZE} OpenCV bilinear stretch; PatchCore with a {accuracy.CORESET_RATIO:.0%} coreset and Eq. 7 "
        f"over {accuracy.NEIGHBOURS} neighbours; mean image AUROC of {len(evaluated)} whole categories drawn with "
        "the shared seed"
    )
    onnx_baseline.save(
        args, {graph: session}, evaluated, available, result["metrics"], conditions, split=result["split"]
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
