"""Score YuNet-s's converted FP32 ONNX graph on the WIDER FACE validation split's easy, medium and hard subsets.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's image selection, image reader, row
rounding and WIDER FACE evaluation, and the inference class's decoder and NMS settings. In place of Neat's letterbox it
letterboxes on the host as calibration.py does: OpenCV bilinear, centered and zero-padded, with the resized shorter side
rounded to nearest where Neat rounds it up, so a resized side and its padding can differ by one pixel.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import accuracy
import cv2
import numpy as np
import onnxruntime as ort
from calibration import letterbox, letterbox_geometry
from inference import YunetS
from model_report import onnx_baseline
from model_report.accuracy import prefetched
from surgery import INPUT, OUTPUTS

CONDITIONS = (
    f"each image letterboxed to {YunetS.INPUT_SIZE}x{YunetS.INPUT_SIZE} on the host, centered and zero-padded, BGR "
    f"pixel values; FaceDetectorYN decode; score threshold {YunetS.SCORE_THRESHOLD}, NMS IoU {YunetS.NMS_THRESHOLD}, "
    f"top {YunetS.TOP_K}"
)


def predict(
    session: ort.InferenceSession, root: Path, items: list[tuple[str, str]]
) -> Iterator[tuple[tuple[str, str], np.ndarray]]:
    """Each image's detections in image pixels, as accuracy.py rounds them."""

    def load_image(item: tuple[str, str]) -> tuple[np.ndarray, int, int]:
        bgr = cv2.cvtColor(accuracy.read_rgb(root, *item), cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        pixels = letterbox(bgr).astype(np.float32).transpose(2, 0, 1)
        return np.ascontiguousarray(pixels[None]), width, height

    with contextlib.closing(prefetched(load_image, items)) as images:
        for item, (pixels, width, height) in zip(items, images, strict=True):
            # The converted graph returns NCHW head maps, the MPK channels-last.
            heads = [head.transpose(0, 2, 3, 1) for head in session.run(OUTPUTS, {INPUT: pixels})]
            gain, _, (left, top, _, _) = letterbox_geometry(width, height)
            faces = YunetS.unletterbox(YunetS.decode(heads), gain, left, top)
            yield item, accuracy.widerface_rows(faces)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    root, ground_truth, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = ground_truth[:1] if args.validate_only else ground_truth
    items = [(event, name) for event, name, _, _ in selected]

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    with contextlib.closing(predict(session, root, items)) as predictions:
        detections = dict(predictions)

    if args.validate_only:
        return 0

    metrics = accuracy.evaluate(detections, ground_truth)
    names = [f"{event}/{name}" for event, name in items]
    onnx_baseline.save(args, {graph: session}, names, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
