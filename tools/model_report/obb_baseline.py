"""Score a DOTA oriented-box model's converted FP32 heads on the host through its own DevKit steps.

The YOLO11, YOLOv8 and YOLO26 OBB models share their windows, letterbox, DOTA image draw and scorer, and differ only
in how their inference class decodes one window. Each model's baseline_accuracy.py passes its own accuracy.py,
calibration.py, surgery.py and inference class, so ONNX Runtime replaces only the MPK.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from model_inputs import subset

from . import log, onnx_baseline


@dataclass(frozen=True)
class ObbBaseline:
    """One OBB model's host steps: its inference class and the stage scripts whose steps the baseline reuses.

    Attributes:
        model: The inference class. Its tile_windows(), decode_window(), merge() and corners() run as infer() runs
            them.
        detections_type: inference.OrientedDetections, which accuracy.score() reads.
        accuracy: accuracy.py, for the DOTA paths, image count, prefetch and scorer.
        calibration: calibration.py, for the image reader and the window letterbox.
        surgery: surgery.py, for the converted graph's input and head output names.
    """

    model: Any
    detections_type: type
    accuracy: ModuleType
    calibration: ModuleType
    surgery: ModuleType

    def main(self, script: str, doc: str, argv: list[str] | None) -> int:
        """Score the declared DOTA draw and save its DOTA Task 1 metrics."""
        args = onnx_baseline.parse_args(script, doc, argv)

        names, available = self.select_images(args.dataset_dir, args.limit)
        selected = names[:1] if args.validate_only else names

        graph = args.model_dir / "model.onnx"
        session = onnx_baseline.open_session(graph)

        detections = self.predict(session, args.dataset_dir / self.accuracy.IMAGES, selected)

        if args.validate_only:
            return 0

        if not any(len(found.scores) for found in detections.values()):
            raise SystemExit(f"{args.model_id} produced no detections on the selected DOTA images")

        metrics, _ = self.accuracy.score(detections, args.dataset_dir / self.accuracy.LABELS)
        measured = {name: metrics[name] for name in self.accuracy.METRICS}
        onnx_baseline.save(args, {graph: session}, names, available, measured, self.conditions())

        return 0

    def select_images(self, dataset: Path, limit: int | None) -> tuple[list[str], int]:
        """Return the val image names accuracy.py scores, in sample order, and the number available."""
        available = sorted(path.name for path in (dataset / self.accuracy.IMAGES).glob("*.jpg"))
        if len(available) != self.accuracy.VAL_IMAGES:
            raise SystemExit(f"expected {self.accuracy.VAL_IMAGES} DOTA-v1.0 val images, found {len(available)}")

        return subset.sample(available, limit), len(available)

    def predict(self, session: Any, image_dir: Path, names: list[str]) -> dict[str, Any]:
        """Collect each image's merged detections in sample order, decoding images ahead as accuracy.py does."""

        def load_image(name: str) -> np.ndarray:
            return self.calibration.decode_image((image_dir / name).read_bytes())

        detections = {}
        total = len(names)
        with contextlib.closing(self.accuracy.prefetched(load_image, names)) as images:
            for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
                detections[name] = self.detect(session, image)

                if count == 1 or count % 50 == 0 or count == total:
                    log(f"{count}/{total} images")

        return detections

    def detect(self, session: Any, image: np.ndarray) -> Any:
        """Run every window of one RGB image and merge their detections, as the model's infer() does."""
        height, width = image.shape[:2]
        window_detections = []

        for window in self.model.tile_windows(width, height):
            x0, y0, x1, y1 = window
            tile = self.calibration.preprocess_tile(image[y0:y1, x0:x1])
            batch = np.ascontiguousarray(tile.transpose(2, 0, 1)[None])

            # decode_window reads the heads in the MPK's NHWC layout.
            outputs = onnx_baseline.run_heads(session, self.surgery, batch)
            heads = [head.transpose(0, 2, 3, 1) for head in outputs]
            window_detections.append(self.model.decode_window(heads, window, width, height))

        merged = self.model.merge(np.concatenate(window_detections))
        boxes = merged[:, :5]

        return self.detections_type(
            boxes=boxes,
            corners=self.model.corners(boxes),
            scores=merged[:, 5],
            class_ids=merged[:, 6].astype(np.int64),
        )

    def conditions(self) -> str:
        """Describe the windows and the model's own window selection and merge."""
        model, calibration = self.model, self.calibration
        windows = f"{calibration.IMAGE_SIZE}x{calibration.IMAGE_SIZE} windows every {calibration.TILE_STEP} pixels"

        # YOLO26's end-to-end head ranks box-class pairs without NMS; the DFL heads run Ultralytics' validation NMS.
        if hasattr(model, "TOP_K"):
            selection = f"best {model.TOP_K} box-class pairs above {model.SCORE_THRESHOLD} per window"
        else:
            selection = (
                f"multi-label scores above {model.SCORE_THRESHOLD}, probabilistic-IoU Fast-NMS at {model.NMS_IOU}, "
                f"top {model.MAX_DET} per window"
            )

        return f"{windows}, letterbox, {selection}, windows merged at IoU {model.MERGE_IOU}"
