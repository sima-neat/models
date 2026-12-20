"""Find people and their 17 COCO body keypoints in one image with YOLO26x-pose on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into pose/. Then run

    python inference.py --model-package-dir pose --input people.jpg

Each line lists a person scoring at least 0.25, its box corners, and its 17 keypoints in COCO order, as x, y in
image pixels and a visibility score from 0 to 1.

The letterbox runs on the CPU with OpenCV, the MPK runs the network, and NumPy decodes its head outputs.
"""

# Copied from models/yolo26n_pose/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline decodes with this class without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

IMAGE_SIZE = 640
FILL = 114
KEYPOINTS = 17
STRIDES = (8, 16, 32)
# The MPK returns bbox_0..2, class_logit_0..2 then keypoint_0..2 in NHWC. Anchors are the grid-cell centres of
# each level, row-major from stride 8 to stride 32, as Ultralytics' make_anchors lays them out.
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
OUTPUT_SHAPES = [(1, size, size, channels) for channels in (4, 1, KEYPOINTS * 3) for size in GRIDS]
ANCHORS = np.concatenate(
    [np.stack(np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5), axis=-1).reshape(-1, 2) for size in GRIDS]
)
ANCHOR_STRIDES = np.repeat(STRIDES, [size * size for size in GRIDS])[:, None]
# The CLI prints only confident people. infer() returns every kept person, as COCO scoring needs.
DISPLAY_SCORE = 0.25


class Yolo26xPose:
    """Runs YOLO26x-pose person and keypoint detection on a Modalix DevKit.

    Attributes:
        model: pyneat.Model of the compiled network. It takes the letterboxed 640x640 float32 input from
            input_tensor() and returns the raw head outputs, which decode() turns into people.
    """

    # Ultralytics' end-to-end selection and validation settings: the best 300 anchors scoring above 0.001. With one
    # class, its second top-k over anchor/class pairs keeps the same anchors.
    TOP_K = 300
    SCORE_THRESHOLD = 0.001

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the model package. The runner is built on the first infer() call.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        self.model = pyneat.Model(str(mpk))
        self._runner: Any | None = None

    def __enter__(self) -> Yolo26xPose:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> PosePredictions:
        """Runs one synchronous pass on an RGB image.

        Args:
            image_rgb: HWC uint8 RGB image of any size.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            The people in the image, in image pixels, best score first.
        """
        tensor = self.input_tensor(image_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            run_outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run can leave the runner unusable, so the next call builds a new one.
            self.close()
            raise

        outputs = [output.to_numpy(copy=False) for output in run_outputs]

        height, width = image_rgb.shape[:2]
        return self.decode(outputs, width, height)

    @staticmethod
    def input_tensor(image_rgb: np.ndarray) -> Any:
        """Letterbox an RGB image to 640x640 and scale it to [0, 1], as the tensor inference and the benchmark take."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8 or not image_rgb.size:
            raise ValueError(f"expected a non-empty HWC uint8 RGB image, got {image_rgb.dtype} {image_rgb.shape}")

        letterboxed = _letterbox(image_rgb).astype(np.float32) / np.float32(255)
        return pyneat.Tensor.from_numpy(np.ascontiguousarray(letterboxed), copy=True)

    @classmethod
    def decode(cls, outputs: list[np.ndarray], width: int, height: int) -> PosePredictions:
        """Select people as the exported Ultralytics head does and map them onto a width x height image.

        Keeps the TOP_K anchors by person score that score above SCORE_THRESHOLD.
        """
        shapes = [output.shape for output in outputs]
        if shapes != OUTPUT_SHAPES:
            raise ValueError(f"unexpected MPK outputs: {shapes}")

        distances = np.concatenate([output.reshape(-1, 4) for output in outputs[:3]])
        logits = np.concatenate([output.reshape(-1) for output in outputs[3:6]])
        keypoints = np.concatenate([output.reshape(-1, KEYPOINTS, 3) for output in outputs[6:]])
        if not (np.isfinite(distances).all() and np.isfinite(logits).all() and np.isfinite(keypoints).all()):
            raise ValueError("MPK output contains non-finite values")

        scores = _sigmoid(logits)
        anchor = _top(scores, cls.TOP_K)
        anchor = anchor[scores[anchor] > cls.SCORE_THRESHOLD]
        centres, strides = ANCHORS[anchor], ANCHOR_STRIDES[anchor]

        # Box side distances are in grid cells: left and top from the anchor, then right and bottom.
        corners = np.hstack([centres - distances[anchor, :2], centres + distances[anchor, 2:]])
        boxes = _image_points((corners * strides).reshape(-1, 2), width, height).reshape(-1, 4)

        # Keypoint channels interleave x, y and a visibility logit. x and y are grid-cell offsets from the anchor.
        people = keypoints[anchor]
        input_xy = ((people[..., :2] + centres[:, None]) * strides[:, None]).reshape(-1, 2)
        xy = _image_points(input_xy, width, height).reshape(-1, KEYPOINTS, 2)
        visibility = _sigmoid(people[..., 2:])

        return PosePredictions(
            boxes=_owned(boxes),
            scores=_owned(scores[anchor]),
            keypoints=_owned(np.concatenate([xy, visibility], axis=2)),
        )

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single YOLO26x-pose archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores, so the rest of the name after the model ID is the build.
            build = mpk.name.removesuffix("_mpk.tar.gz").removeprefix("yolo26x_pose_")
            if mpk.name.startswith("yolo26x_pose_") and build and "_" not in build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolo26x_pose_<build>_mpk.tar.gz in {model_package_dir}, found {found}")


@dataclass(frozen=True, eq=False)
class PosePredictions:
    """People in one image, best score first. Every array is owned and read-only.

    Attributes:
        boxes: float64 (N, 4) x1, y1, x2, y2 in image pixels, clipped to the image.
        scores: float64 (N,) person confidence from 0 to 1.
        keypoints: float64 (N, 17, 3) in COCO keypoint order: x and y in image pixels, clipped to the image, then a
            visibility score from 0 to 1.
    """

    boxes: np.ndarray
    scores: np.ndarray
    keypoints: np.ndarray


def _letterbox_geometry(width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Return Ultralytics' LetterBox gain, resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = (round(width * gain), round(height * gain))
    pad_x, pad_y = (IMAGE_SIZE - resized[0]) / 2, (IMAGE_SIZE - resized[1]) / 2
    # The 0.1 offsets put an odd padding pixel on the right or bottom, as Ultralytics does.
    return gain, resized, (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))


def _letterbox(image: np.ndarray) -> np.ndarray:
    """Scale an RGB image to fit IMAGE_SIZE, up or down, and pad it to a centered square, as calibration.py does."""
    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = _letterbox_geometry(width, height)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)

    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def _image_points(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Map x, y points from the letterboxed input onto the original image and clip them to it, as Ultralytics does."""
    gain, _, (left, top, _, _) = _letterbox_geometry(width, height)
    return ((np.asarray(points, dtype=np.float64) - [left, top]) / gain).clip(0, [width, height])


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def _top(values: np.ndarray, count: int) -> np.ndarray:
    """Indices of the count largest values, largest first, ties in index order, like a stable descending sort."""
    chosen = np.arange(len(values))
    if len(values) > count:
        cutoff = np.partition(values, len(values) - count)[len(values) - count]
        above = np.flatnonzero(values > cutoff)
        chosen = np.sort(np.concatenate([above, np.flatnonzero(values == cutoff)[: count - len(above)]]))

    return chosen[np.argsort(-values[chosen], kind="stable")]


def _owned(values: np.ndarray) -> np.ndarray:
    array = np.array(values, dtype=np.float64, order="C", copy=True)
    array.setflags(write=False)
    return array


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    try:
        model = Yolo26xPose(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    image = _read_rgb(args.input)

    with model:
        people = model.infer(image)

    shown = people.scores >= DISPLAY_SCORE
    for box, score, keypoints in zip(people.boxes[shown], people.scores[shown], people.keypoints[shown], strict=True):
        x1, y1, x2, y2 = box
        points = " ".join(f"{x:.1f},{y:.1f},{visibility:.2f}" for x, y, visibility in keypoints)
        print(f"score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] keypoints={points}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
