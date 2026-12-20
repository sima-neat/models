"""Estimate relative depth and its confidence from one image with Depth Anything 3 Small 504x378 on a DevKit.

Activate the PyNeat environment, unzip the model package into da3/, and run this command with an image named
frame.jpg.

    python inference.py --model-package-dir da3 --input frame.jpg --output depth.npz

The command saves the 378x504 depth and confidence maps of the image's cover-resized center crop as float32 arrays
named depth and confidence, and prints the path and the depth range.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class DepthAnything3Small1view378x504:
    """Estimates single-view relative depth and confidence on a Modalix DevKit.

    The host prepares the model input as upstream's InputProcessor does: it resizes the image to cover 504x378,
    keeping its aspect ratio, crops the center 504x378 and applies ImageNet normalization. Neat quantizes the
    prepared tensor. Both maps cover that crop: with the resized (width, height) and (left, top) offset that
    cover_geometry() returns, source pixel (x, y) of a W x H image falls on grid pixel
    (x * width / W - left, y * height / H - top).

    Attributes:
        model: Configured pyneat.Model taking one [378, 504, 3] float32 ImageNet-normalized RGB tensor.
    """

    GRID_HEIGHT, GRID_WIDTH = 378, 504
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the model package and configures a tensor input that Neat only quantizes.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> DepthAnything3Small1view378x504:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> DepthPrediction:
        """Runs one synchronous depth pass on an RGB image.

        Args:
            image_rgb: HWC uint8 RGB image of any size.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned, read-only depth and confidence maps on the 378x504 grid of the image's center crop.
        """
        tensor = self.image_tensor(image_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.prediction(outputs)

    def image_tensor(self, image_rgb: np.ndarray) -> Any:
        """Cover-resize and center-crop an RGB image to 378x504, normalize it and copy it into a PyNeat tensor."""
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 1 or image.shape[1] < 1:
            raise ValueError(f"expected a non-empty HWC uint8 RGB image, got shape {image.shape}")

        if image.dtype != np.uint8:
            raise ValueError(f"expected a uint8 RGB image, got dtype {image.dtype}")

        height, width = image.shape[:2]
        scale, resized, (left, top) = self.cover_geometry(width, height)
        if resized != (width, height):
            # Upstream enlarges with cubic interpolation and shrinks with area interpolation.
            interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            image = cv2.resize(image, resized, interpolation=interpolation)

        crop = image[top : top + self.GRID_HEIGHT, left : left + self.GRID_WIDTH]
        normalized = (crop.astype(np.float32) / np.float32(255) - self.MEAN) / self.STD

        return pyneat.Tensor.from_numpy(
            np.ascontiguousarray(normalized, dtype=np.float32), copy=True, layout=pyneat.TensorLayout.HWC
        )

    def prediction(self, outputs: list[Any]) -> DepthPrediction:
        """Copy the depth and confidence outputs into owned, read-only [378, 504] maps, rejecting other sizes or
        nonfinite values."""
        if len(outputs) != 2:
            raise RuntimeError(f"Depth Anything 3 expected depth and confidence tensors, got {len(outputs)}")

        maps = []
        for name, tensor in zip(("depth", "confidence"), outputs):
            raw = tensor.to_numpy(copy=True)
            if raw.size != self.GRID_HEIGHT * self.GRID_WIDTH or not np.isfinite(raw).all():
                raise RuntimeError(
                    f"expected a finite {self.GRID_HEIGHT}x{self.GRID_WIDTH} {name} map, got {raw.dtype} {raw.shape}"
                )

            values = np.array(raw.reshape(self.GRID_HEIGHT, self.GRID_WIDTH), dtype=np.float32)
            values.flags.writeable = False
            maps.append(values)

        depth, confidence = maps
        return DepthPrediction(depth=depth, confidence=confidence)

    @classmethod
    def cover_geometry(cls, width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int]]:
        """Return the scale, the resized (width, height) and the (left, top) offset of the crop for an image of
        width x height pixels."""
        scale = max(cls.GRID_HEIGHT / height, cls.GRID_WIDTH / width)
        resized = (max(cls.GRID_WIDTH, round(width * scale)), max(cls.GRID_HEIGHT, round(height * scale)))
        return scale, resized, ((resized[0] - cls.GRID_WIDTH) // 2, (resized[1] - cls.GRID_HEIGHT) // 2)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        model_id = "depth_anything_3_small_1view_378x504"
        if not model_package_dir.is_dir():
            hint = "; unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1 or not mpks[0].match(f"{model_id}_?*_mpk.tar.gz") or not mpks[0].is_file():
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(
                f"expected one {model_id} model MPK named {model_id}_<build>_mpk.tar.gz "
                f"in {model_package_dir}, found {found}"
            )

        return mpks[0]


@dataclass(frozen=True, eq=False)
class DepthPrediction:
    """Relative depth and its confidence on the 378x504 model grid, owned and read-only.

    Attributes:
        depth: float32 [378, 504] relative depth, larger for farther points. It is not in meters: inverse depth
            matches true inverse depth only after a per-image scale and shift.
        confidence: float32 [378, 504] confidence of each depth value, larger for more confident values.
    """

    depth: np.ndarray
    confidence: np.ndarray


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
    parser.add_argument("--input", type=Path, required=True, help="path to one input image")
    parser.add_argument("--output", type=Path, required=True, help="NumPy .npz file for the depth and confidence maps")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"expected one image file, got {args.input}")

    if args.output.suffix != ".npz" or args.output.is_dir():
        parser.error(f"--output must name a .npz file, got {args.output}")

    image = _read_rgb(args.input)

    try:
        model = DepthAnything3Small1view378x504(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        prediction = model.infer(image)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, depth=prediction.depth, confidence=prediction.confidence)
        depth = prediction.depth
        print(f"{args.output}: relative depth {float(depth.min()):.3f} to {float(depth.max()):.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
