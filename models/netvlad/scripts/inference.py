"""Extract a 4,096-value place descriptor from one image with NetVLAD on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into netvlad/. Then run

    python inference.py --model-package-dir netvlad --input frame.jpg

The command prints the descriptor shape and L2 norm.
"""

# Copied from models/yolo26n/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class Netvlad:
    """Extracts a 4,096-value NetVLAD place descriptor on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model with Neat stretch preprocessing and ImageNet normalization.
        max_frame_width: Widest RGB frame accepted without recreating the model.
        max_frame_height: Tallest RGB frame accepted without recreating the model.
    """

    FRAME_WIDTH, FRAME_HEIGHT = 1280, 720
    DESCRIPTOR_SIZE = 4096  # same as surgery.DESCRIPTOR_DIM

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = FRAME_WIDTH,
        max_frame_height: int = FRAME_HEIGHT,
    ) -> None:
        """Loads the model package and configures Neat stretch preprocessing and ImageNet normalization.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame, in pixels, that infer() accepts.
            max_frame_height: Tallest RGB frame, in pixels, that infer() accepts.
        """
        self._validate_dimensions(max_frame_width=max_frame_width, max_frame_height=max_frame_height)
        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Netvlad:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Runs one synchronous descriptor extraction pass on an RGB frame.

        Args:
            frame_rgb: HWC uint8 RGB image fitting within max_frame_width x max_frame_height.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [4096] holding the unit-length place descriptor.
        """
        tensor = self.frame_tensor(frame_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.descriptor(outputs)

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        """Copy an HWC uint8 RGB frame into the tensor that inference and the benchmark both take."""
        frame = np.asarray(frame_rgb)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
            raise ValueError(f"expected a non-empty HWC uint8 RGB frame, got shape {frame.shape}")

        if frame.dtype != np.uint8:
            raise ValueError(f"expected a uint8 RGB frame, got dtype {frame.dtype}")

        height, width = frame.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame size {width}x{height} exceeds configured capacity "
                f"{self.max_frame_width}x{self.max_frame_height}"
            )

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame.flags.writeable or frame.strides != (width * 3, 3, 1):
            frame = frame.copy(order="C")
        return pyneat.Tensor.from_numpy(
            frame,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
        )

    @classmethod
    def descriptor(cls, outputs: list[Any]) -> np.ndarray:
        """Read NetVLAD's descriptor tensor into an owned float32 [4096] array."""
        if len(outputs) != 1:
            raise RuntimeError(f"NetVLAD expected one descriptor tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.dtype != np.float32 or raw.shape not in ((cls.DESCRIPTOR_SIZE,), (1, cls.DESCRIPTOR_SIZE)):
            raise RuntimeError(f"expected float32 [{cls.DESCRIPTOR_SIZE}] descriptor, got {raw.dtype} {raw.shape}")

        vector = np.ascontiguousarray(raw.reshape(cls.DESCRIPTOR_SIZE))
        if not np.isfinite(vector).all() or not vector.any():
            raise RuntimeError("NetVLAD returned an invalid descriptor")

        return vector

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single NetVLAD archive in the extracted package."""
        model_id = "netvlad"
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1 or not mpks[0].match(f"{model_id}_?*_mpk.tar.gz") or not mpks[0].is_file():
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(
                f"expected one {model_id} model MPK named {model_id}_<build>_mpk.tar.gz "
                f"in {model_package_dir}, found {found}"
            )

        return mpks[0]

    @staticmethod
    def _validate_dimensions(**dimensions: int) -> None:
        for name, value in dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")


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

    image = _read_rgb(args.input)
    height, width = image.shape[:2]

    try:
        extractor = Netvlad(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with extractor:
        vector = extractor.infer(image)
        norm = float(np.linalg.norm(vector))
        print(f"descriptor={tuple(vector.shape)} norm={norm:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
