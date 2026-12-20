"""Segment one image into 150 ADE20K classes with SegFormer-B0 on a DevKit.

Activate the PyNeat environment, unzip the model package into segformer/, and run this command with an image named
frame.jpg.

    python inference.py --model-package-dir segformer --input frame.jpg --output masks

The command saves masks/frame.jpg.png, a 1280x720 map of class indices 0 to 149, and prints its path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class SegformerB0Ade512:
    """Runs SegFormer-B0 semantic segmentation on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model with Neat stretch preprocessing, ImageNet normalization, and native
            semantic segmentation decoding.
        max_frame_width: Maximum input frame width accepted without recreating the model.
        max_frame_height: Maximum input frame height accepted without recreating the model.
        output_width: Width in pixels of each returned class-index map.
        output_height: Height in pixels of each returned class-index map.
    """

    FRAME_WIDTH, FRAME_HEIGHT = 1280, 720
    NUM_CLASSES = 150

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = FRAME_WIDTH,
        max_frame_height: int = FRAME_HEIGHT,
        # The class map covers a 720p frame unless the caller asks for another size.
        output_width: int = FRAME_WIDTH,
        output_height: int = FRAME_HEIGHT,
    ) -> None:
        """Loads the model package and configures Neat preprocessing and class-map decode.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame, in pixels, that infer() accepts.
            max_frame_height: Tallest RGB frame, in pixels, that infer() accepts.
            output_width: Width in pixels of each returned class map, independent of the frame size.
            output_height: Height in pixels of each returned class map, independent of the frame size.
        """
        self._validate_dimensions(
            max_frame_width=max_frame_width,
            max_frame_height=max_frame_height,
            output_width=output_width,
            output_height=output_height,
        )
        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height
        self.output_width = output_width
        self.output_height = output_height

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        options.semantic_segmentation.enable = True
        options.semantic_segmentation.output_width = output_width
        options.semantic_segmentation.output_height = output_height

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> SegformerB0Ade512:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Runs one synchronous semantic segmentation pass on an RGB frame.

        Args:
            frame_rgb: HWC uint8 RGB image fitting within max_frame_width x max_frame_height.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned uint8 array of shape [output_height, output_width] holding ADE20K class indices 0 to 149.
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

        return self.class_map(outputs)

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        """Copy an HWC uint8 RGB frame to EV74 memory so the caller's array is independent of the tensor."""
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
            memory=pyneat.TensorMemory.EV74,
        )

    def class_map(self, outputs: list[Any]) -> np.ndarray:
        """Read Neat's native semantic segmentation map into an owned uint8 [output_height, output_width] array."""
        if len(outputs) != 1:
            raise RuntimeError(f"SegFormer-B0 expected one segmentation tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        height, width = self.output_height, self.output_width
        # The tensor may include singleton batch or channel axes. Keep singleton image dimensions.
        layouts = ((height, width), (1, height, width), (height, width, 1), (1, height, width, 1))
        if raw.dtype != np.uint8 or raw.shape not in layouts:
            raise RuntimeError(f"expected uint8 [{height}, {width}] class map, got {raw.dtype} {raw.shape}")

        highest = int(raw.max())
        if highest >= self.NUM_CLASSES:
            raise RuntimeError(f"SegFormer-B0 returned class index {highest}, expected 0 to {self.NUM_CLASSES - 1}")

        return np.ascontiguousarray(raw.reshape(height, width))

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        model_id = "segformer_b0_ade_512"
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

    @staticmethod
    def _validate_dimensions(**dimensions: int) -> None:
        """Check each positive integer dimension given by name."""
        for name, value in dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="path to one input image")
    parser.add_argument("--output", type=Path, required=True, help="directory for the lossless class-index PNG mask")
    args = parser.parse_args(argv)

    try:
        SegformerB0Ade512._find_mpk(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.input.is_dir():
        parser.error(f"expected one image file, got directory: {args.input}")

    if args.output.exists() and not args.output.is_dir():
        parser.error(f"output path is not a directory: {args.output}")

    return args


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _save_mask(class_map: np.ndarray, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), class_map):
        raise RuntimeError(f"could not write class map: {destination}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    frame = _read_rgb(args.input)
    height, width = frame.shape[:2]

    # Keep the source filename including its suffix so different input formats with the same stem never collide.
    destination = args.output / f"{args.input.name}.png"

    with SegformerB0Ade512(args.model_package_dir, max_frame_width=width, max_frame_height=height) as segmenter:
        class_map = segmenter.infer(frame)

        _save_mask(class_map, destination)
        print(destination)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
