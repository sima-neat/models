"""Segment the object a box or clicked points mark in an image with EfficientSAM ViT-T on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class EfficientsamVitT:
    """EfficientSAM ViT-T's image encoder and prompt decoder. infer() returns the mask one prompt marks in a frame."""

    COMPONENTS = ("image_encoder", "prompt_decoder")
    # surgery.py's interface, channels last as the MPKs take and return it.
    IMAGE_SIZE = 1024
    MASKS, MASK_SIZE = 3, 256
    MAX_POINTS = 6
    # Point types in the one-hot order of the prompt decoder's points rows.
    POINT_TYPES = ("padding", "negative", "positive", "box_top_left", "box_bottom_right")
    # A points row: x, y, the one-hot point type and a 0, so the 6 rows fill whole 16-byte MLA words.
    POINT_COLUMNS = 8

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
    ) -> None:
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value!r}")

        encoder, decoder = self._find_mpks(Path(model_package_dir))
        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        # Neat stretches the frame to 1024x1024 and scales it to [0, 1]. The encoder subtracts ImageNet's mean and
        # divides by its std itself.
        image = pyneat.ModelOptions()
        image.preprocess.kind = pyneat.InputKind.Image
        image.preprocess.input_max_width = max_frame_width
        image.preprocess.input_max_height = max_frame_height
        image.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        image.preprocess.resize.enable = pyneat.AutoFlag.On
        image.preprocess.normalize.has_explicit_stats = True  # pixels / 255

        # The decoder takes the embedding and the prompt's points, which Neat only converts.
        tensors = pyneat.ModelOptions()
        tensors.preprocess.kind = pyneat.InputKind.Tensor
        tensors.preprocess.resize.enable = pyneat.AutoFlag.Off
        tensors.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        tensors.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.image_encoder = pyneat.Model(str(encoder), image)
        self.prompt_decoder = pyneat.Model(str(decoder), tensors)

        self._encoder_runner: Any | None = None
        self._decoder_runner: Any | None = None

    def __enter__(self) -> EfficientsamVitT:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        decoder, encoder = self._decoder_runner, self._encoder_runner
        self._decoder_runner = self._encoder_runner = None

        try:
            if decoder is not None:
                decoder.close()
        finally:
            if encoder is not None:
                encoder.close()

    def infer(
        self,
        frame_rgb: np.ndarray,
        points: list[tuple[float, float]],
        types: list[str],
        *,
        timeout_ms: int = 120_000,
    ) -> np.ndarray:
        """Segment the object that up to 6 (x, y) frame-pixel points of the given POINT_TYPES mark in an HWC uint8 RGB
        frame, returning a boolean [H, W] mask. A box is its top-left and bottom-right corners."""
        tensor = self.frame_tensor(frame_rgb)
        # Neat sizes its preprocessing buffers to the frame capacity set in the constructor.
        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )
        prompt = self.prompt_array(points, types, (height, width))

        try:
            if self._encoder_runner is None:
                self._encoder_runner = self.image_encoder.build([tensor])

            encoded = self._encoder_runner.run([tensor], timeout_ms=timeout_ms)

            decoder_inputs = self.decoder_inputs(encoded, prompt)
            if self._decoder_runner is None:
                self._decoder_runner = self.prompt_decoder.build(decoder_inputs)

            decoded = self._decoder_runner.run(decoder_inputs, timeout_ms=timeout_ms)

            return self.mask(decoded, width, height)
        except BaseException:
            # A failed run can leave a runner unusable, so the next call builds both again.
            self.close()
            raise

    @classmethod
    def prompt_array(cls, points: list[tuple[float, float]], types: list[str], size: tuple[int, int]) -> np.ndarray:
        """The prompt decoder's points [1, 6, 8] for points in the pixels of a (height, width) image.

        A point (x, y) becomes ((x * 1024 / width + 0.5) / 1024, (y * 1024 / height + 0.5) / 1024), then its one-hot
        type and a 0. Unused rows are padding at -0.5 / 1024, as EfficientSAM pads its prompts. This is
        calibration.prompt_inputs, without the Pillow import inference.py cannot load.
        """
        if not 0 < len(points) == len(types) <= cls.MAX_POINTS:
            raise ValueError(f"a prompt has 1 to {cls.MAX_POINTS} points, each with a type")

        height, width = size
        rows = np.zeros((1, cls.MAX_POINTS, cls.POINT_COLUMNS), np.float32)
        rows[0, :, :2] = -0.5 / cls.IMAGE_SIZE
        rows[0, :, 2] = 1.0
        for row, ((x, y), kind) in enumerate(zip(points, types, strict=True)):
            rows[0, row, :2] = (
                (x * cls.IMAGE_SIZE / width + 0.5) / cls.IMAGE_SIZE,
                (y * cls.IMAGE_SIZE / height + 0.5) / cls.IMAGE_SIZE,
            )
            rows[0, row, 2] = 0.0
            rows[0, row, 2 + cls.POINT_TYPES.index(kind)] = 1.0

        return rows

    @staticmethod
    def decoder_inputs(encoded: list[Any], prompt: np.ndarray) -> list[Any]:
        """The prompt decoder's inputs: the encoder's embedding and the prompt's points, both in EV74 memory."""
        if len(encoded) != 1:
            raise RuntimeError(f"the image encoder returned {len(encoded)} outputs, expected 1")

        # The decoder's EV74 input stage cannot read the encoder's output memory, so the embedding is copied.
        (embeddings,) = encoded
        # Neat sizes the points input as height 1, width 6 and depth 8. Untagged, a 3-D tensor counts as CHW.
        points = pyneat.Tensor.from_numpy(
            prompt, copy=True, memory=pyneat.TensorMemory.EV74, layout=pyneat.TensorLayout.HWC
        )

        return [embeddings.cvu(), points]

    def mask(self, decoded: list[Any], width: int, height: int) -> np.ndarray:
        """The mask with the highest predicted IoU, upsampled bilinearly to the frame and kept where its logit is
        above 0."""
        arrays = [output.to_numpy(copy=False) for output in decoded]
        # Neat returns low_res_masks as 1x256x256x3: height, width, and a channel per candidate mask.
        shape = (self.MASK_SIZE, self.MASK_SIZE, self.MASKS)
        masks = [array for array in arrays if array.shape[-3:] == shape]
        scores = [array for array in arrays if array.size == self.MASKS]
        if len(masks) != 1 or len(scores) != 1:
            raise RuntimeError(f"unexpected prompt decoder outputs: {[array.shape for array in arrays]}")

        masks = masks[0].reshape(shape)
        scores = scores[0].reshape(self.MASKS)
        if not (np.isfinite(masks).all() and np.isfinite(scores).all()):
            raise ValueError("the prompt decoder returned non-finite values")

        best = np.ascontiguousarray(masks[:, :, int(np.argmax(scores))])

        return cv2.resize(best, (width, height), interpolation=cv2.INTER_LINEAR) > 0

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        # A cast would turn a float frame scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {frame_rgb.dtype} {list(frame_rgb.shape)}")

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (frame_rgb.shape[1] * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(
            frame_rgb,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
            memory=pyneat.TensorMemory.EV74,
        )

    @classmethod
    def _find_mpks(cls, model_package_dir: Path) -> tuple[Path, Path]:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks: list[Path] = []
        for component in cls.COMPONENTS:
            matches = [path for path in sorted(model_package_dir.glob(f"*_{component}_mpk.tar.gz")) if path.is_file()]
            if len(matches) != 1:
                raise ValueError(f"expected one *_{component}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            mpks.append(matches[0])

        return mpks[0], mpks[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to segment")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="box around the object")
    prompt.add_argument("--click", type=float, nargs=2, metavar=("X", "Y"), help="a point on the object")
    parser.add_argument("--output", type=Path, help="PNG file for the mask")
    args = parser.parse_args(argv)

    if args.box:
        x1, y1, x2, y2 = args.box
        points, types = [(x1, y1), (x2, y2)], ["box_top_left", "box_bottom_right"]
    else:
        points, types = [tuple(args.click)], ["positive"]

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Size the image encoder's input buffer to this image.
    height, width = frame.shape[:2]

    try:
        model = EfficientsamVitT(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        mask = model.infer(frame, points, types)

    print(f"mask: {int(mask.sum())} of {mask.size} pixels")
    if args.output and not cv2.imwrite(str(args.output), mask.astype(np.uint8) * 255):
        raise SystemExit(f"could not write {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
