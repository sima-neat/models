"""Find every object a text prompt names in an image with EfficientSAM3 RepViT-M on a Modalix DevKit.

See docs/getting-started.md for environment setup, tokenizers installation, and package extraction.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tokenizers import Tokenizer

# The FP32 baseline runs the tokenizer, image preparation and decoding on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class Efficientsam3RepvitM:
    """Finds the objects a prompt names with SAM 3's text encoder and an EfficientSAM3 image model.

    Call encode_prompt() once for each prompt, then pass its embedding to infer() for each image.
    """

    IMAGE_SIZE = 1008
    MAX_SOURCE_SIDE = 4096  # restore() returns every mask at the source size.
    CONTEXT_TOKENS = 16
    VOCABULARY_SIZE = 49408
    START_OF_TEXT, END_OF_TEXT = 49406, 49407
    EMBEDDING_SIZE = 256
    QUERIES = 200
    MASK_SIZE = 192
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path, *, score_threshold: float = 0.5) -> None:
        if not 0 <= score_threshold <= 1:
            raise ValueError(f"score_threshold must be between 0 and 1, got {score_threshold!r}")

        self.score_threshold = score_threshold

        model_package_dir = Path(model_package_dir)
        archives = self._find_mpks(model_package_dir)
        self._tokenizer = self._load_tokenizer(model_package_dir / "tokenizer" / "tokenizer.json")

        # Neat's image route needs a one-input MPK, and the image model also takes the text. The CPU prepares both
        # models' inputs, and Neat only quantizes and tessellates them.
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.text_encoder = pyneat.Model(str(archives["text_encoder"]), options)
        self.image_model = pyneat.Model(str(archives["image_model"]), options)
        self._text_runner: Any | None = None
        self._image_runner: Any | None = None

    def __enter__(self) -> Efficientsam3RepvitM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runners = (self._text_runner, self._image_runner)
        self._text_runner = self._image_runner = None
        for runner in runners:
            if runner is not None:
                runner.close()

    def encode_prompt(self, prompt: str) -> PromptEmbedding:
        """Encode one noun phrase, such as "traffic light", for any number of infer() calls."""
        tokens = self.tokenize(prompt)
        tensors = [self._tensor(self.one_hot(tokens))]
        if self._text_runner is None:
            self._text_runner = self.text_encoder.build(tensors)

        (features,) = self._run(self._text_runner, tensors)

        return PromptEmbedding(prompt, self.pack(features.to_numpy(copy=True), tokens))

    def infer(self, image: np.ndarray, prompt_embedding: PromptEmbedding) -> Instances:
        """Return the objects the prompt names in an HWC uint8 RGB image, best score first."""
        tensors = self.image_inputs(image, prompt_embedding)
        if self._image_runner is None:
            self._image_runner = self.image_model.build(tensors)

        detections, mask_logits = self.read_outputs(self._run(self._image_runner, tensors))
        scores = detections[:, 4]
        kept = np.argsort(-scores, kind="stable")[: np.count_nonzero(scores >= self.score_threshold)]

        return self.restore(detections[kept], mask_logits[kept], image.shape[1], image.shape[0])

    def text_inputs(self, prompt: str) -> list[Any]:
        """Return the text encoder's input tensor for one prompt."""
        return [self._tensor(self.one_hot(self.tokenize(prompt)))]

    def image_inputs(self, image: np.ndarray, prompt_embedding: PromptEmbedding) -> list[Any]:
        """Return the image model's input tensors, the pixels and then the prompt."""
        return [self.pixel_tensor(image), self.prompt_tensor(prompt_embedding)]

    def pixel_tensor(self, image: np.ndarray) -> Any:
        return self._tensor(self.prepare_image(image))

    def prompt_tensor(self, prompt_embedding: PromptEmbedding) -> Any:
        return self._tensor(prompt_embedding.text)

    def tokenize(self, prompt: str) -> list[int]:
        """Return CLIP's token IDs with the start and end tokens, without padding."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("the prompt must be a nonempty string")

        tokens = self._tokenizer.encode(prompt).ids
        if len(tokens) > self.CONTEXT_TOKENS:
            raise ValueError(f"prompt {prompt!r} has {len(tokens)} tokens, more than {self.CONTEXT_TOKENS}")

        return tokens

    @classmethod
    def one_hot(cls, tokens: Sequence[int]) -> np.ndarray:
        """Return float32 [1, 16, 49408] with one row per token and zero rows for padding."""
        value = np.zeros((1, cls.CONTEXT_TOKENS, cls.VOCABULARY_SIZE), np.float32)
        value[0, np.arange(len(tokens)), tokens] = 1

        return value

    @classmethod
    def pack(cls, features: np.ndarray, tokens: Sequence[int]) -> np.ndarray:
        """Return the image model's float32 [1, 17, 256] text: 16 feature rows, then a row that marks the tokens."""
        features = np.asarray(features, np.float32).reshape(cls.CONTEXT_TOKENS, cls.EMBEDDING_SIZE)
        if not np.isfinite(features).all():
            raise RuntimeError("the text encoder returned non-finite features")

        text = np.zeros((1, cls.CONTEXT_TOKENS + 1, cls.EMBEDDING_SIZE), np.float32)
        text[0, : cls.CONTEXT_TOKENS] = features
        text[0, cls.CONTEXT_TOKENS, : len(tokens)] = 1

        return text

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        """Stretch an HWC uint8 RGB image to float32 [1008, 1008, 3] with values from -1 to 1."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")
        height, width = image.shape[:2]
        if max(width, height) > cls.MAX_SOURCE_SIDE:
            raise ValueError(f"image {width}x{height} exceeds {cls.MAX_SOURCE_SIDE} pixels on a side")

        resized = cv2.resize(image, (cls.IMAGE_SIZE, cls.IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

        return resized.astype(np.float32) / np.float32(127.5) - np.float32(1)

    @classmethod
    def read_outputs(cls, outputs: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return detections [200, 6] and a view of the mask logits [200, 192, 192] that lives as long as outputs.

        Each detection row holds x1, y1, x2, y2 in input pixels, the score and a zero.
        """
        detections, mask_logits = outputs
        detections = detections.to_numpy(copy=True).reshape(cls.QUERIES, 6)
        if not np.isfinite(detections).all():
            raise RuntimeError("the image model returned non-finite detections")

        # The MPK returns the masks channels-last, one channel per query.
        mask_logits = mask_logits.to_numpy(copy=False).reshape(cls.MASK_SIZE, cls.MASK_SIZE, cls.QUERIES)

        return detections, np.moveaxis(mask_logits, -1, 0)

    @classmethod
    def restore(cls, detections: np.ndarray, mask_logits: np.ndarray, width: int, height: int) -> Instances:
        """Map detection rows [N, 6] and their mask logits [N, 192, 192] onto a width x height image."""
        if not np.isfinite(mask_logits).all():
            raise RuntimeError("the image model returned non-finite mask logits")

        boxes = detections[:, :4] * (np.array([width, height, width, height], np.float32) / cls.IMAGE_SIZE)
        masks = np.zeros((len(mask_logits), height, width), bool)
        for mask, logits in zip(masks, mask_logits, strict=True):
            resized = cv2.resize(np.ascontiguousarray(logits), (width, height), interpolation=cv2.INTER_LINEAR)
            np.greater(resized, 0, out=mask)

        return Instances(boxes, detections[:, 4].copy(), masks)

    def _run(self, runner: Any, tensors: list[Any]) -> list[Any]:
        try:
            return runner.run(tensors, timeout_ms=self.INFERENCE_TIMEOUT_MS)
        except BaseException:
            # A runner that failed or timed out may still hold the request, so the next call builds a fresh one.
            self.close()
            raise

    @staticmethod
    def _tensor(value: np.ndarray) -> Any:
        # from_numpy reads a leading 1 as a channel axis unless the layout is named.
        return pyneat.Tensor.from_numpy(np.ascontiguousarray(value), copy=True, layout=pyneat.TensorLayout.HWC)

    @staticmethod
    def _find_mpks(model_package_dir: Path) -> dict[str, Path]:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        archives = {}
        for role in ("text_encoder", "image_model"):
            matches = [path for path in sorted(model_package_dir.glob(f"*_{role}_mpk.tar.gz")) if path.is_file()]
            if len(matches) != 1:
                raise ValueError(f"expected one *_{role}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            archives[role] = matches[0]

        return archives

    @classmethod
    def _load_tokenizer(cls, path: Path) -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"missing CLIP tokenizer: {path}")

        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        if tokenizer.encode("").ids != [cls.START_OF_TEXT, cls.END_OF_TEXT]:
            raise ValueError(f"{path} does not add CLIP's start and end tokens")

        return tokenizer


@dataclass(frozen=True, eq=False)
class PromptEmbedding:
    """One encoded prompt: its text and the image model's float32 [1, 17, 256] text input."""

    prompt: str
    text: np.ndarray


@dataclass(frozen=True, eq=False)
class Instances:
    """N objects in source-image pixels: boxes [N, 4] as x1, y1, x2, y2, scores [N] and bool masks [N, H, W]."""

    boxes: np.ndarray
    scores: np.ndarray
    masks: np.ndarray


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--prompt", required=True, help='what to find, such as "traffic light"')
    parser.add_argument("--input", type=Path, required=True, help="image to find the objects in")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        parser.error(f"could not read image: {args.input}")

    try:
        model = Efficientsam3RepvitM(args.model_package_dir)
        model.tokenize(args.prompt)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        prompt_embedding = model.encode_prompt(args.prompt)
        instances = model.infer(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), prompt_embedding)

    for (x1, y1, x2, y2), score, mask in zip(instances.boxes, instances.scores, instances.masks, strict=True):
        print(f"score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] mask_pixels={np.count_nonzero(mask)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
