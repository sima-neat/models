"""Score one image against text prompts with SigLIP 2 ViT-B/16 on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from tokenizers import Tokenizer

# The FP32 baseline runs the tokenizer and image preparation on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class Siglip2VitB16:
    """Embeds RGB images and text prompts in SigLIP 2 ViT-B/16's shared space and compares them.

    Call encode_text() once for the prompts, then pass the embeddings to infer() for each image, or call
    encode_image() and similarity() directly.
    """

    # Big Vision's ImageNet evaluation, get_disclf(224): bilinear resize to 256x256, a centered 224x224 crop, then
    # values from -1 to 1.
    RESIZE_SIZE = 256
    IMAGE_SIZE = 224
    MEAN = (0.5, 0.5, 0.5)
    STD = (0.5, 0.5, 0.5)

    CONTEXT_TOKENS = 64
    EMBEDDING_SIZE = 768
    VOCABULARY_SIZE = 256_000
    PAD_ID = 0
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path) -> None:
        model_package_dir = Path(model_package_dir)
        archives = self._find_mpks(model_package_dir)
        text_assets = model_package_dir / "text_encoder"
        self._tokenizer = self._load_tokenizer(text_assets / "tokenizer.json")
        self._token_table = self._load_token_table(text_assets / "token_embeddings.npy")

        image_options = pyneat.ModelOptions()
        image_options.preprocess.kind = pyneat.InputKind.Image
        image_options.preprocess.input_max_width = self.IMAGE_SIZE
        image_options.preprocess.input_max_height = self.IMAGE_SIZE
        # Neat scales pixels to [0, 1] before it applies these.
        image_options.preprocess.normalize.mean = list(self.MEAN)
        image_options.preprocess.normalize.stddev = list(self.STD)
        image_options.preprocess.normalize.has_explicit_stats = True

        # The CPU looks up the token embeddings. Neat still quantizes and tessellates them.
        text_options = pyneat.ModelOptions()
        text_options.preprocess.kind = pyneat.InputKind.Tensor
        text_options.preprocess.resize.enable = pyneat.AutoFlag.Off
        text_options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        text_options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.image_encoder = pyneat.Model(str(archives["image_encoder"]), image_options)
        self.text_encoder = pyneat.Model(str(archives["text_encoder"]), text_options)
        self._image_runner: Any | None = None
        self._text_runner: Any | None = None

    def __enter__(self) -> Siglip2VitB16:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runners = (self._image_runner, self._text_runner)
        self._image_runner = self._text_runner = None
        for runner in runners:
            if runner is not None:
                runner.close()

    def infer(self, image: np.ndarray, text_embeddings: np.ndarray) -> np.ndarray:
        """Return float32 [N] cosine similarities in [-1, 1] for an HWC uint8 RGB image and [N, 768] unit texts."""
        image_embedding = self.encode_image(image)

        return self.similarity(image_embedding, text_embeddings)

    def encode_text(self, prompts: Sequence[str]) -> np.ndarray:
        """Return owned float32 [len(prompts), 768] unit embeddings in prompt order (lowercased, truncated to 64)."""
        prompts = self._validate_prompts(prompts)

        embeddings = np.empty((len(prompts), self.EMBEDDING_SIZE), np.float32)
        for index, prompt in enumerate(prompts):
            tensors = self._text_tensors(self._token_ids(prompt))
            if self._text_runner is None:
                self._text_runner = self.text_encoder.build(tensors)

            try:
                outputs = self._text_runner.run(tensors, timeout_ms=self.INFERENCE_TIMEOUT_MS)
            except BaseException:
                # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
                self.close()
                raise

            # The compiled text encoder pools the final token itself.
            embeddings[index] = self._normalized(self._output(outputs, "text encoder"), "text encoder")

        return embeddings

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        """Return an owned float32 [768] unit-length embedding for an HWC uint8 RGB image."""
        tensors = self.image_inputs(image)
        if self._image_runner is None:
            self._image_runner = self.image_encoder.build(tensors)

        try:
            outputs = self._image_runner.run(tensors, timeout_ms=self.INFERENCE_TIMEOUT_MS)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self._normalized(self._output(outputs, "image encoder"), "image encoder")

    @classmethod
    def similarity(cls, image_embedding: np.ndarray, text_embeddings: np.ndarray) -> np.ndarray:
        """Return float32 [N] cosine similarities in [-1, 1] between a [768] image and [N, 768] unit texts."""
        image_embedding = np.asarray(image_embedding, np.float32)
        text_embeddings = np.asarray(text_embeddings, np.float32)
        if image_embedding.shape != (cls.EMBEDDING_SIZE,):
            raise ValueError(f"expected image_embedding of shape ({cls.EMBEDDING_SIZE},), got {image_embedding.shape}")

        if text_embeddings.ndim != 2 or not len(text_embeddings) or text_embeddings.shape[1] != cls.EMBEDDING_SIZE:
            raise ValueError(
                f"expected text_embeddings of shape (N, {cls.EMBEDDING_SIZE}), got {text_embeddings.shape}"
            )

        return text_embeddings @ image_embedding

    def text_inputs(self, prompt: str) -> list[Any]:
        (prompt,) = self._validate_prompts([prompt])

        return self._text_tensors(self._token_ids(prompt))

    @classmethod
    def image_inputs(cls, image: np.ndarray) -> list[Any]:
        cropped = cls.prepare_image(image)

        return [pyneat.Tensor.from_numpy(cropped, copy=True, image_format=pyneat.PixelFormat.RGB)]

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        # TensorFlow's resize samples at half-pixel centers without antialiasing and casts back to uint8.
        # Pillow's bilinear filter antialiases when it shrinks, so the resize runs in NumPy.
        pixels = image.astype(np.float32)
        y, x = [
            np.maximum((np.arange(cls.RESIZE_SIZE, dtype=np.float32) + 0.5) * (length / cls.RESIZE_SIZE) - 0.5, 0)
            for length in pixels.shape[:2]
        ]
        y0, x0 = y.astype(np.int32), x.astype(np.int32)
        y1, x1 = np.minimum(y0 + 1, pixels.shape[0] - 1), np.minimum(x0 + 1, pixels.shape[1] - 1)
        dx, dy = (x - x0.astype(np.float32))[None, :, None], (y - y0.astype(np.float32))[:, None, None]

        top = pixels[y0[:, None], x0] + (pixels[y0[:, None], x1] - pixels[y0[:, None], x0]) * dx
        bottom = pixels[y1[:, None], x0] + (pixels[y1[:, None], x1] - pixels[y1[:, None], x0]) * dx
        resized = np.clip(top + (bottom - top) * dy, 0, 255).astype(np.uint8)

        margin = (cls.RESIZE_SIZE - cls.IMAGE_SIZE) // 2

        # A copy, because PyNeat takes contiguous rows.
        return resized[margin : margin + cls.IMAGE_SIZE, margin : margin + cls.IMAGE_SIZE].copy()

    @staticmethod
    def _find_mpks(model_package_dir: Path) -> dict[str, Path]:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        archives: dict[str, Path] = {}
        for role in ("image_encoder", "text_encoder"):
            matches = sorted(model_package_dir.glob(f"*_{role}_mpk.tar.gz"))
            if len(matches) != 1 or not matches[0].is_file():
                found = ", ".join(path.name for path in matches) or "none"
                raise ValueError(f"expected one *_{role}_mpk.tar.gz in {model_package_dir}, found {found}")
            archives[role] = matches[0]

        return archives

    @classmethod
    def _load_tokenizer(cls, path: Path) -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"missing SigLIP 2 tokenizer: {path}")

        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.enable_truncation(max_length=cls.CONTEXT_TOKENS)
        tokenizer.enable_padding(length=cls.CONTEXT_TOKENS, pad_id=cls.PAD_ID, pad_token="<pad>")

        return tokenizer

    @classmethod
    def _load_token_table(cls, path: Path) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"missing SigLIP 2 token embedding table: {path}")

        table = np.load(path, mmap_mode="r", allow_pickle=False)
        if table.shape != (cls.VOCABULARY_SIZE, cls.EMBEDDING_SIZE) or table.dtype != np.float32:
            raise ValueError(f"unexpected SigLIP 2 token embedding table: {table.dtype} {table.shape}")

        return table

    def _token_ids(self, prompt: str) -> np.ndarray:
        # The tokenizer keeps case, and SigLIP 2 was trained on lowercase text.
        ids = np.asarray(self._tokenizer.encode(prompt.lower()).ids, np.int64)
        if ids.shape != (self.CONTEXT_TOKENS,):
            raise ValueError(f"prompt {prompt!r}: expected {self.CONTEXT_TOKENS} token IDs, got {ids.shape}")

        return ids

    def _text_tensors(self, ids: np.ndarray) -> list[Any]:
        # Neat sizes the text input as height 1, width 64 and depth 768, so the tensor declares HWC axes.
        # Add the batch axis before lookup. Adding it afterwards gives PyNeat a zero stride.
        token_embeddings = self._token_table[ids[None, :]]

        return [
            pyneat.Tensor.from_numpy(
                token_embeddings, copy=True, memory=pyneat.TensorMemory.EV74, layout=pyneat.TensorLayout.HWC
            )
        ]

    @staticmethod
    def _output(outputs: list[Any], component: str) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"{component}: expected one output, got {len(outputs)}")

        return np.asarray(outputs[0].to_numpy(copy=True), np.float32).reshape(-1)

    @classmethod
    def _normalized(cls, values: np.ndarray, component: str) -> np.ndarray:
        if values.shape != (cls.EMBEDDING_SIZE,):
            raise RuntimeError(f"{component}: expected {cls.EMBEDDING_SIZE} embedding values, got {values.shape}")

        length = np.linalg.norm(values, axis=-1, keepdims=True)
        if not np.isfinite(values).all() or not (np.isfinite(length) & (length > 0)).all():
            raise RuntimeError(f"{component} returned an embedding without a finite, positive length")

        return values / length

    @staticmethod
    def _validate_prompts(prompts: Sequence[str]) -> tuple[str, ...]:
        if isinstance(prompts, str):
            raise ValueError("pass a list of prompts, not one string")

        prompts = tuple(prompts)
        if not prompts:
            raise ValueError("provide at least one prompt")

        if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
            raise ValueError("every prompt must be a nonempty string")

        return prompts


def _prompt_list(text: str) -> list[str]:
    try:
        prompts = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not valid JSON ({error})") from None

    if not isinstance(prompts, list) or not all(isinstance(prompt, str) for prompt in prompts):
        raise argparse.ArgumentTypeError("expected a JSON array of strings, such as '[\"a photo of a cat\"]'")

    return prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to compare with the prompts")
    parser.add_argument(
        "--prompts", type=_prompt_list, required=True, help="JSON array of prompts, e.g. '[\"a photo of a cat\"]'"
    )
    args = parser.parse_args(argv)

    if args.input.is_dir():
        parser.error(f"expected one image file, got directory: {args.input}")

    try:
        prompts = Siglip2VitB16._validate_prompts(args.prompts)
        model = Siglip2VitB16(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        try:
            with Image.open(args.input) as source:
                image = np.asarray(source.convert("RGB"))
        except (OSError, UnidentifiedImageError) as error:
            raise SystemExit(f"could not read image: {args.input} ({error})") from None

        text_embeddings = model.encode_text(prompts)
        scores = model.infer(image, text_embeddings)
        for index in np.argsort(-scores, kind="stable"):
            print(f"score={scores[index]:.4f} prompt={prompts[index]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
