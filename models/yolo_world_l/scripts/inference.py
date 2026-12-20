"""Detect the objects you name in an image with YOLO-Worldv2-L on a DevKit.

Activate the PyNeat environment and unzip the package into yolo_world/.
Install tokenizers from this model's requirements-performance.txt as shown for YOLO-World in docs/getting-started.md.

    python inference.py --model-package-dir yolo_world --input frame.jpg --prompts '["cat", "dog"]'

Each detection lists the matching prompt, confidence score and box corners in image pixels.
"""

# Copied from models/yolo_world_s/scripts/inference.py

from __future__ import annotations

import argparse
import json
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat
from tokenizers import Tokenizer


class YoloWorldL:
    """Detects named objects using a CLIP text encoder and a YOLO-Worldv2-L detector.

    Call encode_prompts() once, then pass the embeddings to infer() for each image.

    Attributes:
        text_encoder: Configured pyneat.Model for the BF16 CLIP text encoder.
        detector: Configured pyneat.Model for the detector with native YOLOv8 BoxDecode.
        top_k: Maximum detections returned per image.
        score_threshold: Minimum confidence score kept.
        iou_threshold: NMS IoU threshold applied per class.
    """

    IMAGE_SIZE = 640
    PROMPT_SLOTS = 80
    EMBEDDING_SIZE = 512
    CONTEXT_TOKENS = 77
    END_OF_TEXT = 49407
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        top_k: int = 300,
        score_threshold: float = 0.001,
        iou_threshold: float = 0.7,
    ) -> None:
        """Checks the package and configures both components without running them.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            top_k: Maximum detections returned per image. The default keeps low-confidence detections for COCO
                precision-recall curves.
            score_threshold: Minimum confidence score kept.
            iou_threshold: Boxes of the same name overlapping a better one by more than this IoU are removed.
        """
        max_top_k = 65_536
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= max_top_k:
            raise ValueError(f"top_k must be an integer from 1 to {max_top_k}, got {top_k!r}")

        if not 0 <= score_threshold <= 1:
            raise ValueError(f"score_threshold must be between 0 and 1, got {score_threshold!r}")

        if not 0 < iou_threshold <= 1:
            raise ValueError(f"iou_threshold must be above 0 and at most 1, got {iou_threshold!r}")

        self.top_k = top_k
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold

        model_package_dir = Path(model_package_dir)
        archives = self._find_mpks(model_package_dir)
        prompt_assets = model_package_dir / "prompt_assets"
        self._tokenizer = self._load_tokenizer(prompt_assets / "tokenizer.json")
        self._token_table = self._load_token_table(prompt_assets / "token_embedding_table.npy")

        self._text_input_names = self._input_names(archives["text_encoder"])
        self._detector_input_names = self._input_names(archives["detector"])

        text_options = pyneat.ModelOptions()
        text_options.preprocess.kind = pyneat.InputKind.Tensor

        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor

        options.decode_type = pyneat.BoxDecodeType.YoloV8
        options.decode_type_option = pyneat.BoxDecodeTypeOption.GroupedByRoleProbability
        options.num_classes = self.PROMPT_SLOTS
        options.top_k = self.top_k
        options.score_threshold = self.score_threshold
        options.nms_iou_threshold = self.iou_threshold
        options.boxdecode_original_width = self.IMAGE_SIZE
        options.boxdecode_original_height = self.IMAGE_SIZE
        options.boxdecode_resize_mode = pyneat.ResizeMode.Letterbox

        self.text_encoder = pyneat.Model(str(archives["text_encoder"]), text_options)
        self.detector = pyneat.Model(str(archives["detector"]), options)
        self._text_input_specs = self.text_encoder.input_specs()
        self._detector_input_specs = self.detector.input_specs()
        self._detector_runner: Any | None = None

    def __enter__(self) -> YoloWorldL:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the detector runner and keep both configured models available for benchmarking."""
        runner, self._detector_runner = self._detector_runner, None
        if runner is not None:
            runner.close()

    def infer(
        self, image: np.ndarray, prompt_embeddings: PromptEmbeddings, *, timeout_ms: int = INFERENCE_TIMEOUT_MS
    ) -> np.ndarray:
        """Detects the prepared names in one RGB image.

        Args:
            image: HWC uint8 RGB image of any size.
            prompt_embeddings: Names prepared once by encode_prompts().
            timeout_ms: Inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [N, 6] with rows [x1, y1, x2, y2, score, class_index] in source-image
            pixels, best score first. class_index is the position of the name in prompt_embeddings.names.
        """
        prepared, geometry = self.prepare_image(image)
        tensors = self.detector_inputs(prepared, prompt_embeddings)
        if self._detector_runner is None:
            self._detector_runner = self.detector.build(tensors)

        try:
            outputs = self._detector_runner.run(tensors, timeout_ms=timeout_ms)
        except Exception:
            # A runner that failed or timed out may still hold the request, so the next call builds a fresh one.
            self.close()
            raise

        return self.detections(outputs, geometry, prompt_embeddings)

    def encode_prompts(self, names: Sequence[str]) -> PromptEmbeddings:
        """Encodes 1 to 80 names for the detector. Prepare them once, then pass the result to every image.

        Args:
            names: Distinct, nonempty names, each within CLIP's 77-token context.

        Returns:
            Read-only prompt embeddings in the order of names.
        """
        names = self._validate_names(names)
        token_ids = [self._token_ids(name) for name in names]

        vectors = np.zeros((self.PROMPT_SLOTS, self.EMBEDDING_SIZE), np.float32)
        mask = np.zeros(self.PROMPT_SLOTS, np.float32)

        runner = None
        try:
            for slot, (name, ids) in enumerate(zip(names, token_ids, strict=True)):
                tensors = self._text_tensors(ids)
                if runner is None:
                    runner = self.text_encoder.build(tensors)

                outputs = runner.run(tensors, timeout_ms=self.INFERENCE_TIMEOUT_MS)
                vectors[slot] = self._unit_vector(outputs, name)
                mask[slot] = 1
        finally:
            if runner is not None:
                runner.close()

        vectors.flags.writeable = False
        mask.flags.writeable = False

        return PromptEmbeddings(names, vectors, mask)

    def text_inputs(self, name: str) -> list[Any]:
        """Tokenize one name, look up its token vectors and mark its end-of-text token, in MPK input order."""
        return self._text_tensors(self._token_ids(name))

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
        """calibration.preprocess_image after decoding: letterbox to 640x640 with gray padding, then RGB / 255.

        Returns:
            Float32 [640, 640, 3] detector image, and the (gain, left, top, width, height) that maps its boxes back
            to the source image.
        """
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        height, width = image.shape[:2]
        gain = min(cls.IMAGE_SIZE / height, cls.IMAGE_SIZE / width)
        resized = round(width * gain), round(height * gain)

        dx = (cls.IMAGE_SIZE - resized[0]) / 2
        dy = (cls.IMAGE_SIZE - resized[1]) / 2
        left = round(dx - 0.1)
        top = round(dy - 0.1)
        right = round(dx + 0.1)
        bottom = round(dy + 0.1)

        if resized != (width, height):
            image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        return image.astype(np.float32) / np.float32(255), (gain, left, top, width, height)

    def detector_inputs(self, image: np.ndarray, prompt_embeddings: PromptEmbeddings) -> list[Any]:
        """Pair one prepared image with the prepared names, in MPK input order."""
        values = {
            "images": image[None],
            "text_embeddings": prompt_embeddings.vectors[None],
            "prompt_mask": prompt_embeddings.mask[None],
        }

        return self._owned_tensors(self._detector_input_names, self._detector_input_specs, values)

    @classmethod
    def detections(
        cls, outputs: list[Any], geometry: tuple[float, int, int, int, int], prompt_embeddings: PromptEmbeddings
    ) -> np.ndarray:
        """Read Neat's BoxDecode result, keep the used slots and map the boxes onto the source image."""
        decoded = pyneat.decode_bbox(outputs, strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one detection tensor, got {len(decoded)}")

        boxes = decoded[0].to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            raise RuntimeError(f"expected detections with shape [N, 6], got {boxes.shape}")

        if not np.isfinite(boxes).all():
            raise RuntimeError("YOLO-World returned non-finite detections")

        labels = boxes[:, 5]
        if ((labels < 0) | (labels >= cls.PROMPT_SLOTS) | (labels != np.floor(labels))).any():
            raise RuntimeError("YOLO-World returned an invalid class index")

        # A row for an unused slot names nothing the caller asked for.
        boxes = boxes[prompt_embeddings.mask[labels.astype(np.int64)] > 0]

        gain, left, top, width, height = geometry
        corners = (boxes[:, :4].astype(np.float64) - [left, top] * 2) / gain
        corners[:, 0::2] = corners[:, 0::2].clip(0, width)
        corners[:, 1::2] = corners[:, 1::2].clip(0, height)
        boxes[:, :4] = corners

        return boxes

    @staticmethod
    def _find_mpks(model_package_dir: Path) -> dict[str, Path]:
        """The text encoder and detector MPKs of one build at the package root, left compressed."""
        if model_package_dir.suffix.lower() == ".zip":
            raise ValueError(f"unzip the downloaded package and pass the directory it creates, not {model_package_dir}")

        if not model_package_dir.is_dir():
            raise NotADirectoryError(f"model package directory not found: {model_package_dir}")

        roles = ("text_encoder", "detector")
        archives: dict[str, Path] = {}
        builds = set()

        for archive in sorted(model_package_dir.glob("*_mpk.tar.gz")):
            stem = archive.name.removesuffix("_mpk.tar.gz")
            role = next((role for role in roles if stem.endswith(f"_{role}")), None)
            if role is None or not archive.is_file() or not archive.match(f"yolo_world_l_?*_{role}_mpk.tar.gz"):
                raise ValueError(f"not a yolo_world_l text_encoder or detector MPK: {archive}")

            if role in archives:
                raise ValueError(f"{role}: found both {archives[role]} and {archive}")

            archives[role] = archive
            builds.add(stem.removesuffix(f"_{role}"))

        missing = [role for role in roles if role not in archives]
        if missing:
            raise FileNotFoundError(
                f"{model_package_dir} holds no {' or '.join(missing)} MPK (*_{missing[0]}_mpk.tar.gz)"
            )

        if len(builds) > 1:
            raise ValueError(f"the MPKs in {model_package_dir} come from different builds: {sorted(builds)}")

        return archives

    @classmethod
    def _load_tokenizer(cls, path: Path) -> Any:
        """CLIP's tokenizer, right-padded with end-of-text to 77 tokens and never truncated."""
        if not path.is_file():
            raise FileNotFoundError(f"missing CLIP tokenizer: {path}")

        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.enable_padding(
            length=cls.CONTEXT_TOKENS, direction="right", pad_id=cls.END_OF_TEXT, pad_token="<|endoftext|>"
        )

        return tokenizer

    @classmethod
    def _load_token_table(cls, path: Path) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"missing CLIP token table: {path}")

        table = np.load(path, mmap_mode="r", allow_pickle=False)
        if table.shape != (cls.END_OF_TEXT + 1, cls.EMBEDDING_SIZE) or table.dtype != np.float32:
            raise ValueError(f"unexpected CLIP token table: {table.dtype} {table.shape}")

        return table

    @staticmethod
    def _input_names(archive: Path) -> list[str]:
        """The MPK's input names in the order its input specs use."""
        with tarfile.open(archive, "r:gz") as source:
            (manifest,) = [name for name in source.getnames() if name.endswith("_mpk.json")]
            return [node["name"] for node in json.load(source.extractfile(manifest))["input_nodes"]]

    def _token_ids(self, name: str) -> np.ndarray:
        """The 77 int64 token IDs of one name, or ValueError when the name does not fit CLIP's context."""
        ids = np.asarray(self._tokenizer.encode(name).ids, np.int64)
        if len(ids) != self.CONTEXT_TOKENS:
            raise ValueError(f"prompt {name!r} exceeds CLIP's {self.CONTEXT_TOKENS}-token context")

        if ids[ids.argmax()] != self.END_OF_TEXT:
            raise ValueError(f"prompt {name!r} has no CLIP end-of-text token")

        return ids

    def _text_tensors(self, ids: np.ndarray) -> list[Any]:
        # The compiled text encoder takes a 96-entry selector. Only the first 77 entries can mark end-of-text.
        selector = np.zeros((1, 1, 96, 1), np.float32)
        # The end-of-text ID is the largest in CLIP's vocabulary, so argmax finds its first position.
        selector[0, 0, ids.argmax(), 0] = 1

        values = {"token_embeddings": self._token_table[ids][None, None], "eos_selector": selector}

        return self._owned_tensors(self._text_input_names, self._text_input_specs, values)

    @classmethod
    def _unit_vector(cls, outputs: list[Any], name: str) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"expected one text embedding for {name!r}, got {len(outputs)} outputs")

        vector = np.asarray(outputs[0].to_numpy(copy=True), np.float32).reshape(cls.EMBEDDING_SIZE)
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or abs(norm - 1) > 0.02:
            raise RuntimeError(f"invalid CLIP result for {name!r}")

        return vector / norm

    @staticmethod
    def _owned_tensors(names: list[str], specs: list[Any], values: dict[str, np.ndarray]) -> list[Any]:
        if set(values) != set(names):
            raise ValueError(f"expected inputs {names}, got {list(values)}")

        tensors = []
        for name, spec in zip(names, specs, strict=True):
            value = np.asarray(values[name], np.float32)
            shape = tuple(spec.shape)
            if value.shape != shape:
                if value.shape[0] != 1 or value.shape[1:] != shape:
                    raise ValueError(f"{name}: expected {shape}, got {value.shape}")
                value = value[0]

            # A fresh C-ordered array, not a view, avoids the DMA-BUF transfer failure seen with prompt inputs.
            owned = np.array(value, order="C", copy=True)
            layout = pyneat.TensorLayout.HWC if owned.ndim in (3, 4) else pyneat.TensorLayout.Unknown
            tensors.append(pyneat.Tensor.from_numpy(owned, copy=True, layout=layout))

        return tensors

    @classmethod
    def _validate_names(cls, names: Sequence[str]) -> tuple[str, ...]:
        """Return the names as a tuple, or raise ValueError unless there are 1 to 80 distinct, nonempty names."""
        if isinstance(names, str):
            raise ValueError("pass a list of names, not one string")

        names = tuple(names)
        if not 1 <= len(names) <= cls.PROMPT_SLOTS:
            raise ValueError(f"provide 1 to {cls.PROMPT_SLOTS} names, got {len(names)}")

        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("every name must be a nonempty string")

        if len(set(names)) != len(names):
            raise ValueError("names must be distinct")

        return names


@dataclass(frozen=True, eq=False)
class PromptEmbeddings:
    """Prepared names the detector reads and never changes.

    Attributes:
        names: The names in slot order; a detection's class index is its position here.
        vectors: Read-only float32 [80, 512] unit-length CLIP vectors, zero in unused slots.
        mask: Read-only float32 [80], one for each used slot and zero after the last name.
    """

    names: tuple[str, ...]
    vectors: np.ndarray
    mask: np.ndarray


def _prompt_names(text: str) -> list[str]:
    try:
        names = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not valid JSON ({error})") from None

    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise argparse.ArgumentTypeError('expected a JSON array of strings, such as \'["person", "traffic light"]\'')

    return names


def _parse_args(argv: list[str] | None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument(
        "--prompts", type=_prompt_names, required=True, help='JSON array of 1 to 80 names, e.g. \'["person", "dog"]\''
    )
    parser.add_argument("--input", type=Path, required=True, help="image to detect the named objects in")
    args = parser.parse_args(argv)

    if args.input.is_dir():
        parser.error(f"expected one image file, got directory: {args.input}")

    try:
        args.prompts = YoloWorldL._validate_names(args.prompts)
    except ValueError as error:
        parser.error(str(error))

    return parser, args


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _print_detections(boxes: np.ndarray, names: tuple[str, ...]) -> None:
    for x1, y1, x2, y2, score, index in boxes:
        name = names[int(index)]
        print(f"class={int(index)} name={name} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")


def main(argv: list[str] | None = None) -> int:
    parser, args = _parse_args(argv)

    try:
        detector = YoloWorldL(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        # A prompt longer than CLIP's context fails here, before any image is read.
        try:
            prompt_embeddings = detector.encode_prompts(args.prompts)
        except ValueError as error:
            parser.error(str(error))

        image = _read_rgb(args.input)
        boxes = detector.infer(image, prompt_embeddings)
        _print_detections(boxes, prompt_embeddings.names)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
