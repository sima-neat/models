"""Track prompted objects through a video with EdgeTAM on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class Edgetam:
    """Four-component EdgeTAM tracker. Use track() for a whole video, or new_state() and infer() frame by frame."""

    COMPONENTS = ("image_encoder", "memory_attention", "mask_decoder", "memory_encoder")
    # surgery.py's interfaces, channels last as the MPKs take and return them.
    IMAGE_SIZE = 1024
    MASKS, MASK_SIZE = 4, 256
    HIDDEN, MEMORY_DIM = 256, 64
    MEMORY_TOKENS, MEMORY_SLOTS, OBJECT_POINTERS = 512, 7, 16
    PROMPT_POINTS = 3
    POINT_TYPES = ("padding", "background", "foreground", "box_top_left", "box_bottom_right")
    # The mask logits of a frame where the object score says the object is absent.
    NO_OBJECT_LOGIT = -1024.0
    # transformers' dynamic multimask: a box keeps its single mask when the mask's stability at +-0.05 is at least 0.98.
    STABILITY_DELTA = 0.05
    STABILITY_THRESHOLD = 0.98
    # One thread per CPU core turns its share of an upsampled mask's rows into probabilities.
    CPU_CORES = 4
    TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720):
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value!r}")

        mpks = self._find_mpks(Path(model_package_dir))
        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        image = pyneat.ModelOptions()
        image.preprocess.kind = pyneat.InputKind.Image
        image.preprocess.input_max_width = max_frame_width
        image.preprocess.input_max_height = max_frame_height
        image.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        image.preprocess.resize.enable = pyneat.AutoFlag.On
        image.preprocess.preset = pyneat.NormalizePreset.ImageNet
        # The EV74 output stage writes memory the other components' input stages read, so the embeddings and
        # features pass on without a copy.
        image.processcvu.post_run_target = "EV74"

        # The other components take features, memories and prompts, which Neat only converts.
        features = self._tensor_options()
        # The decoder's CPU input stage reads the memory attention's output where its CPU output stage wrote it.
        decoder = self._tensor_options()
        decoder.processcvu.pre_run_target = "A65"

        self.image_encoder = pyneat.Model(str(mpks["image_encoder"]), image)
        self.memory_attention = pyneat.Model(str(mpks["memory_attention"]), features)
        self.mask_decoder = pyneat.Model(str(mpks["mask_decoder"]), decoder)
        self.memory_encoder = pyneat.Model(str(mpks["memory_encoder"]), self._tensor_options())

        self._runners: dict[str, Any] = {}
        self._mask_threads: ThreadPoolExecutor | None = None

    def __enter__(self) -> Edgetam:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runners, self._runners = self._runners, {}
        threads, self._mask_threads = self._mask_threads, None
        with contextlib.ExitStack() as stack:
            for runner in runners.values():
                stack.callback(runner.close)
            if threads is not None:
                stack.callback(threads.shutdown)

    def infer(
        self,
        frame_rgb: np.ndarray,
        state: TrackingState,
        *,
        box: Iterable[float] | None = None,
        click: Iterable[float] | None = None,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Segment objects in one HWC uint8 RGB frame, updating state in place; returns float32 [N, H, W] mask logits.

        Prompt only the first frame of a new state with one of box ([x1, y1, x2, y2]), click ([x, y]), or boolean mask.
        """
        self._validate_frame(frame_rgb)
        height, width = frame_rgb.shape[:2]
        prompts = self._object_prompts(height, width, box=box, click=click, mask=mask)
        if prompts and state.objects:
            raise ValueError("prompt only the first frame of a new state")
        if not prompts and not state.objects:
            raise ValueError("prompt the first frame of a new state with a box, click or mask")

        with self._closing_on_error():
            encoded = self._run("image_encoder", [self.frame_tensor(frame_rgb)])
            if prompts:
                logits = self._start(encoded, state, prompts)
            else:
                logits = self.segment(encoded, state)
            del encoded

        if mask is not None:
            masks = np.asarray(mask, bool).reshape(-1, height, width)
            return np.where(masks, -self.NO_OBJECT_LOGIT, self.NO_OBJECT_LOGIT).astype(np.float32)
        return self.restore_masks(logits, width, height)

    def track(
        self,
        frames: Iterable[np.ndarray],
        *,
        box: Iterable[float] | None = None,
        click: Iterable[float] | None = None,
        mask: np.ndarray | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield float32 [N, H, W] mask logits per frame from a fresh state prompted on the first frame."""
        state = self.new_state()
        prompt = {"box": box, "click": click, "mask": mask}
        for frame in frames:
            yield self.infer(frame, state, **prompt)
            prompt = {}

    @staticmethod
    def new_state() -> TrackingState:
        """Create an empty tracking state for a new video; its first infer() call prompts the objects."""
        return TrackingState()

    def segment(self, encoded: list[Any], state: TrackingState) -> np.ndarray:
        """Track every started object on one frame's image_encoder outputs; returns float32 [N, 256, 256] logits."""
        if not state.objects:
            raise ValueError("prompt the first frame of a new state before tracking")
        embeddings, *high_res = encoded
        no_prompt = self._prompt_tensors([], [])
        logits, added = [], []
        with self._closing_on_error():
            for memory in state.objects:
                bank = [self._cpu_tensor(array) for array in memory.arrays()]
                (conditioned,) = self._run("memory_attention", [embeddings, *bank])
                mask, pointer = self._decode(conditioned, high_res, no_prompt, points=0)
                del conditioned
                remembered = self._run("memory_encoder", [embeddings, self._cpu_tensor(self._probabilities(mask))])
                added.append((self._memory_array(remembered), pointer))
                logits.append(mask)
        for memory, (remembered, pointer) in zip(state.objects, added, strict=True):
            memory.add(remembered, pointer)
        return np.stack(logits)

    @staticmethod
    def restore_masks(logits: np.ndarray, width: int, height: int) -> np.ndarray:
        return np.stack([cv2.resize(row, (width, height), interpolation=cv2.INTER_LINEAR) for row in logits])

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        frame_rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or 0 in frame_rgb.strides:
            frame_rgb = frame_rgb.copy(order="C")
        return pyneat.Tensor.from_numpy(
            frame_rgb,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
            memory=pyneat.TensorMemory.EV74,
        )

    @classmethod
    def prompt_arrays(cls, points: list[tuple[float, float]], types: list[str]) -> list[np.ndarray]:
        """Encode 1024x1024 (x, y) prompt points as normalized [-1, 1] coords and one-hot types."""
        coords = np.zeros((1, 1, cls.PROMPT_POINTS, 2), np.float32)
        one_hot = np.zeros((1, 1, cls.PROMPT_POINTS, len(cls.POINT_TYPES)), np.float32)
        one_hot[..., cls.POINT_TYPES.index("padding")] = 1
        for slot, (point, kind) in enumerate(zip(points, types, strict=True)):
            coords[0, 0, slot] = (np.asarray(point, np.float32) + 0.5) / cls.IMAGE_SIZE * 2 - 1
            one_hot[0, 0, slot] = np.eye(len(cls.POINT_TYPES), dtype=np.float32)[cls.POINT_TYPES.index(kind)]
        return [coords, one_hot]

    @classmethod
    def choose_mask(
        cls, masks: np.ndarray, iou_scores: np.ndarray, object_score: float, pointers: np.ndarray, *, points: int
    ) -> tuple[np.ndarray, np.ndarray]:
        best = 1 + int(np.argmax(iou_scores[1:]))
        if points <= 1:
            mask, pointer = masks[..., best], pointers[best]
        else:
            # transformers scores a mask that is empty at both thresholds as stable.
            union = (masks[..., 0] > -cls.STABILITY_DELTA).sum()
            stable = union == 0 or (masks[..., 0] > cls.STABILITY_DELTA).sum() / union >= cls.STABILITY_THRESHOLD
            mask, pointer = (masks[..., 0] if stable else masks[..., best]), pointers[0]
        if object_score <= 0:
            return np.full(mask.shape, cls.NO_OBJECT_LOGIT, np.float32), pointer.copy()
        return mask.copy(), pointer.copy()

    def _start(self, encoded: list[Any], state: TrackingState, prompts: list[_ObjectPrompt]) -> np.ndarray:
        embeddings, *high_res = encoded
        logits, started = [], []
        for prompt in prompts:
            points = self._prompt_tensors(prompt.points, prompt.types)
            mask, pointer = self._decode(embeddings, high_res, points, points=len(prompt.points))
            if prompt.memory_mask is None:
                upsampled = cv2.resize(mask, (self.IMAGE_SIZE, self.IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
                memory_mask = (upsampled > 0).astype(np.float32)
            else:
                memory_mask = prompt.memory_mask.astype(np.float32)
            # Reshape keeps the strides positive when adding the batch and channel axes.
            memory_mask = memory_mask.reshape(1, self.IMAGE_SIZE, self.IMAGE_SIZE, 1)
            remembered = self._run("memory_encoder", [embeddings, self._cpu_tensor(memory_mask)])
            started.append(_ObjectMemory(self._memory_array(remembered), pointer))
            logits.append(mask)
        state.objects.extend(started)
        return np.stack(logits)

    def _decode(
        self, embeddings: Any, high_res: list[Any], prompt: list[Any], *, points: int
    ) -> tuple[np.ndarray, np.ndarray]:
        decoded = self._run("mask_decoder", [embeddings, *high_res, *prompt])
        masks, iou_scores, object_score, pointers = (tensor.to_numpy(copy=False) for tensor in decoded)
        if masks.size != self.MASK_SIZE**2 * self.MASKS or pointers.size != self.MASKS * self.HIDDEN:
            raise ValueError(f"unexpected mask decoder outputs: masks={masks.shape}, pointers={pointers.shape}")
        if not all(np.isfinite(array).all() for array in (masks, iou_scores, object_score, pointers)):
            raise ValueError("the mask decoder returned non-finite values")
        # The chosen arrays are copies, so the decoder's output buffers return before the memory encoder runs.
        return self.choose_mask(
            masks.reshape(self.MASK_SIZE, self.MASK_SIZE, self.MASKS),
            iou_scores.reshape(self.MASKS),
            float(object_score.reshape(())),
            pointers.reshape(self.MASKS, self.HIDDEN),
            points=points,
        )

    def _probabilities(self, mask: np.ndarray) -> np.ndarray:
        # OpenCV's exp is faster than NumPy on the board and releases the GIL across row blocks.
        values = cv2.resize(mask, (self.IMAGE_SIZE, self.IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        if self._mask_threads is None:
            self._mask_threads = ThreadPoolExecutor(self.CPU_CORES)
        list(self._mask_threads.map(_to_probabilities, np.array_split(values, self.CPU_CORES)))
        return values.reshape(1, self.IMAGE_SIZE, self.IMAGE_SIZE, 1)

    def _memory_array(self, outputs: list[Any]) -> np.ndarray:
        (memory,) = outputs
        array = memory.to_numpy(copy=True).reshape(self.MEMORY_TOKENS, self.MEMORY_DIM)
        if not np.isfinite(array).all():
            raise ValueError("the memory encoder returned non-finite values")
        return array

    def _prompt_tensors(self, points: list[tuple[float, float]], types: list[str]) -> list[Any]:
        return [self._cpu_tensor(array) for array in self.prompt_arrays(points, types)]

    @contextlib.contextmanager
    def _closing_on_error(self) -> Iterator[None]:
        try:
            yield
        except BaseException:
            # Close cached runners on failure without hiding the original error.
            with contextlib.suppress(Exception):
                self.close()
            raise

    def _run(self, component: str, inputs: list[Any]) -> list[Any]:
        runner = self._runners.get(component)
        if runner is None:
            runner = self._runners[component] = getattr(self, component).build(inputs)
        outputs = runner.run(inputs, timeout_ms=self.TIMEOUT_MS)
        if not outputs:
            raise RuntimeError(f"{component} returned no tensors within {self.TIMEOUT_MS} ms")
        return outputs

    @staticmethod
    def _cpu_tensor(array: np.ndarray) -> Any:
        # Pass Unknown layout so Neat keeps the MPK's channels-last shape instead of treating 3D tensors as CHW.
        return pyneat.Tensor.from_numpy(
            np.ascontiguousarray(array, np.float32),
            copy=True,
            memory=pyneat.TensorMemory.EV74,
            layout=pyneat.TensorLayout.Unknown,
        )

    def _object_prompts(
        self, height: int, width: int, *, box: Any, click: Any, mask: np.ndarray | None
    ) -> list[_ObjectPrompt]:
        given = [name for name, value in (("box", box), ("click", click), ("mask", mask)) if value is not None]
        if len(given) > 1:
            raise ValueError(f"prompt with one of box, click or mask, got {' and '.join(given)}")
        scale = np.array([self.IMAGE_SIZE / width, self.IMAGE_SIZE / height], np.float32)

        if box is not None:
            boxes = self._rows(box, 4, "box")
            inside = (boxes[:, :2] >= 0).all() and (boxes[:, 2] <= width).all() and (boxes[:, 3] <= height).all()
            if not inside or not (boxes[:, 2:] > boxes[:, :2]).all():
                raise ValueError(f"each box needs 0 <= x1 < x2 <= {width} and 0 <= y1 < y2 <= {height}")
            return [
                _ObjectPrompt([tuple(row[:2] * scale), tuple(row[2:] * scale)], ["box_top_left", "box_bottom_right"])
                for row in boxes
            ]

        if click is not None:
            clicks = self._rows(click, 2, "click")
            if not ((clicks >= 0).all() and (clicks < [width, height]).all()):
                raise ValueError(f"each click needs 0 <= x < {width} and 0 <= y < {height}")
            return [_ObjectPrompt([tuple(row * scale)], ["foreground"]) for row in clicks]

        if mask is not None:
            masks = np.asarray(mask)
            if masks.dtype != bool or masks.shape[-2:] != (height, width) or masks.ndim not in (2, 3):
                raise ValueError(f"mask must be boolean [H, W] or [N, H, W] at the frame's {height}x{width}")
            prompts = []
            for index, object_mask in enumerate(masks.reshape(-1, height, width)):
                # Resized bilinearly and thresholded at 0.5, as EdgeTAM's video predictor takes a mask prompt.
                resized = cv2.resize(object_mask.astype(np.float32), (self.IMAGE_SIZE, self.IMAGE_SIZE))
                model_mask = resized >= 0.5
                rows, columns = np.nonzero(model_mask)
                if not len(rows):
                    raise ValueError(f"mask {index} is empty at {self.IMAGE_SIZE}x{self.IMAGE_SIZE}")
                corners = [(columns.min(), rows.min()), (columns.max() + 1, rows.max() + 1)]
                prompts.append(_ObjectPrompt(corners, ["box_top_left", "box_bottom_right"], model_mask))
            return prompts

        return []

    @staticmethod
    def _rows(value: Any, width: int, name: str) -> np.ndarray:
        rows = np.asarray(value, np.float32)
        if rows.ndim == 1:
            rows = rows[None]
        if rows.ndim != 2 or rows.shape[1] != width or not len(rows) or not np.isfinite(rows).all():
            raise ValueError(f"{name} must be {width} finite values or [N, {width}], got shape {rows.shape}")
        return rows

    def _validate_frame(self, frame_rgb: np.ndarray) -> None:
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or not frame_rgb.size:
            raise ValueError(f"expected a non-empty HWC uint8 RGB frame, got {frame_rgb.dtype} {frame_rgb.shape}")
        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"the {width}x{height} frame exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

    @staticmethod
    def _tensor_options() -> Any:
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off
        return options

    @classmethod
    def _find_mpks(cls, model_package_dir: Path) -> dict[str, Path]:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks: dict[str, Path] = {}
        for component in cls.COMPONENTS:
            matches = sorted(model_package_dir.glob(f"*_{component}_mpk.tar.gz"))
            if len(matches) != 1:
                raise ValueError(f"expected one *_{component}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            mpks[component] = matches[0]

        return mpks


@dataclass
class TrackingState:
    """One video's tracked objects, in prompt order. Edgetam creates and updates the contents."""

    objects: list[_ObjectMemory] = field(default_factory=list)


@dataclass
class _ObjectMemory:
    """The frames one object's tracker remembers: the prompted frame, then the latest frames, newest first."""

    first_memory: np.ndarray
    first_pointer: np.ndarray
    memories: deque = field(default_factory=lambda: deque(maxlen=Edgetam.MEMORY_SLOTS - 1))
    pointers: deque = field(default_factory=lambda: deque(maxlen=Edgetam.OBJECT_POINTERS - 1))

    def add(self, memory: np.ndarray, pointer: np.ndarray) -> None:
        self.memories.appendleft(memory)
        self.pointers.appendleft(pointer)

    def arrays(self) -> list[np.ndarray]:
        """The memory attention's memories, memory_mask, object_pointers and object_pointer_mask. An unused slot
        stays zero with a mask of 0."""
        slots = [self.first_memory, *self.memories]
        memories = np.zeros((1, Edgetam.MEMORY_SLOTS * Edgetam.MEMORY_TOKENS, Edgetam.MEMORY_DIM), np.float32)
        memories[0, : len(slots) * Edgetam.MEMORY_TOKENS] = np.concatenate(slots)
        used_memories = np.zeros((1, Edgetam.MEMORY_SLOTS), np.float32)
        used_memories[0, : len(slots)] = 1

        kept = [self.first_pointer, *self.pointers]
        pointers = np.zeros((1, Edgetam.OBJECT_POINTERS, Edgetam.HIDDEN), np.float32)
        pointers[0, : len(kept)] = np.stack(kept)
        used_pointers = np.zeros((1, Edgetam.OBJECT_POINTERS), np.float32)
        used_pointers[0, : len(kept)] = 1
        return [memories, used_memories, pointers, used_pointers]


@dataclass(frozen=True)
class _ObjectPrompt:
    """One object's prompt points in 1024x1024 model pixels, and the memory mask a mask prompt gives."""

    points: list[tuple[float, float]]
    types: list[str]
    memory_mask: np.ndarray | None = field(default=None, compare=False)


def _to_probabilities(logits: np.ndarray) -> None:
    np.negative(logits, out=logits)
    cv2.exp(logits, dst=logits)
    logits += 1
    np.reciprocal(logits, out=logits)


_VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def _read_frames(paths: list[Path]) -> Iterator[np.ndarray]:
    if paths[0].suffix.lower() in _VIDEO_SUFFIXES:
        video = cv2.VideoCapture(str(paths[0]))
        try:
            if not video.isOpened():
                raise SystemExit(f"could not open video: {paths[0]}")
            while (frame := video.read())[0]:
                yield cv2.cvtColor(frame[1], cv2.COLOR_BGR2RGB)
        finally:
            video.release()
        return

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise SystemExit(f"could not read image: {path}")
        yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="one video file, or frames in order")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="first-frame box")
    prompt.add_argument("--click", type=float, nargs=2, metavar=("X", "Y"), help="first-frame foreground click")
    parser.add_argument("--output", type=Path, help="directory for one PNG mask per frame")
    args = parser.parse_args(argv)

    if len(args.input) > 1 and any(path.suffix.lower() in _VIDEO_SUFFIXES for path in args.input):
        parser.error("--input takes one video file or a list of frames, not both")

    frames = _read_frames(args.input)
    first = next(frames, None)
    if first is None:
        raise SystemExit(f"no frames in {args.input[0]}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)

    # Size the image encoder's input buffer to the video's frames.
    height, width = first.shape[:2]
    prompt = {"box": args.box} if args.box else {"click": args.click}
    try:
        model = Edgetam(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        for index, logits in enumerate(model.track(itertools.chain([first], frames), **prompt)):
            mask = logits[0] > 0
            print(f"frame {index}: {int(mask.sum())} object pixels")
            if args.output and not cv2.imwrite(str(args.output / f"{index:05d}.png"), mask.astype(np.uint8) * 255):
                raise SystemExit(f"could not write {args.output / f'{index:05d}.png'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
