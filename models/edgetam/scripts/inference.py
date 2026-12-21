"""Track objects through a video with EdgeTAM on a DevKit.

Activate the PyNeat environment and unzip the model package into edgetam/. Then mark the object on the first
frame with a box, as x1 y1 x2 y2 frame pixels, or a click, as x y, and pass the frames in order:

    python inference.py --model-package-dir edgetam --input frames/*.jpg --box 120 80 360 400 --output masks

--input also takes one video file. The script prints the object's pixel count on each frame and, with --output,
saves each frame's mask as a PNG.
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
    """Runs EdgeTAM's four components to segment prompted objects through the frames of one video.

    Use track(frames, box=...) for a whole video. To control the frames yourself, start a video with
    state = new_state(), prompt its first frame with infer(frame, state, box=...) and pass each later frame
    to infer(frame, state). Each video needs its own state. A state remembers each object's memory bank, and
    all objects of a frame share one image encoder run.

    Attributes:
        image_encoder: Encodes an RGB frame, stretched to 1024x1024 and normalized by Neat.
        memory_attention: Conditions a tracked frame's embeddings on one object's memory bank.
        mask_decoder: Predicts four candidate masks and object pointers from embeddings and prompt points.
        memory_encoder: Turns a frame's embeddings and one object's chosen mask into a memory.
    """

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
        """Configures the four components from an extracted model package.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame the image encoder accepts, in pixels.
            max_frame_height: Tallest RGB frame the image encoder accepts, in pixels.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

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
        """Closes the runners while keeping the four components configured. A later call builds them again."""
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
        """Segments every object of one video frame and adds the frame to each object's memory bank.

        Prompt the first frame of a new state with exactly one of box, click or mask; later frames take none.
        Each prompt holds one object, or one object per row.

        Args:
            frame_rgb: HWC uint8 RGB frame, no larger than the configured maximum.
            state: The video's new_state() result, updated in place.
            box: [x1, y1, x2, y2] or [N, 4] box corners in frame pixels, x2 and y2 exclusive.
            click: [x, y] or [N, 2] foreground points in frame pixels.
            mask: [H, W] or [N, H, W] boolean object masks on the frame. Each object's memory starts from its
                mask, and its object pointer from the decoder prompted with the mask's bounding box.

        Returns:
            Owned float32 mask logits of shape [N, H, W] at the frame's size, one row per object in prompt order.
            A pixel belongs to an object where its logit is above 0. A frame prompted with masks returns them as
            logits of +1024 inside and -1024 outside.

        Raises:
            ValueError: If the frame, prompt or state does not fit, or a component returns non-finite values.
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
        """Yields each frame's mask logits in order, from a fresh state prompted on the first frame.

        Takes the prompts infer() takes and yields what infer() returns, the first frame included. Stopping
        early discards the state.
        """
        state = self.new_state()
        prompt = {"box": box, "click": click, "mask": mask}
        for frame in frames:
            yield self.infer(frame, state, **prompt)
            prompt = {}

    @staticmethod
    def new_state() -> TrackingState:
        """An empty state for a new video. Its first infer() call prompts the objects."""
        return TrackingState()

    def segment(self, encoded: list[Any], state: TrackingState) -> np.ndarray:
        """Tracks every object of a started state on one frame's image encoder outputs.

        Each object's memory attention, mask decoder and memory encoder run in order, and the frame joins its
        memory bank. A pipeline that encodes frames ahead, as performance.py does, calls this on each encoded
        frame in order.

        Args:
            encoded: The image encoder's image_embeddings, high_res_features_0 and high_res_features_1.
            state: A state that infer() prompted, updated in place.

        Returns:
            Owned float32 mask logits of shape [N, 256, 256], one row per object. restore_masks() resizes them to
            the frame, as infer() does.

        A failure closes the runners and leaves the state as it was, so the next call builds fresh runners.
        """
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
        """Resize [N, 256, 256] mask logits from segment() to the frame, as [N, height, width]."""
        return np.stack([cv2.resize(row, (width, height), interpolation=cv2.INTER_LINEAR) for row in logits])

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        """Copy an RGB frame to the memory the image encoder reads."""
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
        """The mask decoder's point_coords and point_types for (x, y) in 1024x1024 model pixels.

        Coordinates are shifted to pixel centres and normalized to [-1, 1], as calibration.Prompt does. Unused
        slots are padding.
        """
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
        """An owned [256, 256] mask and its object pointer from the decoder's four, as calibration.select_mask.

        With one prompt point or none, keep the best of masks 1-3 by predicted IoU and its pointer. With a box's
        two points, keep mask 0 unless it is unstable, then the best of masks 1-3, and always pointer 0. A frame
        whose object score is not positive has no object.
        """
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
        """Decodes each prompted object on the first frame and starts its memory bank."""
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
        """Runs the mask decoder and returns the chosen owned mask logits and object pointer."""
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
        """A tracked frame's [1, 1024, 1024, 1] memory mask: the logits upsampled bilinearly, then 1 / (1 + e^-x).

        OpenCV's exp takes a third of numpy's time on the board, and it releases the GIL, so the row blocks run on
        separate cores. It overflows to infinity for the no-object logit, which gives the probability 0 it should.
        """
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
        """Closes every runner when a component fails or returns unusable outputs, then re-raises that error.

        A runner that timed out or returned malformed tensors may hold a request in flight, so the next call
        builds fresh runners from the configured components. A failure to close does not hide the original error.
        """
        try:
            yield
        except BaseException:
            with contextlib.suppress(Exception):
                self.close()
            raise

    def _run(self, component: str, inputs: list[Any]) -> list[Any]:
        """Runs one component, building its runner from the first inputs it receives."""
        runner = self._runners.get(component)
        if runner is None:
            runner = self._runners[component] = getattr(self, component).build(inputs)
        outputs = runner.run(inputs, timeout_ms=self.TIMEOUT_MS)
        if not outputs:
            raise RuntimeError(f"{component} returned no tensors within {self.TIMEOUT_MS} ms")
        return outputs

    @staticmethod
    def _cpu_tensor(array: np.ndarray) -> Any:
        """Copy a writable float32 array the class made to the memory a component's input stage reads. Its shape is
        already the MPK's, so it carries no layout: Neat would read a 3D array as channels first and reject it."""
        return pyneat.Tensor.from_numpy(
            np.ascontiguousarray(array, np.float32),
            copy=True,
            memory=pyneat.TensorMemory.EV74,
            layout=pyneat.TensorLayout.Unknown,
        )

    def _object_prompts(
        self, height: int, width: int, *, box: Any, click: Any, mask: np.ndarray | None
    ) -> list[_ObjectPrompt]:
        """Each object's prompt points in 1024x1024 model pixels, and its memory mask when a mask prompts it."""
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
        """Find the four component MPKs of one build, rejecting any other MPK in the package."""
        if not model_package_dir.is_dir():
            raise NotADirectoryError(
                f"expected the directory created by unzipping the model package: {model_package_dir}"
            )

        mpks: dict[str, Path] = {}
        builds = set()
        for path in sorted(model_package_dir.glob("*_mpk.tar.gz")):
            role = next((name for name in cls.COMPONENTS if path.name.endswith(f"_{name}_mpk.tar.gz")), None)
            if not path.is_file() or role is None or not path.match(f"edgetam_?*_{role}_mpk.tar.gz"):
                raise ValueError(f"not an EdgeTAM component MPK: {path}")
            if role in mpks:
                raise ValueError(f"more than one {role} MPK: {mpks[role]} and {path}")
            mpks[role] = path
            builds.add(path.name.removesuffix(f"_{role}_mpk.tar.gz"))

        for role in cls.COMPONENTS:
            if role not in mpks:
                raise FileNotFoundError(f"no {role} MPK named edgetam_<build>_{role}_mpk.tar.gz in {model_package_dir}")
        if len(builds) > 1:
            raise ValueError(f"the component MPKs come from different builds: {sorted(builds)}")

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
    """Replace logit rows with 1 / (1 + exp(-logit)) in place."""
    np.negative(logits, out=logits)
    cv2.exp(logits, dst=logits)
    logits += 1
    np.reciprocal(logits, out=logits)


_VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def _read_frames(paths: list[Path]) -> Iterator[np.ndarray]:
    """Yield RGB frames from one video file, or from image files in order."""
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
