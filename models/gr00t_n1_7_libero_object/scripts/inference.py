"""Turn two LIBERO camera images, the robot state and an instruction into robot actions with GR00T N1.7 on a DevKit.

Hand-built Graphs pass each component's BF16 tensors to the next one on the device, which Model.build() cannot.
See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
import contextlib
import re
from collections.abc import Iterator, Sequence
from itertools import chain
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tokenizers import Tokenizer

# The FP32 baseline uses this class on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class Gr00t_N1_7_LiberoObject:
    """Three-component GR00T N1.7 policy. infer() returns the next 16 robot actions."""

    COMPONENTS = ("vision", "llm", "action_expert")
    TENSOR_COMPONENTS = ("llm", "action_expert")  # read BF16 tensors, not an image
    CAMERAS = ("scene", "wrist")
    IMAGE_SIZE, CROP_SIZE = 256, 243
    PADDED_TEXT_TOKENS = 80  # 9 prompt markers and up to 71 instruction tokens
    ACTION_HORIZON, PADDED_VALUES = 40, 132  # the policy's padded action chunk
    RETURNED_ACTIONS, ACTION_VALUES, STATE_VALUES = 16, 7, 8  # the part LIBERO uses
    MASK_VALUE = -10_000.0
    PROMPT = "<|im_start|>user\n" + "<|vision_start|><|vision_end|>" * 2 + "{}<|im_end|>\n"
    TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path) -> None:
        package = Path(model_package_dir)
        mpks = self._find_mpks(package)
        self.load_policy_files(package / "policy")

        image = pyneat.ModelOptions()
        image.preprocess.kind = pyneat.InputKind.Image
        image.preprocess.input_max_width = self.IMAGE_SIZE
        image.preprocess.input_max_height = self.IMAGE_SIZE
        image.preprocess.normalize.mean = [0.5] * 3
        image.preprocess.normalize.stddev = [0.5] * 3
        image.preprocess.normalize.has_explicit_stats = True

        # Each component returns the MLA's own BF16 values, and the next one reads them where they are.
        tensors = pyneat.ModelOptions()
        image.inference_terminal.mla_only = tensors.inference_terminal.mla_only = True

        self.vision = pyneat.Model(str(mpks["vision"]), image)
        self.llm = pyneat.Model(str(mpks["llm"]), tensors)
        self.action_expert = pyneat.Model(str(mpks["action_expert"]), tensors)
        self._runners: dict[str, Any] = {}

    def load_policy_files(self, directory: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        # BF16 bits, memory-mapped so that only the prompt's rows are read.
        self.token_embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
        # One table per denoising step: what the action expert's blocks take from the time.
        self.step_modulation = [self.tensor(table[None]) for table in np.load(directory / "step_modulation.npy")]
        with np.load(directory / "normalization.npz") as ranges:
            self.ranges = dict(ranges)

    def __enter__(self) -> Gr00t_N1_7_LiberoObject:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runners, self._runners = self._runners, {}
        with contextlib.ExitStack() as stack:
            for runner in runners.values():
                stack.callback(runner.close)

    def infer(
        self, images: Sequence[np.ndarray], state: Sequence[float], instruction: str, *, noise: np.ndarray | None = None
    ) -> np.ndarray:
        """Return float32 [16, 7] actions in robot units from a scene and a wrist image and 8 state values.

        The images are square HWC uint8 RGB. Pass noise [40, 132] for repeatable actions.
        """
        if noise is None:
            noise = np.random.default_rng().standard_normal((self.ACTION_HORIZON, self.PADDED_VALUES))

        try:
            return self.denoise_actions(noise, self.encode_prefix(images, state, instruction))
        except BaseException:
            # A failed run may leave work on a runner, so the next call builds fresh ones.
            with contextlib.suppress(Exception):
                self.close()
            raise

    def encode_prefix(self, images: Sequence[np.ndarray], state: Sequence[float], instruction: str) -> list[Any]:
        """The action expert's inputs that stay the same in every denoising step."""
        # Vision runs on one frame while the CPU prepares the next one, and then the state and the text.
        for frame in self.frame_tensors(images):
            self.push("vision", [frame])
        normalized_state = self.state_tensor(state)
        text_embeddings, text_mask = self.text_tensors(instruction)
        # The keys and values that the action expert's cross-attention reads.
        first, *others = self.run("llm", self.llm_inputs(text_embeddings, text_mask))

        return [normalized_state, first, text_mask, *others]

    def llm_inputs(self, text_embeddings: Any, text_mask: Any) -> list[Any]:
        """The text with each camera's image tokens and Qwen's "deepstack" features of vision layers 5, 11 and 17."""
        features = [self.pull("vision") for _ in self.CAMERAS]
        image_tokens, *deepstack = zip(*features, strict=True)

        return [*image_tokens, text_embeddings, *chain.from_iterable(deepstack), text_mask]

    def denoise_actions(self, noise: np.ndarray, prefix: list[Any]) -> np.ndarray:
        """Walk from noise to actions in robot units. Each step needs the actions of the step before it."""
        state, *context = prefix
        actions = np.array(noise, np.float32).reshape(1, self.ACTION_HORIZON, self.PADDED_VALUES)
        for step_modulation in self.step_modulation:
            (velocity,) = self.run("action_expert", [state, self.tensor(actions), step_modulation, *context])
            # The MLA's rows end with padding.
            actions = actions + self.array(velocity)[..., : self.PADDED_VALUES] / len(self.step_modulation)
        if not np.isfinite(actions).all():
            raise RuntimeError("the action expert returned non-finite values")

        low, high = self.ranges["action_low"], self.ranges["action_high"]
        used = np.clip(actions[0, : self.RETURNED_ACTIONS, : self.ACTION_VALUES], -1, 1)

        return (used + 1) / 2 * (high - low) + low

    def frame_tensors(self, images: Sequence[np.ndarray]) -> Iterator[Any]:
        """Prepare each camera's frame when the caller asks for it, so that vision need not wait for all of them."""
        if len(images) != len(self.CAMERAS):
            raise ValueError(f"expected the images {self.CAMERAS}, got {len(images)}")

        for image in images:
            yield pyneat.Tensor.from_numpy(self.camera_view(image), copy=True, image_format=pyneat.PixelFormat.RGB)

    @classmethod
    def camera_view(cls, image: np.ndarray) -> np.ndarray:
        """Apply the checkpoint's evaluation transform: resize, center crop, resize."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected an HWC uint8 RGB image, got {image.dtype} {image.shape}")
        if image.shape[0] != image.shape[1]:
            # The policy gives a wider image more tokens than the compiled 64.
            raise ValueError(f"expected a square image, got {image.shape[1]}x{image.shape[0]}: crop or pad it first")

        size, start = (cls.IMAGE_SIZE, cls.IMAGE_SIZE), (cls.IMAGE_SIZE - cls.CROP_SIZE) // 2
        resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        cropped = resized[start : start + cls.CROP_SIZE, start : start + cls.CROP_SIZE]

        return cv2.resize(cropped, size, interpolation=cv2.INTER_AREA)

    def text_tensors(self, instruction: str) -> tuple[Any, Any]:
        """Return the prompt's embeddings and the mask that hides their padding."""
        # The checkpoint was trained on lowercase text without punctuation.
        text = re.sub(r"[^\w\s]", "", instruction.lower())
        ids = self.tokenizer.encode(self.PROMPT.format(text), add_special_tokens=False).ids
        if len(ids) > self.PADDED_TEXT_TOKENS:
            raise ValueError(f"the instruction is {len(ids) - self.PADDED_TEXT_TOKENS} tokens too long")

        embeddings = np.zeros((1, self.PADDED_TEXT_TOKENS, self.token_embeddings.shape[1]), np.uint16)
        embeddings[0, : len(ids)] = self.token_embeddings[ids]
        mask = np.full((1, 1, self.PADDED_TEXT_TOKENS), self.MASK_VALUE, np.float32)
        mask[..., : len(ids)] = 0

        return self.tensor_from_bits(embeddings), self.tensor(mask)

    def state_tensor(self, state: Sequence[float]) -> Any:
        """Scale the state to [-1, 1] and clip outliers."""
        state = np.asarray(state, np.float32)
        if state.shape != (self.STATE_VALUES,) or not np.isfinite(state).all():
            raise ValueError(f"expected {self.STATE_VALUES} finite state values, got shape {state.shape}")

        low, high = self.ranges["state_low"], self.ranges["state_high"]
        scaled = np.clip(2 * (state - low) / (high - low) - 1, -1, 1)

        return self.tensor(scaled[None, None])

    def _build_runner(self, component: str, inputs: list[Any]) -> Any:
        model = getattr(self, component)
        options = pyneat.RunOptions()
        # Outputs stay where the MLA wrote them, for the next component to read.
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        if component not in self.TENSOR_COMPONENTS:
            return model.build(inputs, run_options=options)

        # Model.build() converts FP32 inputs. This graph hands BF16 inputs to the MLA as they are.
        source = pyneat.InputOptions()
        source.payload_type = pyneat.PayloadType.Tensor
        source.format = pyneat.Format.BF16

        graph = pyneat.Graph(component)
        graph.add(pyneat.nodes.input("inputs", source))
        graph.add(model.inference())
        graph.add(pyneat.nodes.output("outputs"))

        return graph.build(inputs, options)

    def push(self, component: str, inputs: list[Any]) -> None:
        """Start one run. Neat matches the inputs by position and does not report a wrong order."""
        if component not in self._runners:
            self._runners[component] = self._build_runner(component, inputs)
        if not self._runners[component].push(inputs):
            raise RuntimeError(f"{component} rejected its inputs")

    def pull(self, component: str) -> list[Any]:
        sample = self._runners[component].pull(self.TIMEOUT_MS)
        if not sample or not sample.tensors:
            raise RuntimeError(f"{component} returned no tensors within {self.TIMEOUT_MS} ms")

        return sample.tensors

    def run(self, component: str, inputs: list[Any]) -> list[Any]:
        self.push(component, inputs)

        return self.pull(component)

    @classmethod
    def tensor(cls, array: np.ndarray) -> Any:
        """Round float32 values to the nearest BF16, which is the upper half of a float32."""
        bits = np.array(array, np.float32, order="C").view(np.uint32)

        return cls.tensor_from_bits(((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16))

    @staticmethod
    def tensor_from_bits(bits: np.ndarray) -> Any:
        # Unknown layout keeps the package's shape.
        tensor = pyneat.Tensor.from_numpy(bits, copy=True, layout=pyneat.TensorLayout.Unknown)
        tensor.dtype = pyneat.TensorDType.BFloat16

        return tensor

    @staticmethod
    def array(tensor: Any) -> np.ndarray:
        """Read a BF16 tensor as float32. NumPy has no BF16, so it reads the bits as integers."""
        tensor.dtype = pyneat.TensorDType.UInt16
        bits = tensor.to_numpy(copy=True)
        tensor.dtype = pyneat.TensorDType.BFloat16

        return (bits.astype(np.uint32) << 16).view(np.float32)

    @classmethod
    def _find_mpks(cls, model_package_dir: Path) -> dict[str, Path]:
        mpks = {}
        for component in cls.COMPONENTS:
            matches = sorted(model_package_dir.glob(f"*_{component}_mpk.tar.gz"))
            if len(matches) != 1:
                raise ValueError(f"expected one *_{component}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            mpks[component] = matches[0]

        return mpks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument(
        "--input", type=Path, nargs=2, required=True, metavar=("SCENE", "WRIST"), help="square image of each camera"
    )
    parser.add_argument("--state", type=float, nargs=8, required=True, help="gripper pose (6) and fingers (2)")
    parser.add_argument("--instruction", required=True, help="the task, such as 'put the bowl on the plate'")
    parser.add_argument("--output", type=Path, help="file for the actions as .npy")
    args = parser.parse_args(argv)

    images = [cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) for path in args.input]
    if any(image is None for image in images):
        parser.error(f"could not read {' and '.join(map(str, args.input))}")
    images = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]

    with Gr00t_N1_7_LiberoObject(args.model_package_dir) as model:
        actions = model.infer(images, args.state, args.instruction)
    print(np.array2string(actions, precision=3, suppress_small=True))
    if args.output:
        np.save(args.output, actions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
