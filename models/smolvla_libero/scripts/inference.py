"""Turn two camera images, the robot state and an instruction into robot actions with SmolVLA on a DevKit.

The LLM and the action expert run in a hand-built Graph, so the tensors between the components stay in device memory as
the BF16 values the MLA computes. Model.build() would convert them on the way in.
See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tokenizers import Tokenizer

# The FP32 baseline reads the request's sizes on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class SmolvlaLibero:
    """Vision runs once per camera, the LLM once per request, and the action expert once per denoising step."""

    COMPONENTS = ("vision", "llm", "action_expert")
    CAMERAS = 2
    # The LLM reads each camera's tokens, then the padded instruction, then one token for the robot state.
    IMAGE_TOKENS, INSTRUCTION_TOKENS = 64, 48
    PREFIX_TOKENS = CAMERAS * IMAGE_TOKENS + INSTRUCTION_TOKENS + 1
    # The mask is padded, because the MLA stores the last axis in multiples of 16.
    PADDED_PREFIX_TOKENS = 192
    HEAD_DIM, ROTARY_BASE = 64, 10_000
    STATE_VALUES, ACTION_VALUES, ACTION_HORIZON = 8, 7, 50
    # The network reads the state and each action padded to this many values.
    PADDED_VALUES = 32
    DENOISING_STEPS, TIME_EMBEDDING_VALUES = 10, 720
    # Added to the attention scores of padding tokens. BF16 rounds float32's minimum to minus infinity.
    MASK_VALUE = -10_000.0
    TIMEOUT_MS = 60_000

    def __init__(self, model_package_dir: str | Path, *, max_image_side: int = 1920) -> None:
        package = Path(model_package_dir)
        mpks = self._find_mpks(package)
        self.tokenizer = Tokenizer.from_file(str(package / "policy" / "tokenizer.json"))
        # SmolVLM2 keeps the end of a text that is too long.
        self.tokenizer.enable_truncation(max_length=self.INSTRUCTION_TOKENS, direction="left")
        self.token_embeddings = np.load(package / "policy" / "token_embeddings.npy", mmap_mode="r")
        self.normalization = dict(np.load(package / "policy" / "normalization.npz"))
        self.time_embeddings = [self.tensor(embedding) for embedding in self._time_embeddings()]

        self.max_image_side = max_image_side
        image_options = pyneat.ModelOptions()
        image_options.preprocess.kind = pyneat.InputKind.Image
        image_options.preprocess.input_max_width = image_options.preprocess.input_max_height = max_image_side
        image_options.preprocess.resize.enable = pyneat.AutoFlag.On
        image_options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        image_options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.Bilinear
        # Neat scales pixels to [0, 1] before it applies these.
        image_options.preprocess.normalize.mean = [0.5, 0.5, 0.5]
        image_options.preprocess.normalize.stddev = [0.5, 0.5, 0.5]
        image_options.preprocess.normalize.has_explicit_stats = True
        # Each component returns the BF16 values the MLA computed, and the next one reads them without a conversion.
        tensor_options = pyneat.ModelOptions()
        image_options.inference_terminal.mla_only = tensor_options.inference_terminal.mla_only = True

        self.vision = pyneat.Model(str(mpks["vision"]), image_options)
        self.llm = pyneat.Model(str(mpks["llm"]), tensor_options)
        self.action_expert = pyneat.Model(str(mpks["action_expert"]), tensor_options)
        self._runners: dict[str, Any] = {}

    def __enter__(self) -> SmolvlaLibero:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runners, self._runners = self._runners, {}
        with contextlib.ExitStack() as stack:
            for runner in runners.values():
                stack.callback(runner.close)

    def infer(
        self, images: Sequence[np.ndarray], state: np.ndarray, instruction: str, *, noise: np.ndarray | None = None
    ) -> np.ndarray:
        """Return 50 x 7 float32 actions in robot units from two HWC RGB uint8 images and 8 state values.

        Pass noise [50, 32] for repeatable actions.
        """
        if noise is None:
            noise = np.random.default_rng().standard_normal((self.ACTION_HORIZON, self.PADDED_VALUES))
        try:
            return self.denoise_actions(noise, self.encode_prefix(images, state, instruction))
        except BaseException:
            # Close cached runners on failure without hiding the original error.
            with contextlib.suppress(Exception):
                self.close()
            raise

    def encode_prefix(self, images: Sequence[np.ndarray], state: np.ndarray, instruction: str) -> list[Any]:
        """The action expert's inputs that stay the same in every denoising step."""
        # Both frames are in flight at once, and the CPU prepares the text while vision runs.
        frames = self.frame_tensors(images)
        for frame in frames:
            self.push("vision", [frame])
        instruction_embeddings, prefix_rotary, prefix_mask, action_rotary = self.text_tensors(instruction)
        normalized_state = self.state_tensor(state)
        image_tokens = [self.pull("vision")[0] for _ in frames]

        # Attention keys and values of the prefix, two of the 16 layers in each tensor.
        # Computed once per request, then read by every denoising step.
        first_layers, *other_layers = self.run(
            "llm", [*image_tokens, instruction_embeddings, normalized_state, prefix_rotary, prefix_mask]
        )
        return [action_rotary, first_layers, prefix_mask, *other_layers]

    def denoise_actions(self, noise: np.ndarray, prefix: list[Any]) -> np.ndarray:
        """Walk from noise to actions in robot units. Each step needs the actions of the step before it."""
        actions = np.array(noise, np.float32).reshape(1, self.ACTION_HORIZON, self.PADDED_VALUES)
        for time_embedding in self.time_embeddings:
            (velocity,) = self.run("action_expert", [self.tensor(actions), time_embedding, *prefix])
            actions = actions - self.array(velocity).reshape(actions.shape) / self.DENOISING_STEPS
        if not np.isfinite(actions).all():
            raise ValueError("denoising returned non-finite actions")
        actions = actions[0, :, : self.ACTION_VALUES]
        return actions * self.normalization["action_std"] + self.normalization["action_mean"]

    def frame_tensors(self, images: Sequence[np.ndarray]) -> list[Any]:
        """Pad each image to a square on its top and left, as LeRobot does. Neat resizes and normalizes it."""
        if len(images) != self.CAMERAS or any(image.dtype != np.uint8 or image.shape[2:] != (3,) for image in images):
            received = [(image.shape, str(image.dtype)) for image in images]
            raise ValueError(f"expected {self.CAMERAS} HWC uint8 RGB images, got {received}")
        tensors = []
        for image in images:
            height, width = image.shape[:2]
            side = max(height, width)
            if side > self.max_image_side:
                raise ValueError(f"a {width}x{height} image exceeds max_image_side={self.max_image_side}")
            square = np.pad(image, ((side - height, 0), (side - width, 0), (0, 0)))
            tensors.append(pyneat.Tensor.from_numpy(square, copy=True, image_format=pyneat.PixelFormat.RGB))
        return tensors

    def text_tensors(self, instruction: str) -> tuple[Any, Any, Any, Any]:
        """The instruction's embeddings, the prefix's rotary embedding and mask, and the actions' rotary embedding."""
        tokens = self.tokenizer.encode(instruction.rstrip("\n") + "\n", add_special_tokens=False).ids
        embeddings = np.zeros((1, self.INSTRUCTION_TOKENS, self.token_embeddings.shape[1]), np.float32)
        embeddings[0, : len(tokens)] = self.token_embeddings[tokens]

        used = np.ones(self.PREFIX_TOKENS, bool)
        used[self.CAMERAS * self.IMAGE_TOKENS + len(tokens) : -1] = False
        mask = np.full((1, 1, self.PADDED_PREFIX_TOKENS), self.MASK_VALUE, np.float32)
        mask[0, 0, : self.PREFIX_TOKENS][used] = 0
        prefix_rotary = self._rotary(np.cumsum(used) - 1)
        action_rotary = self._rotary(used.sum() + np.arange(self.ACTION_HORIZON))
        return self.tensor(embeddings), prefix_rotary, self.tensor(mask), action_rotary

    def state_tensor(self, state: np.ndarray) -> Any:
        state = np.asarray(state, np.float32)
        if state.shape != (self.STATE_VALUES,) or not np.isfinite(state).all():
            raise ValueError(f"expected {self.STATE_VALUES} finite state values, got shape {state.shape}")
        padded = np.zeros((1, 1, self.PADDED_VALUES), np.float32)
        padded[0, 0, : self.STATE_VALUES] = (state - self.normalization["state_mean"]) / (
            self.normalization["state_std"] + 1e-8
        )
        return self.tensor(padded)

    def _time_embeddings(self) -> np.ndarray:
        """LeRobot's sine and cosine embedding of each step's time, from 1 (noise) down to 0.1."""
        times = 1 - np.arange(self.DENOISING_STEPS) / self.DENOISING_STEPS
        periods = np.geomspace(4e-3, 4.0, self.TIME_EMBEDDING_VALUES // 2)
        angles = np.outer(times, 2 * np.pi / periods)
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=1).reshape(self.DENOISING_STEPS, 1, 1, -1)

    def _rotary(self, positions: np.ndarray) -> Any:
        """The cosines, then the sines, of each token's rotary position embedding."""
        frequencies = self.ROTARY_BASE ** (-np.arange(0, self.HEAD_DIM, 2) / self.HEAD_DIM)
        angles = np.outer(positions, frequencies)
        return self.tensor(np.concatenate([np.cos(angles), np.sin(angles)], axis=1).reshape(1, -1, self.HEAD_DIM))

    def _build_runner(self, component: str, inputs: list[Any]) -> Any:
        model = getattr(self, component)
        options = pyneat.RunOptions()
        # Outputs stay where the MLA wrote them, for the next component to read.
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        if component == "vision":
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
        if sample is None or not sample.tensors:
            raise RuntimeError(f"{component} returned nothing within {self.TIMEOUT_MS} ms")
        return sample.tensors

    def run(self, component: str, inputs: list[Any]) -> list[Any]:
        self.push(component, inputs)
        return self.pull(component)

    @staticmethod
    def tensor(array: np.ndarray) -> Any:
        """A BF16 tensor: the upper half of each FP32 value, rounded to the nearest and ties to even."""
        bits = np.array(array, np.float32, order="C").view(np.uint32)
        bits = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
        # Unknown layout keeps the package's channels-last shape.
        tensor = pyneat.Tensor.from_numpy(bits.astype(np.uint16), copy=True, layout=pyneat.TensorLayout.Unknown)
        tensor.dtype = pyneat.TensorDType.BFloat16
        return tensor

    @staticmethod
    def array(tensor: Any) -> np.ndarray:
        """The FP32 values of a BF16 tensor. NumPy has no BF16, so it reads the bits as integers."""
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument(
        "--input", type=Path, nargs=2, required=True, metavar=("SCENE", "WRIST"), help="image of each camera"
    )
    parser.add_argument("--state", type=float, nargs=8, required=True, help="end-effector pose (6) and gripper (2)")
    parser.add_argument("--instruction", required=True, help="the task, such as 'put the bowl on the plate'")
    parser.add_argument("--output", type=Path, help="file for the actions as .npy")
    args = parser.parse_args(argv)

    images = [cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) for path in args.input]
    if any(image is None for image in images):
        parser.error(f"could not read {' and '.join(map(str, args.input))}")
    images = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]

    # Size vision's input buffer to these images.
    max_image_side = max(max(image.shape[:2]) for image in images)
    with SmolvlaLibero(args.model_package_dir, max_image_side=max_image_side) as model:
        actions = model.infer(images, np.array(args.state), args.instruction)
    print(np.array2string(actions, precision=3, suppress_small=True))
    if args.output:
        np.save(args.output, actions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
