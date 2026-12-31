"""Turn camera images, the robot's state and an instruction into robot actions with π0.5 on a DevKit.

A hand-built Graph hands BF16 tensors from one component to the next, which Model.build() would convert.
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

try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None  # baseline_accuracy.py runs the same steps without a DevKit.


class Pi05Libero:
    """Vision runs once per camera, the LLM once per request, and the action expert once per denoising step."""

    COMPONENTS = ("vision", "llm", "action_expert")
    CAMERAS = 2
    # Neat resizes images up to this wide and tall.
    MAX_SOURCE_SIDE = 4096
    # The LLM reads each camera's tokens, then the prompt, which is cut at 200 tokens and padded to 208.
    IMAGE_TOKENS, MAX_PROMPT_TOKENS, PADDED_PROMPT_TOKENS = 256, 200, 208
    PADDED_PREFIX_TOKENS = CAMERAS * IMAGE_TOKENS + PADDED_PROMPT_TOKENS
    HEAD_DIM, ROTARY_BASE = 256, 10_000
    STATE_SIZE, STATE_BINS = 8, 256
    # The network reads and returns each action padded to 32 values.
    ACTION_HORIZON, ACTION_SIZE, PADDED_ACTION_SIZE = 50, 7, 32
    # Added to the attention scores of padding tokens.
    MASK_VALUE = -10_000.0
    TIMEOUT_MS = 120_000

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
    ) -> None:
        if max(max_frame_width, max_frame_height) > self.MAX_SOURCE_SIDE:
            raise ValueError(f"images can be at most {self.MAX_SOURCE_SIDE} pixels wide and tall")
        package = Path(model_package_dir)
        mpks = self._find_mpks(package)
        self.load_policy_files(package / "policy")
        self.max_frame_width, self.max_frame_height = max_frame_width, max_frame_height

        # Neat fits each image into the center of a black square, as openpi does, with values in [-1, 1].
        image_options = pyneat.ModelOptions()
        image_options.preprocess.kind = pyneat.InputKind.Image
        image_options.preprocess.input_max_width = max_frame_width
        image_options.preprocess.input_max_height = max_frame_height
        image_options.preprocess.resize.enable = pyneat.AutoFlag.On
        image_options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        image_options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.Bilinear
        image_options.preprocess.resize.pad_value = 0
        image_options.preprocess.normalize.mean = [0.5] * 3
        image_options.preprocess.normalize.stddev = [0.5] * 3
        image_options.preprocess.normalize.has_explicit_stats = True

        # Each model returns the BF16 values the MLA computed, and the next model reads them without a conversion.
        tensor_options = pyneat.ModelOptions()
        image_options.inference_terminal.mla_only = tensor_options.inference_terminal.mla_only = True

        self.vision = pyneat.Model(str(mpks["vision"]), image_options)
        self.llm = pyneat.Model(str(mpks["llm"]), tensor_options)
        self.action_expert = pyneat.Model(str(mpks["action_expert"]), tensor_options)
        self._runners: dict[str, Any] = {}

    def load_policy_files(self, directory: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        # BF16 bits, one row per token. Memory mapping reads only the prompt's rows.
        self.token_embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
        self.normalization = dict(np.load(directory / "normalization.npz"))
        # The learned scales, shifts and gates of every normalization layer, one table per denoising step.
        time_modulation = np.load(directory / "time_modulation.npy")
        self.time_modulation = [self.tensor(table.reshape(1, 1, *table.shape)) for table in time_modulation]

    def __enter__(self) -> Pi05Libero:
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
            noise = np.random.default_rng().standard_normal((self.ACTION_HORIZON, self.PADDED_ACTION_SIZE))
        try:
            return self.denoise_actions(noise, self.encode_prefix(images, state, instruction))
        except BaseException:
            # Close cached runners on failure without hiding the original error.
            with contextlib.suppress(Exception):
                self.close()
            raise

    def encode_prefix(self, images: Sequence[np.ndarray], state: np.ndarray, instruction: str) -> list[Any]:
        """The action expert's inputs that stay the same in every denoising step."""
        # Both frames are in flight at once, and the CPU prepares the prompt while vision runs.
        frames = self.frame_tensors(images)
        for frame in frames:
            self.push("vision", [frame])
        prompt_embeddings, prefix_mask, action_rotary = self.text_tensors(state, instruction)
        image_tokens = [self.pull("vision")[0] for _ in frames]

        # Attention keys and values of the prefix, stacked over all 18 layers.
        # Computed once per request, then read by every denoising step.
        prefix_keys, prefix_values = self.run("llm", [*image_tokens, prompt_embeddings, prefix_mask])
        return [action_rotary, prefix_keys, prefix_mask, prefix_values]

    def denoise_actions(self, noise: np.ndarray, prefix: list[Any]) -> np.ndarray:
        """Walk from noise to actions in robot units. Each step needs the actions of the step before it."""
        actions = np.array(noise, np.float32).reshape(1, 1, self.ACTION_HORIZON, self.PADDED_ACTION_SIZE)
        for time_modulation in self.time_modulation:
            (velocity,) = self.run("action_expert", [self.tensor(actions), time_modulation, *prefix])
            actions = actions - self.array(velocity).reshape(actions.shape) / len(self.time_modulation)
        if not np.isfinite(actions).all():
            raise ValueError("denoising returned non-finite actions")
        actions = actions[0, 0, :, : self.ACTION_SIZE]
        return (actions * self.normalization["action_std"] + self.normalization["action_mean"]).astype(np.float32)

    def frame_tensors(self, images: Sequence[np.ndarray]) -> list[Any]:
        if len(images) != self.CAMERAS or any(i.dtype != np.uint8 or i.shape[2:] != (3,) for i in images):
            raise ValueError(f"expected {self.CAMERAS} HWC uint8 RGB images")
        # Neat sizes its image buffers to the largest frame set in the constructor.
        if any(i.shape[0] > self.max_frame_height or i.shape[1] > self.max_frame_width for i in images):
            raise ValueError(f"an image exceeds the configured {self.max_frame_width}x{self.max_frame_height}")
        # np.array returns a writable copy in C order, which Neat needs.
        return [
            pyneat.Tensor.from_numpy(np.array(image, order="C"), copy=True, image_format=pyneat.PixelFormat.RGB)
            for image in images
        ]

    def text_tensors(self, state: np.ndarray, instruction: str) -> tuple[Any, Any, Any]:
        """The LLM's prompt embeddings, the padding mask, and the rotary embedding of the actions."""
        state = np.asarray(state, np.float64)
        if state.shape != (self.STATE_SIZE,) or not np.isfinite(state).all():
            raise ValueError(f"expected {self.STATE_SIZE} finite state values, got shape {state.shape}")

        # π0.5 reads the state as text: each normalized value becomes one of 256 bins over [-1, 1].
        normalized_state = (state - self.normalization["state_mean"]) / (self.normalization["state_std"] + 1e-8)
        bins = np.digitize(normalized_state.astype(np.float32), np.linspace(-1, 1, self.STATE_BINS + 1)[:-1]) - 1
        task = instruction.strip().replace("_", " ").replace("\n", " ")
        prompt = f"Task: {task}, State: {' '.join(map(str, bins))};\nAction: "
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        tokens = [self.tokenizer.token_to_id("<bos>"), *tokens][: self.MAX_PROMPT_TOKENS]

        # A BF16 value is the upper half of an FP32 value. Gemma scales its embeddings by sqrt(width).
        rows = (self.token_embeddings[tokens].astype(np.uint32) << 16).view(np.float32)
        width = rows.shape[1]
        embeddings = np.zeros((1, 1, self.PADDED_PROMPT_TOKENS, width), np.float32)
        embeddings[0, 0, : len(tokens)] = rows * np.sqrt(width, dtype=np.float32)

        used_tokens = self.CAMERAS * self.IMAGE_TOKENS + len(tokens)
        mask = np.zeros((1, 1, 1, self.PADDED_PREFIX_TOKENS), np.float32)
        mask[..., used_tokens:] = self.MASK_VALUE
        action_rotary = self._rotary(used_tokens + np.arange(self.ACTION_HORIZON))
        return self.tensor(embeddings), self.tensor(mask), action_rotary

    def _rotary(self, positions: np.ndarray) -> Any:
        """The cosines, then the sines, of each token's rotary position embedding."""
        frequencies = self.ROTARY_BASE ** (-np.arange(0, self.HEAD_DIM, 2) / self.HEAD_DIM)
        angles = np.outer(positions, frequencies)
        return self.tensor(np.concatenate([np.cos(angles), np.sin(angles)], axis=1).reshape(1, 1, -1, self.HEAD_DIM))

    @classmethod
    def _find_mpks(cls, model_package_dir: Path) -> dict[str, Path]:
        mpks: dict[str, Path] = {}
        for component in cls.COMPONENTS:
            matches = sorted(model_package_dir.glob(f"*_{component}_mpk.tar.gz"))
            if len(matches) != 1:
                raise ValueError(f"expected one *_{component}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            mpks[component] = matches[0]

        return mpks

    @staticmethod
    def tensor(array: np.ndarray) -> Any:
        """A BF16 tensor, the upper half of each FP32 value, rounded to the nearest and ties to even."""
        bits = np.array(array, np.float32, order="C").view(np.uint32)
        bits = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
        tensor = pyneat.Tensor.from_numpy(bits.astype(np.uint16), copy=True, layout=pyneat.TensorLayout.Unknown)
        tensor.dtype = pyneat.TensorDType.BFloat16
        return tensor

    @staticmethod
    def array(tensor: Any) -> np.ndarray:
        """The FP32 values of a BF16 tensor. NumPy has no BF16, so it reads the bits."""
        dtype, tensor.dtype = tensor.dtype, pyneat.TensorDType.UInt16
        bits = tensor.to_numpy(copy=True)
        tensor.dtype = dtype
        return (bits.astype(np.uint32) << 16).view(np.float32)

    def _build_runner(self, component: str, inputs: list[Any]) -> Any:
        model = getattr(self, component)
        options = pyneat.RunOptions()
        # Outputs stay where the MLA wrote them, for the next model to read.
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        if component == "vision":
            return model.build(inputs, run_options=options)

        # This graph hands BF16 inputs to the MLA as they are.
        source = pyneat.InputOptions()
        source.payload_type = pyneat.PayloadType.Tensor
        source.format = pyneat.Format.BF16
        graph = pyneat.Graph(component)
        graph.add(pyneat.nodes.input("inputs", source))
        graph.add(model.inference())
        graph.add(pyneat.nodes.output("outputs"))
        return graph.build(inputs, options)

    def push(self, component: str, inputs: list[Any]) -> None:
        """Start one run. Neat matches the inputs by position, and does not report a wrong order."""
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument(
        "--input", type=Path, nargs=2, required=True, metavar=("SCENE", "WRIST"), help="the two camera images"
    )
    parser.add_argument("--state", type=float, nargs=8, required=True, help="position, orientation and two fingers")
    parser.add_argument("--instruction", required=True, help="the task in plain English")
    parser.add_argument("--output", type=Path, help="save the actions to this .npy file")
    args = parser.parse_args(argv)

    images = []
    for path in args.input:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise SystemExit(f"could not read image: {path}")
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    height, width, _ = np.max([image.shape for image in images], axis=0).tolist()
    try:
        policy = Pi05Libero(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with policy:
        actions = policy.infer(images, np.array(args.state), args.instruction)

    for step, action in enumerate(actions):
        print(f"step={step} action=[{', '.join(f'{value:.4f}' for value in action)}]")
    if args.output:
        np.save(args.output, actions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
