"""Turn three camera images, a robot state and an instruction into robot actions with GR00T N1.6 on a DevKit.

See docs/getting-started.md for environment setup and package extraction. Hand-built Graphs pass BF16 tensors from one
component to the next without a copy, because Model.build() converts its inputs from FP32.
"""

from __future__ import annotations

import argparse
import contextlib
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

# The host baseline reuses the CPU steps on machines without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise


class Gr00t_N1_6_Robocasa:
    """GR00T N1.6 for RoboCasa's Panda arm. infer() returns the next 16 actions."""

    COMPONENTS = ("vision", "llm", "action_expert")
    CAMERAS = ("res256_image_side_0", "res256_image_side_1", "res256_image_wrist_0")
    # The policy's camera view: a 95% centre crop at 256 pixels, resized to 18x18 patches of 14 pixels.
    SHORTEST_EDGE, CROP_SIZE, IMAGE_SIZE = 256, 243, 252
    # The LLM reads the padded prompt, then the camera tokens between markers. The text mask covers prompt and markers.
    PADDED_PROMPT_TOKENS, PADDED_TEXT_TOKENS = 89, 112
    PROMPT = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}"
    # Added to the attention scores of padding tokens. BF16 rounds float32's minimum to minus infinity.
    MASK_VALUE = -10_000.0
    # The policy denoises 50 actions of 128 values. RoboCasa uses the first 16 actions and 12 values.
    ACTION_HORIZON, PADDED_VALUES = 50, 128
    STATE_VALUES, ROBOT_ACTIONS = 16, 16
    TIMEOUT_MS = 60_000

    def __init__(self, model_package_dir: str | Path) -> None:
        package = Path(model_package_dir)
        mpks = self._find_mpks(package)
        self.load_policy_files(package / "policy")

        image = self._model_options()
        image.preprocess.kind = pyneat.InputKind.Image
        image.preprocess.input_max_width = image.preprocess.input_max_height = self.IMAGE_SIZE
        # Neat scales pixels to [0, 1] before it applies these.
        image.preprocess.normalize.mean = image.preprocess.normalize.stddev = [0.5] * 3
        image.preprocess.normalize.has_explicit_stats = True

        self.vision = pyneat.Model(str(mpks["vision"]), image)
        self.llm = pyneat.Model(str(mpks["llm"]), self._model_options())
        self.action_expert = pyneat.Model(str(mpks["action_expert"]), self._model_options())
        self._runners: dict[str, Any] = {}

    def load_policy_files(self, directory: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.token_embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
        # The training ranges of the robot state and actions.
        self.normalization = dict(np.load(directory / "normalization.npz"))
        # The learned scales and shifts that the action expert applies in each denoising step.
        self.step_modulation = [self.tensor(modulation) for modulation in np.load(directory / "step_modulation.npy")]

    def __enter__(self) -> Gr00t_N1_6_Robocasa:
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
        """Return float32 [16, 12] actions in robot units for one RGB uint8 image per camera and 16 state values.

        Pass float32 noise [50, 128] for repeatable actions.
        """
        if noise is None:
            noise = np.random.default_rng().standard_normal((self.ACTION_HORIZON, self.PADDED_VALUES))
        try:
            return self.denoise_actions(noise, self.encode_prefix(images, state, instruction))
        except BaseException:
            # A failed runner may still have a request in flight, so the next call builds fresh ones.
            with contextlib.suppress(Exception):
                self.close()
            raise

    def encode_prefix(self, images: Sequence[np.ndarray], state: np.ndarray, instruction: str) -> list[Any]:
        """The action expert's inputs that stay the same in every denoising step."""
        # The MLA encodes one camera while the CPU prepares the next one, and then the state and the text.
        for frame in self.frame_tensors(images):
            self.push("vision", [frame])
        normalized_state = self.state_tensor(state)
        text_embeddings, text_mask = self.text_tensors(instruction)
        image_tokens = [self.pull("vision")[0] for _ in self.CAMERAS]

        first_keys_values, *keys_values = self.run("llm", [text_embeddings, *image_tokens, text_mask])
        return [normalized_state, first_keys_values, text_mask, *keys_values]

    def denoise_actions(self, noise: np.ndarray, prefix: list[Any]) -> np.ndarray:
        """Walk from noise to actions in robot units. Each step needs the actions of the step before it."""
        normalized_state, *context = prefix
        actions = np.array(noise, np.float32).reshape(1, self.ACTION_HORIZON, self.PADDED_VALUES)
        for modulation in self.step_modulation:
            inputs = [normalized_state, self.tensor(actions), modulation, *context]
            (velocity,) = self.run("action_expert", inputs)
            actions = actions + self.array(velocity).reshape(actions.shape) / len(self.step_modulation)
        if not np.isfinite(actions).all():
            raise ValueError("denoising returned non-finite actions")

        # The network returns values from -1 to 1, of which RoboCasa uses the first ones.
        low, high = self.normalization["action_low"], self.normalization["action_high"]
        return (np.clip(actions[0, : self.ROBOT_ACTIONS, : low.size], -1, 1) + 1) / 2 * (high - low) + low

    def frame_tensors(self, images: Sequence[np.ndarray]) -> Iterator[Any]:
        """One tensor per camera, each prepared when the caller asks for it."""
        if len(images) != len(self.CAMERAS):
            raise ValueError(f"expected {len(self.CAMERAS)} images in the order {self.CAMERAS}, got {len(images)}")
        for image in images:
            yield pyneat.Tensor.from_numpy(self.camera_view(image), copy=True, image_format=pyneat.PixelFormat.RGB)

    @classmethod
    def camera_view(cls, image: np.ndarray) -> np.ndarray:
        """Crop and resize one camera image as the policy was trained."""
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        height, width = image.shape[:2]
        side = max(height, width)
        top, left = (side - height) // 2, (side - width) // 2
        square = cv2.copyMakeBorder(
            image, top, side - height - top, left, side - width - left, cv2.BORDER_CONSTANT, value=0
        )
        edge = (cls.SHORTEST_EDGE, cls.SHORTEST_EDGE)
        view = cv2.resize(square, edge, interpolation=cv2.INTER_AREA)
        start = (cls.SHORTEST_EDGE - cls.CROP_SIZE) // 2
        view = view[start : start + cls.CROP_SIZE, start : start + cls.CROP_SIZE]
        view = cv2.resize(view, edge, interpolation=cv2.INTER_AREA)
        # Pillow's bicubic filter, as upstream. OpenCV's differs.
        return np.array(Image.fromarray(view).resize((cls.IMAGE_SIZE, cls.IMAGE_SIZE), Image.Resampling.BICUBIC))

    def text_tensors(self, instruction: str) -> list[Any]:
        """The prompt's token embeddings and the text mask, both padded at the front."""
        instruction = re.sub(r"[^\w\s]", "", instruction.lower())
        tokens = self.tokenizer.encode(self.PROMPT.format(instruction), add_special_tokens=False).ids
        padding = self.PADDED_PROMPT_TOKENS - len(tokens)
        if padding < 0:
            raise ValueError(f"the instruction is {-padding} tokens too long")

        embeddings = np.zeros((1, self.PADDED_PROMPT_TOKENS, self.token_embeddings.shape[1]), np.float32)
        embeddings[0, padding:] = self.token_embeddings[tokens]
        mask = np.zeros((1, 1, self.PADDED_TEXT_TOKENS), np.float32)
        mask[..., :padding] = self.MASK_VALUE
        return [self.tensor(embeddings), self.tensor(mask)]

    def state_tensor(self, state: np.ndarray) -> Any:
        """The state values scaled to [-1, 1] by their training range and padded to the policy's 128 values."""
        low, high = self.normalization["state_low"], self.normalization["state_high"]
        state = np.asarray(state, np.float32)
        if state.shape != low.shape or not np.isfinite(state).all():
            raise ValueError(f"expected {low.size} finite state values, got shape {state.shape}")

        # A value that never varied in training has no range and normalizes to 0.
        varies = ~np.isclose(high, low)
        scaled = 2 * (state - low) / np.where(varies, high - low, 1) - 1
        padded = np.zeros((1, 1, self.PADDED_VALUES), np.float32)
        padded[..., : low.size] = np.where(varies, np.clip(scaled, -1, 1), 0)
        return self.tensor(padded)

    def run(self, component: str, inputs: list[Any]) -> list[Any]:
        self.push(component, inputs)
        return self.pull(component)

    def push(self, component: str, inputs: list[Any]) -> None:
        """Start one run. The MLA reads the inputs by position, and a wrong order gives no error."""
        if component not in self._runners:
            self._runners[component] = self._build_runner(component, inputs)
        if not self._runners[component].push(inputs):
            raise RuntimeError(f"{component} rejected its inputs")

    def pull(self, component: str) -> list[Any]:
        """The outputs of the oldest run, where the MLA wrote them. Another component reads them there."""
        sample = self._runners[component].pull(self.TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"{component} returned nothing within {self.TIMEOUT_MS} ms")
        return list(sample.tensors)

    def _build_runner(self, component: str, inputs: list[Any]) -> Any:
        options = pyneat.RunOptions()
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        model = getattr(self, component)
        if component == "vision":
            # Neat normalizes the image and writes the BF16 values that the MLA reads.
            return model.build(inputs, run_options=options)

        # Model.build() converts FP32 inputs. This graph hands BF16 inputs to the MLA as they are.
        tensors = pyneat.InputOptions()
        tensors.payload_type = pyneat.PayloadType.Tensor
        tensors.format = pyneat.Format.BF16
        graph = pyneat.Graph(component)
        graph.add(pyneat.nodes.input("inputs", tensors))
        graph.add(model.inference())
        graph.add(pyneat.nodes.output("outputs"))
        return graph.build(inputs, options)

    @staticmethod
    def tensor(array: np.ndarray) -> Any:
        """The array rounded to BF16, which is the upper half of a float32, with ties to even."""
        bits = np.array(array, np.float32, order="C").view(np.uint32)
        bits = (bits + 0x7FFF + (bits >> 16 & 1)) >> 16
        # Unknown layout keeps the package's axes.
        tensor = pyneat.Tensor.from_numpy(bits.astype(np.uint16), copy=True, layout=pyneat.TensorLayout.Unknown)
        tensor.dtype = pyneat.TensorDType.BFloat16
        return tensor

    @staticmethod
    def array(tensor: Any) -> np.ndarray:
        """A BF16 tensor's values as float32. Neat 0.6.2 has no BF16 in to_numpy(), so NumPy reads the bits."""
        dtype, tensor.dtype = tensor.dtype, pyneat.TensorDType.UInt16
        bits = tensor.to_numpy(copy=True)
        tensor.dtype = dtype
        return (bits.astype(np.uint32) << 16).view(np.float32)

    @staticmethod
    def _model_options() -> Any:
        options = pyneat.ModelOptions()
        # Return what the MLA writes, without a conversion to FP32.
        options.inference_terminal.mla_only = True
        return options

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
        "--input", type=Path, nargs=3, required=True, metavar=("SIDE_0", "SIDE_1", "WRIST"), help="camera images"
    )
    parser.add_argument(
        "--state",
        type=float,
        nargs=Gr00t_N1_6_Robocasa.STATE_VALUES,
        required=True,
        help="gripper position (3) and rotation (4) in the base frame, fingers (2), base position (3) and rotation (4)",
    )
    parser.add_argument("--instruction", required=True, help="the task, such as 'open the right drawer'")
    parser.add_argument("--output", type=Path, help="file for the actions as .npy")
    args = parser.parse_args(argv)

    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    images = [cv2.imread(str(path), flags) for path in args.input]
    if unreadable := [str(path) for path, image in zip(args.input, images, strict=True) if image is None]:
        parser.error(f"could not read {' and '.join(unreadable)}")
    images = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]

    with Gr00t_N1_6_Robocasa(args.model_package_dir) as model:
        actions = model.infer(images, np.array(args.state), args.instruction)
    print(np.array2string(actions, precision=3, suppress_small=True, max_line_width=200))
    if args.output:
        np.save(args.output, actions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
