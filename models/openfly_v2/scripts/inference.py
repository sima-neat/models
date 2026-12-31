"""Turn a drone's camera frame, its position and an instruction into the next waypoints with OpenFlyV2 on a DevKit.

A hand-built Graph hands BF16 tensors to the LLM and the action expert, which Model.build() would convert.
See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
import contextlib
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

# The FP32 baseline uses this class on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class OpenflyV2:
    """Vision, the LLM and the action expert each run once per request. Pass the same Flight for a whole flight.

    The components read and write BF16. The LLM's keys and values reach the action expert in the memory the MLA wrote
    them to. NumPy has no BF16, so embeddings of text and images stay BF16 bits in uint16 arrays. The CPU computes
    everything else in FP32, and tensor() rounds it to BF16.
    """

    COMPONENTS = ("vision", "llm", "action_expert")
    IMAGE_SIZE, PIXEL_STEP, MAX_PIXELS = (192, 320), 32, 65_536
    RESIZE_STRIPS = 8  # a power of two cuts every frame height without rounding
    # The LLM reads the flight's memory, a fixed system text, the image, then the padded instruction.
    MEMORY_TOKENS, IMAGE_TOKENS, INSTRUCTION_TOKENS = 76, 60, 356
    PREFIX_TOKENS, HIDDEN = 512, 1024
    # The memory is a 4-token heading, then 6 tokens for each of the 12 newest events.
    HEADING_TOKENS, EVENT_TOKENS, EVENT_STEPS = 4, 6, 42
    STATE_VALUES, PADDED_STATE_VALUES = 4, 16
    ACTION_VALUES, ACTION_HORIZON = 4, 12
    ROTARY_DIM, ROTARY_BASE = 64, 10_000_000
    # An image fills a grid of 6 x 10 tokens, so the text after it continues 10 positions later.
    IMAGE_POSITIONS = 10
    MEMORY_HEADING = "Recent flight memory:"
    SYSTEM_TEXT = (
        "<|im_start|>system\nYou are an assistant proficient in drone visual language navigation.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|>"
    )
    PROMPT = "<|vision_end|>Instruction:{}; <|history_token|><|im_end|>\n"
    STOP_THRESHOLD = 0.7
    # Added to the attention scores of padding tokens. The LLM also reads from this power of two where the instruction
    # ends and which events are used.
    MASK_VALUE = -16_384.0
    TIMEOUT_MS = 60_000

    def __init__(self, model_package_dir: str | Path, *, environment: str = "env_airsim_18") -> None:
        package = Path(model_package_dir)
        mpks = self._find_mpks(package)
        self.load_policy_files(package / "policy", environment)

        image = pyneat.ModelOptions()
        image.preprocess.kind = pyneat.InputKind.Image
        image.preprocess.input_max_height, image.preprocess.input_max_width = self.IMAGE_SIZE
        # Neat scales pixels to [0, 1] before it applies these.
        image.preprocess.normalize.mean = [0.5, 0.5, 0.5]
        image.preprocess.normalize.stddev = [0.5, 0.5, 0.5]
        image.preprocess.normalize.has_explicit_stats = True
        # Return the MLA's own outputs. Their last axis can be longer than the values it holds.
        image.inference_terminal.mla_only = True
        tensors = pyneat.ModelOptions()
        tensors.inference_terminal.mla_only = True

        self.vision = pyneat.Model(str(mpks["vision"]), image)
        self.llm = pyneat.Model(str(mpks["llm"]), tensors)
        self.action_expert = pyneat.Model(str(mpks["action_expert"]), tensors)
        self._runners: dict[str, Any] = {}

    def load_policy_files(self, directory: Path, environment: str) -> None:
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.token_embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
        self.memory_heading = self.text_embeddings(self.MEMORY_HEADING)
        self.system_text = self.text_embeddings(self.SYSTEM_TEXT)
        with np.load(directory / "normalization.npz") as file:
            normalization = dict(file)
        with np.load(directory / "motion_prior.npz") as file:
            self.motion_prior = dict(file)
        environments = normalization["environments"].tolist()
        if environment not in environments:
            raise ValueError(f"environment must be one of {', '.join(environments)}, got {environment!r}")
        row = environments.index(environment)
        self.state_range = normalization["state_range"][row]
        self.action_range = normalization["action_range"][row]
        self.length_scale = self.motion_prior["length_scale"][row]

    def __enter__(self) -> OpenflyV2:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runners, self._runners = self._runners, {}
        with contextlib.ExitStack() as stack:
            for runner in runners.values():
                stack.callback(runner.close)

    def infer(
        self,
        frame: np.ndarray,
        state: np.ndarray,
        instruction: str,
        flight: Flight,
        *,
        flown_waypoints: np.ndarray | None = None,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return 12 x 4 float32 waypoints (x, y, z, stop) from an RGB uint8 frame and x, y, z, heading since takeoff.

        Each waypoint is a move in the drone's frame, after which the drone faces along the move.
        flown_waypoints holds the [n, 4] waypoints flown since the last request, by default all 12 of its answer.
        Pass float32 noise [12, 4] for repeatable waypoints.
        """
        if noise is None:
            noise = np.random.default_rng().standard_normal((self.ACTION_HORIZON, self.ACTION_VALUES))
        # A request with bad inputs stops here, before a component runs.
        frame_tensor = self.frame_tensor(frame)
        state_tensor = self.state_tensor(state)
        text = self.text_embeddings(self.PROMPT.format(instruction), self.INSTRUCTION_TOKENS)
        flown = flight.answer if flown_waypoints is None else flown_waypoints

        try:
            updated_flight = flight.advanced(self._normalize(flown, self.action_range), self.encode_image(frame_tensor))
            prefix = self.encode_prefix(updated_flight, state_tensor, text)
            answer = self.denoise_actions(noise, prefix)
        except BaseException:
            # Close cached runners on failure without hiding the original error.
            with contextlib.suppress(Exception):
                self.close()
            raise

        # A failed request never gets here, so it can be sent again.
        flight.finish_request(updated_flight, answer)
        return answer

    def encode_image(self, frame: Any) -> np.ndarray:
        """The BF16 embeddings of the image's 60 tokens, which the flight remembers."""
        (image_tokens,) = self.run("vision", [frame])
        return self.bf16_bits(image_tokens).reshape(self.IMAGE_TOKENS, self.HIDDEN)

    def encode_prefix(self, flight: Flight, state: Any, text: np.ndarray) -> Prefix:
        """Run the LLM on the flight's memory, its newest image and the instruction."""
        inputs = self.llm_inputs(flight, state, text)
        *_, prefix_mask, _ = inputs
        # One tensor of keys and values for each of the six attention layers, then what the motion prior predicts.
        *keys_values, motion_logits, motion_coefficients = self.run("llm", inputs)
        return Prefix(
            state, self.action_rotary(len(text)), keys_values, prefix_mask, motion_logits, motion_coefficients
        )

    def denoise_actions(self, noise: np.ndarray, prefix: Prefix) -> np.ndarray:
        """Go from noise around the predicted motion to waypoints in one denoising step."""
        actions = self.noisy_actions(self.array(prefix.motion_logits), self.array(prefix.motion_coefficients), noise)
        (velocity,) = self.run("action_expert", self.action_expert_inputs(actions, prefix))
        # The MLA's rows end with padding.
        velocity = self.array(velocity).reshape(self.ACTION_HORIZON, -1)[:, : self.ACTION_VALUES]
        return self.robot_waypoints(actions - velocity)

    def action_expert_inputs(self, actions: np.ndarray, prefix: Prefix) -> list[Any]:
        first, *later = prefix.keys_values
        return [prefix.state, self.tensor(actions[None, None]), prefix.action_rotary, first, prefix.mask, *later]

    def frame_tensor(self, frame: np.ndarray) -> Any:
        return pyneat.Tensor.from_numpy(self.resize_frame(frame), copy=True, image_format=pyneat.PixelFormat.RGB)

    @classmethod
    def resize_frame(cls, frame: np.ndarray) -> np.ndarray:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(f"expected a uint8 RGB frame [height, width, 3], got {frame.dtype} {frame.shape}")
        # The checkpoint's processor keeps the frame's aspect ratio in steps of 32 pixels, up to 65,536 pixels.
        height, width = frame.shape[:2]
        size = tuple(round(side / cls.PIXEL_STEP) * cls.PIXEL_STEP for side in (height, width))
        if math.prod(size) > cls.MAX_PIXELS:
            shrink = math.sqrt(height * width / cls.MAX_PIXELS)
            size = tuple(int(side / shrink / cls.PIXEL_STEP) * cls.PIXEL_STEP for side in (height, width))
        if size != cls.IMAGE_SIZE:
            raise ValueError(
                f"this package takes frames from 16:10 to 16:9, such as 1920x1080, got {width}x{height}: crop the frame"
            )
        # Pillow's bicubic filter antialiases when it shrinks, as the processor's does. Resizing strips on several
        # cores gives the same pixels, because Pillow also reads the rows around a strip. Small frames stay whole:
        # Pillow may shrink their strips in another order, which rounds differently.
        strips = cls.RESIZE_STRIPS if height > 1.5 * size[0] else 1
        image = Image.fromarray(frame)

        def resize_strip(index: int) -> Image.Image:
            box = (0, index * height / strips, width, (index + 1) * height / strips)
            return image.resize((size[1], size[0] // strips), Image.Resampling.BICUBIC, box=box)

        # Threads kept from request to request take 1 ms longer and 10 ms more CPU time on the DevKit.
        with ThreadPoolExecutor(strips) as pool:
            return np.concatenate(list(pool.map(resize_strip, range(strips))))

    def state_tensor(self, state: np.ndarray) -> Any:
        state = np.asarray(state, np.float32)
        if state.shape != (self.STATE_VALUES,) or not np.isfinite(state).all():
            raise ValueError(f"expected {self.STATE_VALUES} finite state values, got shape {state.shape}")
        padded = np.zeros((1, 1, 1, self.PADDED_STATE_VALUES), np.float32)
        padded[..., : self.STATE_VALUES] = self._normalize(state, self.state_range)
        return self.tensor(padded)

    def text_embeddings(self, text: str, max_tokens: int | None = None) -> np.ndarray:
        """The BF16 embedding of each token, as in the checkpoint."""
        tokens = self.tokenizer.encode(text, add_special_tokens=False).ids
        if max_tokens and len(tokens) > max_tokens:
            raise ValueError(f"the instruction takes {len(tokens)} of {max_tokens} tokens: shorten it")
        return self.token_embeddings[tokens]

    def llm_inputs(self, flight: Flight, state: Any, text: np.ndarray) -> list[Any]:
        event_ends = flight.event_ends()
        memory = self.memory_tensors(flight, event_ends)
        # Each event starts where the one before it ends.
        events = max(len(event_ends) - 1, 0)
        prefix_embeddings, prefix_mask = self.prefix_tensors(flight.images[flight.step], text, events)
        return [prefix_embeddings, *memory, prefix_mask, state]

    def memory_tensors(self, flight: Flight, event_ends: list[int]) -> list[Any]:
        """The memory encoder's inputs: the weights of each event's steps, their waypoints, and the images."""
        step_weights = np.zeros((1, flight.EVENTS, 1, self.EVENT_STEPS), np.float32)
        waypoints = np.zeros((1, flight.EVENTS, self.EVENT_STEPS, self.ACTION_VALUES), np.float32)
        images = np.zeros((flight.EVENTS + 1, self.IMAGE_TOKENS, self.HIDDEN), self.system_text.dtype)

        # The newest event takes the last place.
        first = flight.EVENTS + 1 - len(event_ends)
        for place, end in enumerate(event_ends, first):
            images[place] = flight.image_at(end)
        for place, (start, end) in enumerate(zip(event_ends, event_ends[1:]), first):
            steps = end + 1 - start
            step_weights[0, place, 0, :steps] = 1 / steps
            waypoints[0, place, :steps] = flight.waypoints[start : end + 1]
        return [self.tensor(array) for array in (step_weights, waypoints, images.reshape(1, 1, -1, self.HIDDEN))]

    def prefix_tensors(self, image: np.ndarray, text: np.ndarray, events: int) -> tuple[Any, Any]:
        """The embeddings of the 512 prefix tokens, and their attention mask."""
        embeddings = np.zeros((1, 1, self.PREFIX_TOKENS, self.HIDDEN), text.dtype)
        tokens = np.concatenate([self.system_text, image, text])
        end = self.MEMORY_TOKENS + len(tokens)
        embeddings[0, 0, self.MEMORY_TOKENS : end] = tokens
        first = self.MEMORY_TOKENS
        if events:
            # The heading comes right before the oldest event. The LLM fills in the events' own tokens.
            first -= self.HEADING_TOKENS + events * self.EVENT_TOKENS
            embeddings[0, 0, first : first + self.HEADING_TOKENS] = self.memory_heading

        mask = np.full((1, 1, 1, self.PREFIX_TOKENS), self.MASK_VALUE, np.float32)
        mask[..., first:end] = 0
        return self.tensor(embeddings), self.tensor(mask)

    def action_rotary(self, text_tokens: int) -> Any:
        """The cosines, then the sines, of the positions after the instruction: the state, then the 12 waypoints."""
        first = self.MEMORY_TOKENS + len(self.system_text) + self.IMAGE_POSITIONS + text_tokens
        frequencies = self.ROTARY_BASE ** (-np.arange(0, self.ROTARY_DIM, 2) / self.ROTARY_DIM)
        angles = np.outer(first + np.arange(1 + self.ACTION_HORIZON), frequencies)
        rotary = np.concatenate([np.cos(angles), np.sin(angles)], axis=1)
        return self.tensor(rotary.reshape(1, 1, *rotary.shape))

    def noisy_actions(self, logits: np.ndarray, coefficients: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Normalized waypoints to denoise from: the likeliest motion template, bent, scaled and with noise."""
        prior = self.motion_prior
        best = int(np.argmax(logits.ravel()[: len(prior["template_yaw"])]))
        length, turn = coefficients.reshape(-1, 2)[best]
        length = np.clip(np.logaddexp(0, length), 0, prior["max_normalized_length"]) * self.length_scale
        turn = np.clip(turn * np.pi, -prior["max_abs_yaw"], prior["max_abs_yaw"])
        yaw = prior["template_yaw"][best]
        limit = np.pi / 2 - 1e-4
        yaw = np.clip(yaw + (turn - yaw.sum()) / self.ACTION_HORIZON, -limit, limit)
        distance = prior["template_distance"][best] * length
        path = np.stack([distance * np.cos(yaw), distance * np.sin(yaw), prior["template_z"][best] * length], axis=1)

        start = np.array(noise, np.float32).reshape(self.ACTION_HORIZON, self.ACTION_VALUES)
        spread = prior["noise_scale"] * (prior["noise_cholesky"][best] @ start[..., :3].reshape(-1)).reshape(-1, 3)
        limits = self.action_range[:, :3]
        low, high = limits
        # A drone that never moves along an axis (low == high) starts at -1 there.
        start[..., :3] = np.where(high > low, self._scale(path, limits) + spread, -1)
        return start

    def robot_waypoints(self, normalized: np.ndarray) -> np.ndarray:
        if not np.isfinite(normalized).all():
            raise ValueError("the action expert returned non-finite waypoints")
        low, high = self.action_range
        waypoints = (np.clip(normalized, -1, 1) + 1) / 2 * (high - low) + low
        waypoints = waypoints.reshape(self.ACTION_HORIZON, self.ACTION_VALUES).astype(np.float32)
        waypoints[waypoints[:, 3] > self.STOP_THRESHOLD, :3] = 0
        return waypoints

    @classmethod
    def _normalize(cls, values: np.ndarray, limits: np.ndarray) -> np.ndarray:
        return np.clip(cls._scale(values, limits), -1, 1)

    @staticmethod
    def _scale(values: np.ndarray, limits: np.ndarray) -> np.ndarray:
        """Map the limits to -1 and 1."""
        low, high = limits
        scaled = (np.asarray(values, np.float32) - low) / np.maximum(high - low, 1e-8) * 2 - 1
        return np.where(high > low, scaled, 0).astype(np.float32)

    def _build_runner(self, component: str, inputs: list[Any]) -> Any:
        model, options = getattr(self, component), pyneat.RunOptions()
        # Outputs stay where the MLA wrote them.
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        if component == "vision":
            return model.build(inputs, run_options=options)

        # Model.build() would convert the inputs from FP32. This graph passes BF16 on as it is.
        bf16 = pyneat.InputOptions()
        bf16.payload_type = pyneat.PayloadType.Tensor
        bf16.format = pyneat.Format.BF16
        graph = pyneat.Graph(component)
        graph.add(pyneat.nodes.input("inputs", bf16))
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

    @staticmethod
    def tensor(array: np.ndarray) -> Any:
        """A BF16 tensor from BF16 bits, or from FP32 values rounded to the nearest, ties to even."""
        if array.dtype != np.uint16:
            # BF16 is the upper half of FP32.
            bits = np.array(array, np.float32, order="C").view(np.uint32)
            array = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        # Unknown layout keeps the package's channels-last shape.
        tensor = pyneat.Tensor.from_numpy(array, copy=True, layout=pyneat.TensorLayout.Unknown)
        tensor.dtype = pyneat.TensorDType.BFloat16
        return tensor

    @staticmethod
    def bf16_bits(tensor: Any) -> np.ndarray:
        """The bits of a BF16 tensor, which NumPy can only read as integers."""
        dtype, tensor.dtype = tensor.dtype, pyneat.TensorDType.UInt16
        bits = tensor.to_numpy(copy=True)
        tensor.dtype = dtype
        return bits

    @classmethod
    def array(cls, tensor: Any) -> np.ndarray:
        """The FP32 values of a BF16 tensor."""
        return (cls.bf16_bits(tensor).astype(np.uint32) << 16).view(np.float32)

    @classmethod
    def _find_mpks(cls, model_package_dir: Path) -> dict[str, Path]:
        mpks = {}
        for component in cls.COMPONENTS:
            matches = sorted(model_package_dir.glob(f"*_{component}_mpk.tar.gz"))
            if len(matches) != 1:
                raise ValueError(f"expected one *_{component}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            mpks[component] = matches[0]
        return mpks


class Prefix(NamedTuple):
    """What the action expert and the starting waypoints need from the LLM's run."""

    state: Any
    action_rotary: Any
    keys_values: list[Any]
    mask: Any
    motion_logits: Any
    motion_coefficients: Any


class Flight:
    """What the policy remembers of one flight. Start every flight with a new one."""

    # The checkpoint's rule: an event ends where the motion changes, 4 to 40 steps after the one before it.
    WINDOW, EVENTS, MIN_GAP, MAX_GAP, MOTION_CHANGE = 240, 12, 4, 40, 0.25

    def __init__(self) -> None:
        self.step = 0
        self.waypoints = np.zeros((0, 4), np.float32)  # the last 240 flown, normalized
        self.images: dict[int, np.ndarray] = {}  # BF16 image embeddings by the step their frame was taken at
        self.answer = np.zeros((0, 4), np.float32)  # the waypoints of the last request

    def advanced(self, flown_waypoints: np.ndarray, image: np.ndarray) -> Flight:
        """A copy of this flight after the flown waypoints, with the frame taken there."""
        updated = Flight()
        updated.step = self.step + len(flown_waypoints)
        updated.waypoints = np.concatenate([self.waypoints, flown_waypoints])[-self.WINDOW :]
        # No later event reads a frame from before the last one at the window's start.
        start = updated.step - len(updated.waypoints)
        first = max((step for step in self.images if step <= start), default=0)
        updated.images = {step: kept for step, kept in self.images.items() if step >= first} | {updated.step: image}
        return updated

    def finish_request(self, updated: Flight, answer: np.ndarray) -> None:
        self.step, self.waypoints, self.images = updated.step, updated.waypoints, updated.images
        self.answer = answer.copy()

    def event_ends(self) -> list[int]:
        """Rows of waypoints where events end. Each event starts where the one before it ends."""
        if not len(self.waypoints):
            return []
        moves = np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1)
        ends = [0, 0]  # the first event is the first waypoint alone
        for row, move in enumerate(moves, 1):
            gap = row - ends[-1]
            if gap >= self.MAX_GAP or (gap >= self.MIN_GAP and move > self.MOTION_CHANGE):
                ends.append(row)
        if ends[-1] != len(moves):
            ends.append(len(moves))
        return ends[-self.EVENTS - 1 :]

    def image_at(self, row: int) -> np.ndarray:
        """The image embeddings taken nearest to a row of waypoints, the earlier ones on a tie."""
        step = self.step - len(self.waypoints) + row
        return self.images[min(self.images, key=lambda taken: (abs(taken - step), taken))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="one flight's camera frames, in order")
    parser.add_argument(
        "--state", type=float, nargs=4, action="append", required=True, help="x y z heading, repeated for every frame"
    )
    parser.add_argument("--instruction", required=True, help="where to fly, such as 'fly to the red tower'")
    parser.add_argument("--environment", default="env_airsim_18", help="environment whose value ranges apply")
    parser.add_argument("--output", type=Path, help="file for the waypoints as .npy")
    args = parser.parse_args(argv)
    if len(args.state) != len(args.input):
        parser.error(f"got {len(args.input)} frames and {len(args.state)} states")

    flight = Flight()
    answers = []
    with OpenflyV2(args.model_package_dir, environment=args.environment) as model:
        for path, state in zip(args.input, args.state):
            with Image.open(path) as source:
                frame = np.array(source.convert("RGB"))
            answers.append(model.infer(frame, np.array(state), args.instruction, flight))
            print(f"{path.name}\n{np.array2string(answers[-1], precision=3, suppress_small=True)}")
    if args.output:
        np.save(args.output, np.stack(answers))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
