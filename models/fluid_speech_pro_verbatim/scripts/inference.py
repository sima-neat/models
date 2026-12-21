"""Transcribe a recording with Fluid Speech Pro Verbatim on a DevKit.

Activate the PyNeat environment, install the packages in requirements-performance.txt, and unzip the model package
into fluid/. Then run

    python inference.py --model-package-dir fluid --audio recording.wav

The command reads a mono 16 kHz 16-bit PCM WAV file and prints the final transcript.
The encoder runs one buffered window per call through the Model API.
The INT8 predictor and joiner run on the CPU.
"""

# Copied from models/parakeet_tdt_0_6b_v3/scripts/inference.py, which runs the same window and decoder.

from __future__ import annotations

import argparse
import contextlib
import json
import math
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.fft import rfft
from tokenizers import Tokenizer

# The FP32 transcriber reuses the frontend and decoder on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class FluidSpeechProVerbatim:
    """Transcribes speech one recording at a time with Fluid Speech Pro Verbatim.

    Use transcribe(audio) for a whole recording. To process one window at a time,
    call new_state() once and pass each window from audio_windows(audio) to
    infer(window, state) in order. The encoder keeps nothing between windows,
    so each state holds all of its recording's history.

    Attributes:
        model: Configured pyneat.Model for the encoder.
    """

    SAMPLE_RATE_HZ = 16_000
    CPU_GRAPHS = ("predictor", "joiner")
    # Added inside the logarithm and to the standard deviation, as transformers' ParakeetFeatureExtractor does.
    LOG_GUARD = np.float32(2**-24)
    NORMALIZATION_EPSILON = np.float32(1e-5)
    # How long one encoder call may take before inference gives up on the DevKit.
    ENCODER_TIMEOUT_MS = 60_000

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the encoder MPK and the CPU assets under model/.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk, runtime_dir = self._find_package_files(Path(model_package_dir))
        self.config, self.frontend, self.tokenizer = self._load_assets(runtime_dir)
        self.predictor, self.joiner = self._load_cpu_decoder(runtime_dir)
        self.model = pyneat.Model(str(mpk))

        self.runner: Any | None = None

    def __enter__(self) -> FluidSpeechProVerbatim:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Closes the encoder runner if built. The model stays configured."""
        runner, self.runner = self.runner, None
        if runner is not None:
            runner.close()

    def infer(
        self,
        window: np.ndarray,
        state: RecordingState,
        *,
        on_stage_end: Callable[[str], None] | None = None,
    ) -> str:
        """Advance one recording by one window and return its cumulative transcript.

        Args:
            window: Mono 16 kHz float32 samples from audio_windows(): up to 10 s of history, the 2 s chunk of new
                audio and up to 2 s of lookahead.
            state: The recording's new_state() result, updated in place after each step.
            on_stage_end: Optional observer for the features and encoder boundaries.

        Raises:
            ValueError: the window does not fit the state, or an earlier step of the state failed.
        """
        if state.failed:
            raise ValueError("an earlier step of this recording failed; start it again with new_state()")

        window = np.asarray(window, dtype=np.float32)
        start, target, end = self._window_bounds(state.window_index)
        shortest = max(target - start + 1, 2 * self.config["hop_length"])
        if window.ndim != 1 or not shortest <= len(window) <= end - start or not np.isfinite(window).all():
            raise ValueError(
                f"window {state.window_index} needs {shortest} to {end - start} finite mono PCM samples, "
                f"found shape {window.shape}"
            )

        try:
            features = self.log_mel(window, self.frontend)
            if on_stage_end is not None:
                on_stage_end("features")

            encoded = self.encode(self._encoder_inputs(features))
            if on_stage_end is not None:
                on_stage_end("encoder")

            # Decode only the rows of the new chunk. The rows past the window's last feature frame are padding,
            # which the encoder leaves undefined.
            samples_per_row = self.config["hop_length"] * self.config["subsampling_factor"]
            first = (target - start) // samples_per_row
            valid_rows = math.ceil(features.shape[1] / self.config["subsampling_factor"])
            rows = min(self._chunk_samples() // samples_per_row, valid_rows - first)
            state.decoder.step(encoded[:, first : first + rows])
        except BaseException:
            # A step that stops part way leaves the decoder out of step with the window index.
            state.failed = True
            raise

        state.window_index += 1

        return self.tokenizer.decode(state.decoder.tokens, skip_special_tokens=True)

    def transcribe(self, audio: np.ndarray, *, on_stage_end: Callable[[str], None] | None = None) -> Iterator[str]:
        """Yield the text so far after each window of a complete recording.

        Args:
            audio: 1-D 16 kHz mono float32 waveform with full scale 1. Divide PCM16 samples by 32768.
            on_stage_end: Optional observer for the features and encoder boundaries.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono PCM samples")

        state = self.new_state()
        for window in self.audio_windows(audio):
            yield self.infer(window, state, on_stage_end=on_stage_end)

    def new_state(self) -> RecordingState:
        """Start a recording with a fresh decoder."""
        return RecordingState(_Decoder(self.predictor, self.joiner, self.config))

    def audio_windows(self, audio: np.ndarray) -> Iterator[np.ndarray]:
        """Yield one window for infer() per 2 s chunk of one 16 kHz mono float32 recording."""
        for index in range(math.ceil(len(audio) / self._chunk_samples())):
            start, _, end = self._window_bounds(index)
            window = audio[start:end]

            # A recording shorter than two hops holds too few samples to normalize.
            yield np.pad(window, (0, max(0, 2 * self.config["hop_length"] - len(window))))

    @classmethod
    def log_mel(cls, audio: np.ndarray, frontend: dict[str, Any]) -> np.ndarray:
        """Normalized log-mel features of one window, as transformers' ParakeetFeatureExtractor computes them.

        `frontend` holds the feature extractor's settings from processor_config.json with the `mel_filters` and
        `window` arrays of frontend.npz. Returns (1, frames, mel bins), one frame per hop of audio.
        """
        transform, hop = frontend["n_fft"], frontend["hop_length"]
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) < 2 * hop:
            raise ValueError(f"an audio window needs at least {2 * hop} samples to normalize, found {len(audio)}")

        emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(frontend["preemphasis"]) * audio[:-1]))
        emphasized = np.pad(emphasized, transform // 2)
        frames = np.lib.stride_tricks.sliding_window_view(emphasized, transform)[::hop]
        window = np.pad(frontend["window"], (transform - frontend["win_length"]) // 2)
        spectrum = rfft(frames * window, axis=-1)
        # The square root before the square is the feature extractor's own order of operations.
        power = np.sqrt(spectrum.real**2 + spectrum.imag**2) ** 2

        features = np.log(power @ frontend["mel_filters"].T + cls.LOG_GUARD)[: len(audio) // hop]
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, ddof=1, keepdims=True)

        return ((features - mean) / (std + cls.NORMALIZATION_EPSILON)).astype(np.float32)[None]

    def encoder_tensors(self, window: np.ndarray) -> list[Any]:
        """The tensors infer() gives the encoder for one window from audio_windows(), in the encoder's input order."""
        return self._input_tensors(self._encoder_inputs(self.log_mel(window, self.frontend)))

    def encode(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """One window through the encoder: FP32 arrays in, the (1, rows, size) FP32 `encoded` array out.

        The package casts to and from BF16 itself.
        """
        tensors = self._input_tensors(inputs)

        if self.runner is None:
            run_options = pyneat.RunOptions()
            run_options.output_memory = pyneat.OutputMemory.Owned
            self.runner = self.model.build(tensors, run_options=run_options)

        try:
            outputs = self.runner.run(tensors, timeout_ms=self.ENCODER_TIMEOUT_MS)
            if len(outputs) != len(self.config["outputs"]):
                raise RuntimeError(
                    f"the encoder returned {len(outputs)} tensors within {self.ENCODER_TIMEOUT_MS} ms, "
                    f"expected {len(self.config['outputs'])}"
                )
        except BaseException:
            # A timed-out runner may still have a request in flight.
            with contextlib.suppress(Exception):
                self.close()
            raise

        return self._encoded_rows(outputs[0].to_numpy(copy=False))

    def _chunk_samples(self) -> int:
        return self.config["chunk_seconds"] * self.config["sample_rate"]

    def _window_bounds(self, index: int) -> tuple[int, int, int]:
        """First sample, first new sample, and the furthest end of window `index`."""
        rate = self.config["sample_rate"]
        target = index * self._chunk_samples()
        start = max(0, target - self.config["left_seconds"] * rate)
        end = target + (self.config["chunk_seconds"] + self.config["right_seconds"]) * rate

        return start, target, end

    def _encoder_inputs(self, features: np.ndarray) -> dict[str, np.ndarray]:
        """The encoder's three inputs for one window's features: the features padded to the fixed length, and the
        masks and attention bias that mark the padding. Matches surgery.padding_inputs."""
        config = self.config
        shapes = {port["name"]: port["shape"] for port in config["inputs"]}
        valid = min(config["mel_frames"], features.shape[1])

        padded = np.zeros(shapes["features"], np.float32)
        padded[0, :valid, :, 0] = features[0, :valid]

        masks = np.zeros(shapes["padding_masks"], np.float32)
        for segment in config["padding_mask_segments"]:
            rows = min(math.ceil(valid / segment["stride"]), segment["frames"])
            masks[:, segment["offset"] : segment["offset"] + rows] = 1

        bias = np.zeros(shapes["attention_bias"], np.float32)
        bias[:, :, math.ceil(valid / config["subsampling_factor"]) :] = config["masked_attention_bias"]

        return {"features": padded, "padding_masks": masks, "attention_bias": bias}

    def _input_tensors(self, inputs: dict[str, np.ndarray]) -> list[Any]:
        # Neat uses HWC as the axis semantic for both HWC and batched NHWC tensors.
        return [
            pyneat.Tensor.from_numpy(
                np.ascontiguousarray(inputs[port["name"]], dtype=np.float32), copy=True, layout=pyneat.TensorLayout.HWC
            )
            for port in self.config["inputs"]
        ]

    def _encoded_rows(self, values: np.ndarray) -> np.ndarray:
        """One encoder output as a finite float32 array of its declared shape."""
        shape = self.config["outputs"][0]["shape"]
        encoded = np.array(values, dtype=np.float32)
        if encoded.size != math.prod(shape):
            raise RuntimeError(f"the encoder returned {encoded.shape}, which does not hold the declared {shape}")

        if not np.isfinite(encoded).all():
            raise RuntimeError("the encoder returned nonfinite values")

        return encoded.reshape(shape)

    @classmethod
    def _find_package_files(cls, model_package_dir: Path) -> tuple[Path, Path]:
        """Find the encoder MPK of one build and the model/ folder holding every CPU asset."""
        if not model_package_dir.is_dir():
            raise NotADirectoryError(
                f"expected the directory created by unzipping the model package: {model_package_dir}"
            )

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if not mpks:
            raise FileNotFoundError(f"no MPK named fluid_speech_pro_verbatim_<build>_mpk.tar.gz in {model_package_dir}")

        if len(mpks) > 1:
            raise ValueError(f"expected one encoder MPK, found {', '.join(str(path) for path in mpks)}")

        if not mpks[0].is_file() or not mpks[0].match("fluid_speech_pro_verbatim_?*_mpk.tar.gz"):
            raise ValueError(f"not a Fluid Speech Pro Verbatim MPK: {mpks[0]}")

        runtime_dir = model_package_dir / "model"
        names = ["runtime_config.json", "processor_config.json", "frontend.npz", "tokenizer.json"]
        names += [f"{name}_cpu_int8.onnx" for name in cls.CPU_GRAPHS]
        missing = [name for name in names if not (runtime_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{runtime_dir} is missing {', '.join(missing)}")

        return mpks[0], runtime_dir

    @classmethod
    def _load_assets(cls, package: Path) -> tuple[dict[str, Any], dict[str, Any], Any]:
        """The window and encoder interface, the frontend settings with their arrays, and the tokenizer."""
        config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        if config["sample_rate"] != cls.SAMPLE_RATE_HZ:
            raise ValueError(f"runtime_config.json is for {config['sample_rate']} Hz audio, not {cls.SAMPLE_RATE_HZ}")

        settings = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))["feature_extractor"]
        with np.load(package / "frontend.npz") as arrays:
            frontend = {**settings, "mel_filters": arrays["mel_filters"], "window": arrays["window"]}
        tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))

        return config, frontend, tokenizer

    @classmethod
    def _load_cpu_decoder(cls, package: Path) -> tuple[Any, Any]:
        sessions = []
        for name in cls.CPU_GRAPHS:
            options = ort.SessionOptions()
            # The predictor and the joiner run once per token and per row.
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1

            sessions.append(
                ort.InferenceSession(
                    str(package / f"{name}_cpu_int8.onnx"), options, providers=["CPUExecutionProvider"]
                )
            )

        return sessions[0], sessions[1]


@dataclass
class RecordingState:
    """Decoder history and the next window of one recording."""

    decoder: _Decoder
    window_index: int = 0
    failed: bool = False


class _Decoder:
    """Greedy token-and-duration decoding that keeps the predictor state and carries a duration that runs past
    one window into the next."""

    def __init__(self, predictor: Any, joiner: Any, config: dict[str, Any]) -> None:
        self.predictor, self.joiner = predictor, joiner
        self.blank_token_id = config["blank_token_id"]
        self.max_symbols_per_step = config["max_symbols_per_step"]

        self.tokens: list[int] = []
        self.hidden = np.zeros(config["predictor_state_shape"], np.float32)
        self.cell = self.hidden.copy()
        # The rows a duration predicted in the previous window runs into this one.
        self.skip = 0

        self.predict(self.blank_token_id)

    def predict(self, token: int) -> None:
        self.prediction, self.hidden, self.cell = self.predictor.run(
            None, {"token": np.array([[token]], np.int64), "hidden": self.hidden, "cell": self.cell}
        )

    def step(self, encoded: np.ndarray) -> None:
        """Decodes one chunk's rows, (1, rows, size), moving forward by each predicted duration."""
        frame = self.skip
        while frame < encoded.shape[1]:
            advance = 1
            for _ in range(self.max_symbols_per_step):
                inputs = {"encoder_frame": encoded[:, frame : frame + 1], "predictor_output": self.prediction}
                token_logits, duration_logits = self.joiner.run(None, inputs)[:2]
                token = int(token_logits.argmax())
                duration = int(duration_logits.argmax())
                if token != self.blank_token_id:
                    self.tokens.append(token)
                    self.predict(token)

                if duration or token == self.blank_token_id:
                    advance = max(1, duration)
                    break

            frame += advance

        self.skip = max(0, frame - encoded.shape[1])


def _read_audio(audio_path: Path) -> np.ndarray:
    with wave.open(str(audio_path), "rb") as stream:
        channels, width = stream.getnchannels(), stream.getsampwidth()
        rate, frames = stream.getframerate(), stream.getnframes()
        sample_rate = FluidSpeechProVerbatim.SAMPLE_RATE_HZ
        if (channels, width, rate) != (1, 2, sample_rate):
            raise ValueError(
                f"{audio_path}: expected mono 16-bit PCM at {sample_rate} Hz, "
                f"got {channels} ch, {width * 8}-bit, {rate} Hz"
            )

        return np.frombuffer(stream.readframes(frames), dtype="<i2").astype(np.float32) / 32768.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--audio", type=Path, required=True, help="mono 16 kHz 16-bit PCM WAV file")
    args = parser.parse_args(argv)

    try:
        transcriber = FluidSpeechProVerbatim(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with transcriber:
        audio = _read_audio(args.audio)
        transcript = ""
        for text in transcriber.transcribe(audio):
            transcript = text

    print(transcript)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
