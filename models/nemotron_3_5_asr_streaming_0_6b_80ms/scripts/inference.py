"""Transcribe a recording with Nemotron 3.5 ASR Streaming (80 ms chunks) on a DevKit.

Activate the PyNeat environment, install the packages in requirements-performance.txt, and unzip the model package
into nemotron/. Then run

    python inference.py --model-package-dir nemotron --audio recording.wav

The command reads a mono 16 kHz 16-bit PCM WAV file and prints the final transcript.
A hand-built Graph keeps the encoder's BF16 cache tensors on the device between windows.
The INT8 predictor and joiner run on the CPU.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import wave
import weakref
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


class Nemotron_3_5_AsrStreaming_0_6b_80ms:
    """Transcribes speech one recording at a time with Nemotron 3.5 ASR.

    Use transcribe(audio) for a whole recording. To process one window at a time,
    call new_state() once and pass each window from audio_windows(audio) to
    infer(window, state) in order. A new recording or close() retires the previous state.

    Attributes:
        model: Configured pyneat.Model for the BF16 streaming encoder.
        graph: Hand-built pyneat.Graph keeping BF16 cache tensors on-device zero-copy.
    """

    DEFAULT_LANGUAGE = "en-US"
    SAMPLE_RATE_HZ = 16_000
    CPU_GRAPHS = ("predictor", "joiner")

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the encoder MPK and the CPU assets under model/.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk, runtime_dir = self._find_package_files(Path(model_package_dir))
        self.config, self.prompts, self.filters, self.window, self.tokenizer = self._load_assets(runtime_dir)
        self.predictor, self.joiner = self._load_cpu_decoder(runtime_dir)
        self.model, self.graph = self._build_encoder_graph(mpk)

        self.run: Any | None = None
        self._active_state: weakref.ref[RecordingState] | None = None

        # Keep the samples backing the zero-state views alive for the lifetime of the graph.
        self.zero_states, self.zero_samples = self._shared_zero_states()

    def __enter__(self) -> Nemotron_3_5_AsrStreaming_0_6b_80ms:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Ends the active recording and closes the live encoder Graph Run if built."""
        self._active_state = None
        run, self.run = self.run, None
        if run is not None:
            run.close()

    def infer(
        self,
        window: np.ndarray,
        state: RecordingState,
        *,
        on_stage_end: Callable[[str], None] | None = None,
    ) -> str:
        """Advance one recording by one window and return its cumulative transcript.

        Args:
            window: Normalized mono 16 kHz float32 samples with context and padding from audio_windows().
            state: The active recording's new_state() result, updated in place after each step.
            on_stage_end: Optional observer for the features and encoder boundaries.

        Raises:
            ValueError: the window does not fit the state, or the state is not the active recording.
        """
        if self._active_state is None or self._active_state() is not state:
            raise ValueError("the state is not the active recording; start one with new_state()")

        window = np.asarray(window, dtype=np.float32)
        _, size = self._window_bounds(state.window_index)
        if window.shape != (size,) or not np.isfinite(window).all():
            raise ValueError(f"window {state.window_index} needs {size} finite mono PCM samples")

        try:
            first = state.window_index == 0
            frame_count = self.config["first_mel_frames"] if first else self.config["mel_frames"]
            features = self.log_mel(window, self.filters, self.window, self.config["frontend"], center=first)
            features = features[:, :frame_count]

            # The encoder takes eight frames even when the first window only supplies one.
            padded = np.pad(features, ((0, 0), (self.config["mel_frames"] - frame_count, 0), (0, 0)))
            if on_stage_end is not None:
                on_stage_end("features")

            state.encoder_inputs.update(self._chunk_inputs(padded, state.window_index))
            encoded, outputs = self.encode(state.encoder_inputs)
            self._update_cache(state.encoder_inputs, features, outputs)
            if on_stage_end is not None:
                on_stage_end("encoder")

            state.decoder.step(encoded)
        except BaseException:
            # A step that stops part way leaves the caches out of step with the window index.
            self._active_state = None
            raise

        state.window_index += 1

        return self.tokenizer.decode(state.decoder.tokens, skip_special_tokens=True)

    def transcribe(
        self, audio: np.ndarray, *, language: str = DEFAULT_LANGUAGE, on_stage_end: Callable[[str], None] | None = None
    ) -> Iterator[str]:
        """Yield the text so far after each window of a complete recording.

        Args:
            audio: 1-D 16 kHz mono float32 waveform with full scale 1. Divide PCM16 samples by 32768.
            language: Prompt language from processor_config.json, such as DEFAULT_LANGUAGE or 'auto'.
            on_stage_end: Optional observer for the features and encoder boundaries.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono PCM samples")

        state = self.new_state(language=language)
        for window in self.audio_windows(audio):
            yield self.infer(window, state, on_stage_end=on_stage_end)

    def new_state(self, *, language: str = DEFAULT_LANGUAGE) -> RecordingState:
        """Start a recording in a prompt language with empty encoder caches and a fresh decoder.

        The new state becomes the active recording, and infer() rejects every earlier state.
        """
        if language not in self.prompts:
            raise ValueError(f"unknown language prompt {language!r}; processor_config.json lists the prompts")

        prompt = self.prompts[language]
        language_input = self.config["language"]
        one_hot = np.zeros((1, 1, language_input["prompts"]), np.float32)
        one_hot[..., prompt] = 1

        inputs = dict(self.zero_states)
        inputs[language_input["input"]] = self.tensor(one_hot)
        state = RecordingState(inputs, _Decoder(self.predictor, self.joiner, self.config))
        # A weak reference, so a finished recording releases its cache tensors with its state.
        self._active_state = weakref.ref(state)

        return state

    def audio_windows(self, audio: np.ndarray) -> Iterator[np.ndarray]:
        """Yield overlapping windows for infer() from one normalized 16 kHz mono float32 recording."""
        index = 0
        while len(audio):
            start, size = self._window_bounds(index)
            if start >= len(audio):
                break

            # At lookahead zero the second window starts before sample zero.
            leading = max(-start, 0)
            trailing = max(start + size - len(audio), 0)
            yield np.pad(audio[max(start, 0) : start + size], (leading, trailing))

            if trailing:
                break
            index += 1

    @staticmethod
    def log_mel(
        audio: np.ndarray,
        filters: np.ndarray,
        window: np.ndarray,
        frontend: dict[str, Any],
        *,
        center: bool,
    ) -> np.ndarray:
        """Computes log-mel features (1, frames, mel bins) matching the upstream feature extractor."""
        n_fft, hop_length = frontend["n_fft"], frontend["hop_length"]
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) < 2:
            raise ValueError(f"an audio window needs at least two samples, found {len(audio)}")

        emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(frontend["preemphasis"]) * audio[:-1]))
        if center:
            emphasized = np.pad(emphasized, (n_fft // 2, n_fft // 2))

        if len(emphasized) < n_fft:
            raise ValueError(
                f"an audio window of {len(emphasized)} samples is shorter than the {n_fft}-point transform"
            )

        frames = np.lib.stride_tricks.sliding_window_view(emphasized, n_fft)[::hop_length]
        window_padding = (n_fft - frontend["win_length"]) // 2
        spectrum = rfft(frames * np.pad(window, (window_padding, window_padding)), axis=-1)
        energies = np.sqrt(spectrum.real**2 + spectrum.imag**2) ** 2

        # Added before the logarithm, as transformers' NemotronAsrStreamingFeatureExtractor does.
        features = np.log(energies @ filters.T + np.float32(2**-24))
        valid_frames = len(audio) // hop_length if center else len(features)

        return features[:valid_frames].astype(np.float32)[None]

    @staticmethod
    def bf16_bits(value: np.ndarray) -> np.ndarray:
        """Rounds float32 values to nearest-even BF16, returned as uint16."""
        bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32)
        return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    def tensor(self, value: np.ndarray) -> Any:
        """Copy a float32 input to a device tensor with BF16 rounding."""
        tensor = pyneat.Tensor.from_numpy(self.bf16_bits(value), copy=True, memory=pyneat.TensorMemory.EV74)
        tensor.dtype = pyneat.TensorDType.BFloat16

        return tensor

    def encode(self, inputs: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the encoded window as float32 and the original BF16 tensors by name."""
        ordered = [inputs[port["name"]] for port in self.config["inputs"]]

        if self.run is None:
            options = pyneat.RunOptions()
            options.output_memory = pyneat.OutputMemory.ZeroCopy
            # The preflight pushes the build's tensors through the encoder once to validate them, which would
            # run a recording's first chunk twice. A first call that fails still raises, in run() below.
            options.startup_preflight = False
            self.run = self.graph.build(ordered, options)

        try:
            # How long one encoder call may take before inference gives up on the DevKit.
            tensors = self.run.run(ordered, 60_000)
            if len(tensors) != len(self.config["outputs"]):
                raise RuntimeError(
                    f"the encoder returned {len(tensors)} tensors, expected {len(self.config['outputs'])}"
                )
        except BaseException:
            # The active recording's cache tensors belong to the failed run.
            with contextlib.suppress(Exception):
                self.close()
            raise

        outputs = dict(zip((port["name"] for port in self.config["outputs"]), tensors, strict=True))
        holder = pyneat.Sample()
        holder.tensor = outputs[self.config["encoded_output"]]
        words = holder.tensor
        words.dtype = pyneat.TensorDType.UInt16
        encoded = (words.to_numpy().astype(np.uint32) << 16).view(np.float32).copy()
        if not np.isfinite(encoded).all():
            raise RuntimeError("the encoder returned non-finite features")

        return encoded, outputs

    def _window_bounds(self, index: int) -> tuple[int, int]:
        """Return the start sample and length, including overlap, for this window."""
        config, frontend = self.config, self.config["frontend"]
        hop_length, win_length = frontend["hop_length"], frontend["win_length"]

        if index == 0:
            return 0, (config["first_mel_frames"] - 1) * hop_length + win_length // 2

        first_frame = config["first_mel_frames"] + (index - 1) * config["mel_frames"]
        start = first_frame * hop_length - frontend["n_fft"] // 2
        size = config["mel_frames"] * hop_length + win_length

        return start, size

    @classmethod
    def _find_package_files(cls, model_package_dir: Path) -> tuple[Path, Path]:
        """Find the encoder MPK of one build and the model/ folder holding every CPU asset."""
        if not model_package_dir.is_dir():
            raise NotADirectoryError(
                f"expected the directory created by unzipping the model package: {model_package_dir}"
            )

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if not mpks:
            raise FileNotFoundError(
                f"no MPK named nemotron_3_5_asr_streaming_0_6b_80ms_<build>_mpk.tar.gz in {model_package_dir}"
            )

        if len(mpks) > 1:
            raise ValueError(f"expected one encoder MPK, found {', '.join(str(path) for path in mpks)}")

        if not mpks[0].is_file() or not mpks[0].match("nemotron_3_5_asr_streaming_0_6b_80ms_?*_mpk.tar.gz"):
            raise ValueError(f"not a Nemotron 3.5 ASR Streaming 80 ms MPK: {mpks[0]}")

        runtime_dir = model_package_dir / "model"
        names = ["runtime_config.json", "processor_config.json", "frontend.npz", "tokenizer.json"]
        names += [f"{name}_cpu_int8.onnx" for name in cls.CPU_GRAPHS]
        missing = [name for name in names if not (runtime_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{runtime_dir} is missing {', '.join(missing)}")

        return mpks[0], runtime_dir

    @classmethod
    def _load_assets(cls, package: Path) -> tuple[dict[str, Any], dict[str, int], np.ndarray, np.ndarray, Any]:
        config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        if config["sample_rate"] != cls.SAMPLE_RATE_HZ:
            raise ValueError(f"runtime_config.json is for {config['sample_rate']} Hz audio, not {cls.SAMPLE_RATE_HZ}")

        prompts = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))["prompt_dictionary"]
        with np.load(package / "frontend.npz") as data:
            filters, window = data["mel_filters"], data["window"]
        tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))

        return config, prompts, filters, window, tokenizer

    @classmethod
    def _load_cpu_decoder(cls, package: Path) -> tuple[Any, Any]:
        sessions = []
        for name in cls.CPU_GRAPHS:
            options = ort.SessionOptions()
            # The predictor and the joiner run once per token and per frame.
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1

            sessions.append(
                ort.InferenceSession(
                    str(package / f"{name}_cpu_int8.onnx"), options, providers=["CPUExecutionProvider"]
                )
            )

        return sessions[0], sessions[1]

    @staticmethod
    def _build_encoder_graph(mpk: Path) -> tuple[Any, Any]:
        options = pyneat.ModelOptions()
        terminal = pyneat.InferenceTerminalPolicy()
        terminal.mla_only = True
        options.inference_terminal = terminal
        model = pyneat.Model(mpk, options)

        graph = pyneat.Graph("speech_encoder")
        ingress = pyneat.InputOptions()
        ingress.payload_type = pyneat.PayloadType.Tensor
        ingress.format = pyneat.Format.BF16

        graph.add(pyneat.nodes.input("features", ingress))
        graph.add(model.inference())
        graph.add(pyneat.nodes.output("encoded"))

        return model, graph

    def _shared_zero_states(self) -> tuple[dict[str, Any], list[Any]]:
        """Allocates one zero BF16 arena and returns a view per encoder input."""
        # Each fresh state starts on its own page of the one zero allocation the fresh states share.
        alignment = 4096
        sizes = [-(-port["bytes"] // alignment) * alignment for port in self.config["inputs"]]
        arena = pyneat.Tensor.from_numpy(np.zeros(sum(sizes), np.uint8), copy=True, memory=pyneat.TensorMemory.EV74)

        zero_states, samples, offset = {}, [], 0
        for port, size in zip(self.config["inputs"], sizes, strict=True):
            holder = pyneat.Sample()
            holder.tensor = arena
            tensor = holder.tensor
            tensor.dtype = pyneat.TensorDType.BFloat16
            tensor.shape = port["shape"]
            tensor.strides_bytes = []
            tensor.byte_offset = offset

            zero_states[port["name"]] = tensor
            samples.append(holder)
            offset += size

        return zero_states, samples

    def _chunk_inputs(self, padded: np.ndarray, index: int) -> dict[str, Any]:
        config = self.config
        mask_config, bias_config = config["subsampling_mask"], config["attention_bias"]
        chunk_frames, history_frames = config["chunk_frames"], config["history_frames"]

        mask = np.ones((1, mask_config["rows"], 1, 1), np.float32)
        if index == 0:
            mask[:, mask_config["first_chunk_zero_rows"]] = 0

        # The key slots earlier chunks have not filled yet come first.
        empty_slots = history_frames - min(index * chunk_frames, history_frames)
        bias = np.zeros((1, chunk_frames, bias_config["width"], 1), np.float32)
        bias[:, :, :empty_slots] = bias_config["masked_score"]

        return {
            config["features_input"]: self.tensor(padded),
            mask_config["input"]: self.tensor(mask),
            bias_config["input"]: self.tensor(bias),
        }

    def _update_cache(self, inputs: dict[str, Any], features: np.ndarray, outputs: dict[str, Any]) -> None:
        # The first subsampling convolution keeps the last mel frame with its channel padding.
        feature_state = self.config["feature_state"]
        left = feature_state["left_padding"]
        right = feature_state["width"] - left - self.config["mel_bins"]
        last_frame = np.pad(features[:, -1:, None, :], ((0, 0), (0, 0), (0, 0), (left, right)))
        inputs[feature_state["input"]] = self.tensor(last_frame.transpose(0, 2, 3, 1))

        for output, name in self.config["state_feedback"].items():
            inputs[name] = outputs[output]


@dataclass
class RecordingState:
    """Encoder inputs and decoder history for the next window of one recording."""

    encoder_inputs: dict[str, Any]
    decoder: _Decoder
    window_index: int = 0


class _Decoder:
    """Greedy RNN-T decoding of one recording."""

    def __init__(self, predictor: Any, joiner: Any, config: dict[str, Any]) -> None:
        self.predictor, self.joiner = predictor, joiner
        self.blank_token_id = config["blank_token_id"]
        self.max_symbols_per_step = config["max_symbols_per_step"]

        self.tokens: list[int] = []
        self.hidden = np.zeros((config["decoder_layers"], 1, config["decoder_hidden_size"]), np.float32)
        self.cell = self.hidden.copy()

        self.predict(self.blank_token_id)

    def predict(self, token: int) -> None:
        self.prediction, self.hidden, self.cell = self.predictor.run(
            None, {"token": np.array([[token]], np.int64), "hidden": self.hidden, "cell": self.cell}
        )

    def step(self, encoded: np.ndarray) -> None:
        """Decodes one chunk's frames, (1, frames, size), until blank or the per-frame symbol limit."""
        for frame in range(encoded.shape[1]):
            for _ in range(self.max_symbols_per_step):
                inputs = {"encoder_frame": encoded[:, frame : frame + 1], "predictor_output": self.prediction}
                token = int(self.joiner.run(None, inputs)[0].argmax())
                if token == self.blank_token_id:
                    break

                self.tokens.append(token)
                self.predict(token)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--audio", type=Path, required=True, help="mono 16 kHz 16-bit PCM WAV file")
    parser.add_argument(
        "--language", help="language prompt from processor_config.json, or auto for automatic selection"
    )
    args = parser.parse_args(argv)

    try:
        _, runtime_dir = Nemotron_3_5_AsrStreaming_0_6b_80ms._find_package_files(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.overrides = {} if args.language is None else {"language": args.language}
    if args.language is not None:
        prompts = json.loads((runtime_dir / "processor_config.json").read_text(encoding="utf-8"))
        if args.language not in prompts["prompt_dictionary"]:
            parser.error(f"unknown language prompt {args.language!r}, see processor_config.json")

    return args


def _read_audio(audio_path: Path) -> np.ndarray:
    with wave.open(str(audio_path), "rb") as stream:
        channels, width = stream.getnchannels(), stream.getsampwidth()
        rate, frames = stream.getframerate(), stream.getnframes()
        sample_rate = Nemotron_3_5_AsrStreaming_0_6b_80ms.SAMPLE_RATE_HZ
        if (channels, width, rate) != (1, 2, sample_rate):
            raise ValueError(
                f"{audio_path}: expected mono 16-bit PCM at {sample_rate} Hz, "
                f"got {channels} ch, {width * 8}-bit, {rate} Hz"
            )

        return np.frombuffer(stream.readframes(frames), dtype="<i2").astype(np.float32) / 32768.0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    audio = _read_audio(args.audio)

    transcript = ""
    with Nemotron_3_5_AsrStreaming_0_6b_80ms(args.model_package_dir) as transcriber:
        for text in transcriber.transcribe(audio, **args.overrides):
            transcript = text

    print(transcript)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
