"""Measure how fast Nemotron 3.5 ASR Streaming transcribes FLEURS English test speech on a DevKit.

Usage: PYTHONPATH=tools python performance.py --mpk encoder_mpk.tar.gz \
    --dataset fleurs-en-us-test=extracted-dataset --output results

model_inputs.fleurs selects the recordings, the first of the test split that hold 30 s of speech, and
model_report.speech_performance times them and writes the report, as for every speech model: RTFx, the seconds of audio
transcribed per second, and the latency of one chunk with the share of its features, encoder call and decoding.

Transcriber runs each recording: log-mel extraction, one encoder call per chunk and the INT8 predictor and joiner
on the CPU, with the en-US prompt the accuracy stage uses. The encoder runs through a hand-built Graph, because
its state tensors then stay BF16 on the device between chunks. It is the same code as in accuracy.py, and
tests/test_speech_models.py fails when the two differ. Core records no execution plan for the Graph route and
its Model.benchmark cannot run this encoder, so the report says so in place of the plan and of the MLA stats.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs import fleurs
from model_report import speech_performance
from model_report.speech_transcript import StageClock, Step

DATASET = "fleurs-en-us-test"
PROMPT_LANGUAGE = "en-US"  # same as accuracy.PROMPT_LANGUAGE, so both stages run the model with one prompt
# A Model's plan describes the route Model.build takes, with float32 cast stages this benchmark never runs, and
# Core exports no plan for the hand-built Graph that does run.
EXECUTION_PLAN_UNAVAILABLE = "Core cannot export a Model execution plan for this inference-only Graph route"
# Core profiles MLA layers and stages through Model.benchmark. That route fails for this encoder with
# "tensor-set envelope exceeds GStreamer's memory-slot limit", because its tensor set holds the cache tensors.
MLA_STATS_UNAVAILABLE = "unavailable: Model.benchmark cannot carry this encoder's cache tensors"

# From here to runtime_directory, the code that runs the model is the same as in accuracy.py.

# The rate runtime_config.json's sample_rate names; Transcriber checks the two agree.
SAMPLE_RATE = 16000
# Added to the mel energies before the logarithm, as transformers' NemotronAsrStreamingFeatureExtractor does.
LOG_ZERO_GUARD = np.float32(2**-24)
# Each fresh state starts on its own page of the one zero allocation the fresh states share.
ZERO_STATE_ALIGNMENT_BYTES = 4096
# How long one encoder call may take before Transcriber gives up on the DevKit.
ENCODER_TIMEOUT_MS = 60000
# ONNX Runtime threads of the predictor and the joiner, which run once per token and per frame.
CPU_THREADS = 2
CPU_GRAPHS = ("predictor", "joiner")


def log_mel(audio: np.ndarray, filters: np.ndarray, window: np.ndarray, frontend: dict, *, center: bool) -> np.ndarray:
    """Log-mel features of one audio window, (1, frames, mel bins), as the upstream feature extractor computes them.

    `frontend` is runtime_config.json's entry: n_fft, hop_length, win_length and preemphasis. A recording's first
    window is centered, with half a transform of zeros on each side; a later window starts half a transform before
    its first frame and is taken as it is.
    """
    from scipy.fft import rfft

    n_fft, hop_length = frontend["n_fft"], frontend["hop_length"]
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < 2:
        raise ValueError(f"an audio window needs at least two samples, found {len(audio)}")
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(frontend["preemphasis"]) * audio[:-1]))
    if center:
        emphasized = np.pad(emphasized, (n_fft // 2, n_fft // 2))
    if len(emphasized) < n_fft:
        raise ValueError(f"an audio window of {len(emphasized)} samples is shorter than the {n_fft}-point transform")
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, n_fft)[::hop_length]
    window_padding = (n_fft - frontend["win_length"]) // 2
    spectrum = rfft(frames * np.pad(window, (window_padding, window_padding)), axis=-1)
    energies = np.sqrt(spectrum.real**2 + spectrum.imag**2) ** 2
    features = np.log(energies @ filters.T + LOG_ZERO_GUARD)
    valid_frames = len(audio) // hop_length if center else len(features)
    return features[:valid_frames].astype(np.float32)[None]


def bf16_bits(value: np.ndarray) -> np.ndarray:
    """Float32 values rounded to nearest-even BF16, as uint16."""
    bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def cpu_session(path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Decoder:
    """Greedy RNN-T decoding of one recording. The predictor runs only after a token, and its output is kept
    until the next one."""

    def __init__(self, predictor: Any, joiner: Any, config: dict) -> None:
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
        """Decode one chunk's frames, (1, frames, size): tokens of a frame until blank or the per-frame limit."""
        for frame in range(encoded.shape[1]):
            for _ in range(self.max_symbols_per_step):
                inputs = {"encoder_frame": encoded[:, frame : frame + 1], "predictor_output": self.prediction}
                token = int(self.joiner.run(None, inputs)[0].argmax())
                if token == self.blank_token_id:
                    break
                self.tokens.append(token)
                self.predict(token)


class Transcriber:
    """Own one encoder Run and one language prompt. Call transcribe() for each independent recording."""

    def __init__(self, mpk: Path, package: Path, language: str) -> None:
        import pyneat as pn

        self.pn = pn
        package = Path(package)
        self.load_package(package)
        self.language_prompt = self.prompt_index(language)
        self.predictor, self.joiner = (cpu_session(package / f"{name}_cpu_int8.onnx") for name in CPU_GRAPHS)
        options = pn.ModelOptions()
        terminal = pn.InferenceTerminalPolicy()
        terminal.mla_only = True
        options.inference_terminal = terminal
        self.model = pn.Model(Path(mpk), options)
        self.graph = pn.Graph("speech_encoder")
        ingress = pn.InputOptions()
        ingress.payload_type = pn.PayloadType.Tensor
        ingress.format = pn.Format.BF16
        self.graph.add(pn.nodes.input("features", ingress))
        self.graph.add(self.model.inference())
        self.graph.add(pn.nodes.output("encoded"))
        self.run = None
        self.zero_states = self.shared_zero_states()

    def load_package(self, package: Path) -> None:
        """Read the runtime files beside the encoder: its sizes, the language prompts, the mel filters and the
        tokenizer."""
        from tokenizers import Tokenizer

        self.config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        if self.config["sample_rate"] != SAMPLE_RATE:
            raise ValueError(f"runtime_config.json is for {self.config['sample_rate']} Hz audio, not {SAMPLE_RATE}")
        processor = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))
        self.prompts = processor["prompt_dictionary"]
        with np.load(package / "frontend.npz") as data:
            self.filters, self.window = data["mel_filters"], data["window"]
        self.tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))

    def prompt_index(self, language: str) -> int:
        """Where a language's prompt, such as "en-US" or "auto", sits in the encoder's one-hot language input."""
        if language not in self.prompts:
            raise ValueError(f"unknown language prompt {language!r}; processor_config.json lists the prompts")
        return self.prompts[language]

    def shared_zero_states(self) -> dict[str, Any]:
        """A zero BF16 tensor for every encoder input, all views of one allocation.

        A recording starts from zero states, and the Sample API copies a tensor's descriptor while keeping its
        storage, so the many states of a first call cost one allocation.
        """
        pn = self.pn
        alignment = ZERO_STATE_ALIGNMENT_BYTES
        sizes = [-(-port["bytes"] // alignment) * alignment for port in self.config["inputs"]]
        arena = pn.Tensor.from_numpy(np.zeros(sum(sizes), np.uint8), copy=True, memory=pn.TensorMemory.EV74)
        # The samples keep the views alive for as long as the transcriber uses them.
        self.zero_samples = []
        zero_states, offset = {}, 0
        for port, size in zip(self.config["inputs"], sizes, strict=True):
            holder = pn.Sample()
            holder.tensor = arena
            tensor = holder.tensor
            tensor.dtype = pn.TensorDType.BFloat16
            tensor.shape = port["shape"]
            tensor.strides_bytes = []
            tensor.byte_offset = offset
            zero_states[port["name"]] = tensor
            self.zero_samples.append(holder)
            offset += size
        return zero_states

    def close(self) -> None:
        if self.run is not None:
            self.run.close()

    def __enter__(self) -> Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def tensor(self, value: np.ndarray) -> Any:
        tensor = self.pn.Tensor.from_numpy(bf16_bits(value), copy=True, memory=self.pn.TensorMemory.EV74)
        tensor.dtype = self.pn.TensorDType.BFloat16
        return tensor

    def encode(self, inputs: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one encoder call; return `encoded` as float32 and every output tensor by name, still BF16."""
        ordered = [inputs[port["name"]] for port in self.config["inputs"]]
        if self.run is None:
            options = self.pn.RunOptions()
            options.output_memory = self.pn.OutputMemory.ZeroCopy
            # The preflight pushes the build's tensors through the encoder once to validate them, which would
            # run a recording's first chunk twice. A first call that fails still raises, in run() below.
            options.startup_preflight = False
            self.run = self.graph.build(ordered, options)
        tensors = self.run.run(ordered, ENCODER_TIMEOUT_MS)
        if len(tensors) != len(self.config["outputs"]):
            raise RuntimeError(f"the encoder returned {len(tensors)} tensors, expected {len(self.config['outputs'])}")
        outputs = dict(zip((port["name"] for port in self.config["outputs"]), tensors, strict=True))
        holder = self.pn.Sample()
        holder.tensor = outputs[self.config["encoded_output"]]
        words = holder.tensor
        words.dtype = self.pn.TensorDType.UInt16
        encoded = (words.to_numpy().astype(np.uint32) << 16).view(np.float32).copy()
        if not np.isfinite(encoded).all():
            raise RuntimeError("the encoder returned non-finite features")
        return encoded, outputs

    def audio_window(self, index: int) -> tuple[int, int]:
        """The first sample and the sample count of the audio a recording's call `index` reads.

        The first call reads from sample 0 up to the last sample its last frame's window touches. A later call
        starts half a transform before its first frame and reads its frames' hops plus one window, as
        transformers' NemotronAsrStreamingProcessor sizes its streaming chunks.
        """
        config, frontend = self.config, self.config["frontend"]
        hop_length, win_length = frontend["hop_length"], frontend["win_length"]
        if index == 0:
            return 0, (config["first_mel_frames"] - 1) * hop_length + win_length // 2
        first_frame = config["first_mel_frames"] + (index - 1) * config["mel_frames"]
        return first_frame * hop_length - frontend["n_fft"] // 2, config["mel_frames"] * hop_length + win_length

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield a Step after each chunk of a recording, starting from fresh encoder states: the text so far, and
        the seconds the chunk's features, encoder call and decoding took."""
        clock = StageClock()
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono PCM samples")
        config = self.config
        mask_config, bias_config, feature_state = (
            config["subsampling_mask"],
            config["attention_bias"],
            config["feature_state"],
        )
        mel_bins, chunk_frames, history_frames = config["mel_bins"], config["chunk_frames"], config["history_frames"]
        feature_state_padding = (
            feature_state["left_padding"],
            feature_state["width"] - feature_state["left_padding"] - mel_bins,
        )
        decoder = Decoder(self.predictor, self.joiner, config)
        states = dict(self.zero_states)
        one_hot = np.zeros((1, 1, config["language"]["prompts"]), np.float32)
        one_hot[..., self.language_prompt] = 1
        states[config["language"]["input"]] = self.tensor(one_hot)
        index = 0
        while len(audio):
            first = index == 0
            start, size = self.audio_window(index)
            if start >= len(audio):
                break
            available = min(size, len(audio) - start)
            # At lookahead 0 the second window starts before sample 0, where upstream's centered padding is zeros.
            leading_zeros = max(-start, 0)
            samples = np.pad(audio[start + leading_zeros : start + size], (leading_zeros, size - available))
            frame_count = config["first_mel_frames"] if first else config["mel_frames"]
            features = log_mel(samples, self.filters, self.window, config["frontend"], center=first)[:, :frame_count]
            # Every call takes mel_frames frames, so a recording's shorter first chunk starts with zero frames.
            padded = np.pad(features, ((0, 0), (config["mel_frames"] - frame_count, 0), (0, 0)))
            clock.mark("features")
            mask = np.ones((1, mask_config["rows"], 1, 1), np.float32)
            if first:
                mask[:, mask_config["first_chunk_zero_rows"]] = 0
            # The key slots earlier chunks have not filled yet come first.
            empty_slots = history_frames - min(index * chunk_frames, history_frames)
            bias = np.zeros((1, chunk_frames, bias_config["width"], 1), np.float32)
            bias[:, :, :empty_slots] = bias_config["masked_score"]
            states.update(
                {
                    config["features_input"]: self.tensor(padded),
                    mask_config["input"]: self.tensor(mask),
                    bias_config["input"]: self.tensor(bias),
                }
            )

            encoded, outputs = self.encode(states)

            # The first subsampling convolution's state is the chunk's last feature frame with its padding.
            last_frame = np.pad(features[:, -1:, None, :], ((0, 0), (0, 0), (0, 0), feature_state_padding))
            states[feature_state["input"]] = self.tensor(last_frame.transpose(0, 2, 3, 1))
            for output, name in config["state_feedback"].items():
                states[name] = outputs[output]
            clock.mark("encoder")
            decoder.step(encoded)
            yield clock.step(self.tokenizer.decode(decoder.tokens, skip_special_tokens=True))
            index += 1
            if available < size:
                break


def runtime_directory(mpk: Path, resources: Path | None = None) -> Path:
    """The folder holding runtime_config.json and the CPU models.

    The accuracy runner passes it as --resources. The performance runner passes the model's pinned resources there
    instead, and the compiled runtime files sit beside the encoder archive.
    """
    roots = [Path(resources)] if resources else []
    roots.append(Path(mpk).parent)
    for root in roots:
        for candidate in (root, root / "model"):
            if (candidate / "runtime_config.json").is_file():
                return candidate
    raise FileNotFoundError(f"runtime_config.json is in none of {', '.join(str(root) for root in roots)}")


def pipeline_description(config: dict) -> str:
    """What the package runs on each recording, with the chunk runtime_config.json gives."""
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the BF16 encoder in "
        f"{config['chunk_ms']} ms cached chunks with the {PROMPT_LANGUAGE} language prompt, and the INT8 "
        "predictor and joiner on the CPU."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--resources", type=Path, help="package resources; defaults to the encoder's directory")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=extracted-dataset")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    mpk = Path(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=directory")
    dataset = Path(dataset_dir)

    recordings = fleurs.performance_recordings(dataset)
    audio = [fleurs.read_audio(dataset, recording) for recording in recordings]
    with Transcriber(mpk, package, PROMPT_LANGUAGE) as transcriber:
        measured = speech_performance.measure_transcription(
            transcriber.transcribe, audio, sample_rate=fleurs.SAMPLE_RATE
        )
        report = speech_performance.report(
            measured,
            {"model": speech_performance.ModelWithoutExecutionPlan(EXECUTION_PLAN_UNAVAILABLE)},
            recordings=[recording.filename for recording in recordings],
            pipeline=pipeline_description(transcriber.config),
            mla_layer_stats={"model": {"status": MLA_STATS_UNAVAILABLE, "layers": []}},
            mla_stage_stats={"model": {"status": MLA_STATS_UNAVAILABLE, "stages": []}},
        )
        report.evidence["encoder-run.json"] = json.loads(transcriber.run.json())
    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
