"""Measure Nemotron 3.5 ASR Streaming's word and character error rates on FLEURS English test and LibriSpeech
test-other, and its character error rate on FLEURS Japanese test, with its MPK on a Modalix board.

Usage: PYTHONPATH=tools python accuracy.py --mpk model=encoder_mpk.tar.gz --resources package \
    --dataset fleurs-en-us-test=extracted-dataset --dataset librispeech-val=extracted-dataset \
    --dataset fleurs-ja-jp-test=extracted-dataset --output results [--limit 1000]

Transcribes the recordings of each split in filename order with the dataset's language prompt, each from fresh
encoder states, and scores the transcripts against the dataset's own transcriptions, as every speech model does:
model_inputs.fleurs and model_inputs.librispeech read the recordings, model_report.speech_accuracy runs them, and
model_report.speech_error_rates gives the word and character error rates with the shared English normalization
and the word error rate as written, and for Japanese, which is written without spaces, the character error rate
alone. --limit caps each dataset at a seeded sample, and a dataset with fewer recordings is scored whole. FLEURS
Japanese is capped at DATASET_SAMPLES's seeded sample of its own, which keeps the job within its time limit.

Transcriber runs the model: log-mel features, the cached BF16 encoder and the INT8 CPU decoder. The encoder runs
through a hand-built Graph with BF16 tensor input and accelerator-only inference, because its state tensors then
stay BF16 on the device between chunks: each state output is the next call's input, without a cast or a copy on
the CPU. Every size comes from runtime_config.json, which scripts/surgery.py writes and scripts/compile.py
completes with the encoder's tensors. performance.py runs the model with the same code, and
tests/test_speech_models.py fails when the two differ.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import model_report
import numpy as np
from model_inputs import fleurs, librispeech, subset
from model_report import speech_accuracy, speech_error_rates
from model_report.speech_transcript import StageClock, Step

# The reader of each dataset model.yaml declares, by the dataset's name. FLEURS Japanese has the FLEURS layout.
DATASETS: dict[str, ModuleType] = {
    "fleurs-en-us-test": fleurs,
    "librispeech-val": librispeech,
    "fleurs-ja-jp-test": fleurs,
}
# The prompt the Transcriber opens with and performance.py runs with, one of processor_config.json's
# prompt_dictionary; score() switches it to each dataset's.
PROMPT_LANGUAGE = "en-US"
PROMPT_LANGUAGES = {"fleurs-en-us-test": "en-US", "librispeech-val": "en-US", "fleurs-ja-jp-test": "ja-JP"}
# A dataset's own cap, below --limit. FLEURS Japanese whole is 2.4 hours of audio, about 19 minutes on a DevKit,
# which would take the benchmark job past its 45: a seeded 200 of its 650 recordings take about 6.
DATASET_SAMPLES = {"fleurs-ja-jp-test": 200}
# The language of each dataset's references, which the shared normalization and the choice of metrics need.
TRANSCRIPT_LANGUAGES = {"fleurs-en-us-test": "en", "librispeech-val": "en", "fleurs-ja-jp-test": "ja"}

# From here to runtime_directory, the code that runs the model is the same as in performance.py.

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
            samples = np.pad(audio[start : start + size], (0, size - available))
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


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def parse_datasets(values: list[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    """Each --dataset as <name>=<directory>, for the names model.yaml declares, each at most once."""
    datasets: dict[str, Path] = {}
    for value in values:
        name, separator, directory = value.partition("=")
        if name not in DATASETS or not separator:
            parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(DATASETS)}, not {value!r}")
        if name in datasets:
            parser.error(f"--dataset names {name} twice")
        datasets[name] = Path(directory)
    return datasets


def score(
    transcriber: Any, name: str, dataset: Path, limit: int | None
) -> tuple[dict[str, Any], list[tuple[Any, str]]]:
    """One dataset's report entry, and each scored recording with its transcript.

    `transcriber` is a Transcriber, or fp32_baseline_accuracy.py's FP32Transcriber with the same transcribe().
    It runs with the dataset's language prompt from here on.
    """
    reader = DATASETS[name]
    prompt = PROMPT_LANGUAGES[name]
    transcriber.language_prompt = transcriber.prompt_index(prompt)
    available = reader.recordings(dataset)
    # --limit caps each dataset, and one with fewer recordings is scored whole, so FLEURS stays whole beside a
    # capped LibriSpeech. A dataset with a cap of its own takes the smaller of the two.
    caps = [cap for cap in (limit, DATASET_SAMPLES.get(name)) if cap is not None]
    recordings = subset.sample(available, min(*caps, len(available)) if caps else None)
    audio = (reader.read_audio(dataset, recording) for recording in recordings)
    transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
        transcriber.transcribe, audio, total=len(recordings)
    )
    references = [recording.transcription for recording in recordings]
    entry = {
        "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGES[name]),
        "split": reader.SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": len(available),
        "details": {"language": prompt, "inference_seconds": round(inference_seconds, 1)},
    }
    return entry, list(zip(recordings, transcripts, strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the build's output folder; defaults to the MPK's folder")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="measure a seeded sample of this many recordings of each dataset")
    args = parser.parse_args(argv)
    datasets = parse_datasets(args.dataset, parser)
    if args.limit is not None and args.limit < 1:
        # Before the model loads, where subset.sample would raise after it.
        parser.error("--limit must be at least 1")
    mpk = parse_mpks(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)

    with Transcriber(mpk, package, PROMPT_LANGUAGE) as transcriber:
        results = {name: score(transcriber, name, dataset, args.limit)[0] for name, dataset in datasets.items()}
    report = model_report.from_accuracy(results)
    report.save(args.output)
    measured = report.document["datasets"]
    print(
        json.dumps(
            {
                name: {metric: round(value, 4) for metric, value in result["metrics"].items()}
                for name, result in measured.items()
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
