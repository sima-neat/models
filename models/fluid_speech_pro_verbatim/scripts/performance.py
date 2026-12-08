"""Measure how fast the Fluid Speech Pro Verbatim package transcribes FLEURS English test speech on a DevKit.

Usage: PYTHONPATH=tools python performance.py --mpk <encoder archive> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory>

model_inputs.fleurs selects the recordings, the first of the test split that hold 30 s of speech, and
model_report.speech_performance times them and writes the report, as for every speech model: RTFx, the seconds of audio
transcribed per second, and the latency of one window with the share of its features, encoder call and decoding.

Transcriber runs each recording: the log-mel frontend, one encoder call per window through the Model API, and
the INT8 predictor and joiner on the CPU. It is the same code as in accuracy.py, and tests/test_speech_models.py
fails when the two differ. Core's MLA layer and stage stats come from a separate Model.benchmark run on Core's
own inputs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs import fleurs
from model_report import speech_performance
from model_report.speech_transcript import StageClock, Step

DATASET = "fleurs-en-us-test"

# From here to runtime_directory, the code that runs the model is the same as in accuracy.py.

# Added inside the logarithm and to the standard deviation, as transformers' ParakeetFeatureExtractor does.
LOG_GUARD = np.float32(2**-24)
NORMALIZATION_EPSILON = np.float32(1e-5)
# How long one encoder call may take before the run stops with an error.
ENCODER_TIMEOUT_MS = 60000
# ONNX Runtime threads inside one operator of the predictor and the joiner, which run once per token.
CPU_THREADS = 2


def log_mel(audio: np.ndarray, frontend: dict) -> np.ndarray:
    """Normalized log-mel features of one window, as transformers' ParakeetFeatureExtractor computes them.

    `frontend` holds the feature extractor's settings from processor_config.json with the `mel_filters` and
    `window` arrays of frontend.npz. Returns (1, frames, mel bins), one frame per hop of audio.
    """
    from scipy.fft import rfft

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
    features = np.log(power @ frontend["mel_filters"].T + LOG_GUARD)[: len(audio) // hop]
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, ddof=1, keepdims=True)
    return ((features - mean) / (std + NORMALIZATION_EPSILON)).astype(np.float32)[None]


def window_bounds(config: dict, index: int, total_samples: int) -> tuple[int, int, int]:
    """First sample, first new sample, and end of window `index` of a recording of `total_samples`."""
    rate = config["sample_rate"]
    target = index * config["chunk_seconds"] * rate
    start = max(0, target - config["left_seconds"] * rate)
    end = min(total_samples, target + (config["chunk_seconds"] + config["right_seconds"]) * rate)
    return start, target, end


def encoder_inputs(config: dict, features: np.ndarray) -> dict[str, np.ndarray]:
    """The encoder's three inputs for one window's features: the features padded to the fixed length, and the
    masks and attention bias that mark the padding. Matches surgery.padding_inputs."""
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


class Decoder:
    """Greedy token-and-duration decoding that keeps the predictor state and carries a duration that runs past
    one window into the next."""

    def __init__(self, predictor: Any, joiner: Any, config: dict) -> None:
        self.predictor, self.joiner, self.config = predictor, joiner, config
        self.tokens: list[int] = []
        self.hidden = np.zeros(config["predictor_state_shape"], np.float32)
        self.cell = self.hidden.copy()
        self.skip = 0
        self.predict(config["blank_token_id"])

    def predict(self, token: int) -> None:
        self.prediction, self.hidden, self.cell = self.predictor.run(
            None, dict(token=np.array([[token]], np.int64), hidden=self.hidden, cell=self.cell)
        )

    def step(self, encoded: np.ndarray) -> None:
        frame = self.skip
        while frame < encoded.shape[1]:
            advance = 1
            for _ in range(self.config["max_symbols_per_step"]):
                values = self.joiner.run(
                    None, dict(encoder_frame=encoded[:, frame : frame + 1], predictor_output=self.prediction)
                )
                token = int(values[0].argmax())
                duration = int(values[1].argmax())
                if token != self.config["blank_token_id"]:
                    self.tokens.append(token)
                    self.predict(token)
                if duration or token == self.config["blank_token_id"]:
                    advance = max(1, duration)
                    break
            frame += advance
        self.skip = max(0, frame - encoded.shape[1])


class Transcriber:
    """The loaded package: one encoder Model and its runner, the CPU graphs, the tokenizer and the frontend.
    Call transcribe() for each recording."""

    def __init__(self, mpk: Path, package: Path) -> None:
        import onnxruntime as ort
        import pyneat
        from tokenizers import Tokenizer

        self.pyneat = pyneat
        package = Path(package)
        self.config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        self.frontend = load_frontend(package)
        self.tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        self.predictor, self.joiner = (
            ort.InferenceSession(str(package / f"{name}_cpu_int8.onnx"), options, providers=["CPUExecutionProvider"])
            for name in ("predictor", "joiner")
        )
        self.model = pyneat.Model(str(mpk))
        self.runner = None

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()

    def __enter__(self) -> Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def encode(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """One window through the encoder: FP32 arrays in, the (1, rows, size) FP32 `encoded` array out. The
        package casts to and from BF16 itself."""
        pyneat = self.pyneat
        # Neat uses HWC as the axis semantic for both HWC and batched NHWC tensors.
        tensors = [
            pyneat.Tensor.from_numpy(
                np.ascontiguousarray(inputs[port["name"]], dtype=np.float32), copy=True, layout=pyneat.TensorLayout.HWC
            )
            for port in self.config["inputs"]
        ]
        if self.runner is None:
            run_options = pyneat.RunOptions()
            run_options.output_memory = pyneat.OutputMemory.Owned
            self.runner = self.model.build(tensors, run_options=run_options)
        outputs = self.runner.run(tensors, timeout_ms=ENCODER_TIMEOUT_MS)
        if len(outputs) != len(self.config["outputs"]):
            raise RuntimeError(
                f"the encoder returned {len(outputs)} tensors within {ENCODER_TIMEOUT_MS} ms, "
                f"expected {len(self.config['outputs'])}"
            )
        return encoded_rows(self.config, outputs[0].to_numpy(copy=False))

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield a Step after each window: the text so far, which gains the text of the window's chunk of new
        audio, and the seconds the window's features, encoder call and decoding took."""
        clock = StageClock()
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono PCM samples")
        config = self.config
        samples_per_row = config["hop_length"] * config["subsampling_factor"]
        chunk_samples = config["chunk_seconds"] * config["sample_rate"]
        decoder = Decoder(self.predictor, self.joiner, config)
        for index in range(math.ceil(len(audio) / chunk_samples)):
            start, target, end = window_bounds(config, index, len(audio))
            raw = audio[start:end]
            # The last window of a recording may hold too few samples to normalize.
            raw = np.pad(raw, (0, max(0, 2 * config["hop_length"] - len(raw))))
            features = log_mel(raw, self.frontend)
            clock.mark("features")
            encoded = self.encode(encoder_inputs(config, features))
            clock.mark("encoder")
            first = (target - start) // samples_per_row
            # The rows past the window's last feature frame are padding, which the encoder leaves undefined.
            valid_rows = math.ceil(features.shape[1] / config["subsampling_factor"])
            rows = min(chunk_samples // samples_per_row, valid_rows - first)
            decoder.step(encoded[:, first : first + rows])
            yield clock.step(self.tokenizer.decode(decoder.tokens, skip_special_tokens=True))


def load_frontend(package: Path) -> dict:
    """The feature extractor's settings from processor_config.json with the arrays of frontend.npz."""
    settings = json.loads((Path(package) / "processor_config.json").read_text(encoding="utf-8"))["feature_extractor"]
    with np.load(Path(package) / "frontend.npz") as arrays:
        return {**settings, "mel_filters": arrays["mel_filters"], "window": arrays["window"]}


def encoded_rows(config: dict, values: np.ndarray) -> np.ndarray:
    """One encoder output as a finite float32 array of its declared shape."""
    shape = config["outputs"][0]["shape"]
    encoded = np.array(values, dtype=np.float32)
    if encoded.size != math.prod(shape):
        raise RuntimeError(f"the encoder returned {encoded.shape}, which does not hold the declared {shape}")
    if not np.isfinite(encoded).all():
        raise RuntimeError("the encoder returned nonfinite values")
    return encoded.reshape(shape)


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


def measure_mla_stats(mpk: Path) -> tuple[dict, dict]:
    """Core's MLA layer and stage stats for one MPK, in the shape Core saves them. Their throughput is not the
    model's, so Core's default run serves."""
    import pyneat

    options = pyneat.BenchmarkOptions()
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    report = pyneat.Model(str(mpk)).benchmark(options)
    layer_stats, stage_stats = report.mla_layer_stats, report.mla_stage_stats
    layers = [
        {"stage_index": layer.stage_index, "name": layer.name, "latency_us": layer.latency_us}
        for layer in layer_stats.layers
    ]
    stages = [{"stage_index": stage.stage_index, "latency_us": stage.latency_us} for stage in stage_stats.stages]
    return {"status": layer_stats.status, "layers": layers}, {"status": stage_stats.status, "stages": stages}


def pipeline_description(config: dict) -> str:
    """What the package runs on each recording, with the window runtime_config.json gives."""
    left, chunk, right = (config[f"{part}_seconds"] for part in ("left", "chunk", "right"))
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the encoder through the "
        f"Model API in {left + chunk + right} s windows ({left} s past + {chunk} s new + {right} s lookahead), "
        "and the INT8 predictor and joiner on the CPU."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--resources", type=Path, help="package resources; the runtime files sit beside the archive")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    mpk = Path(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    dataset = Path(dataset_dir)

    recordings = fleurs.performance_recordings(dataset)
    audio = [fleurs.read_audio(dataset, recording) for recording in recordings]
    layer_stats, stage_stats = measure_mla_stats(mpk)
    with Transcriber(mpk, package) as transcriber:
        measured = speech_performance.measure_transcription(
            transcriber.transcribe, audio, sample_rate=fleurs.SAMPLE_RATE
        )
        report = speech_performance.report(
            measured,
            {"model": transcriber.model},
            recordings=[recording.filename for recording in recordings],
            pipeline=pipeline_description(transcriber.config),
            mla_layer_stats={"model": layer_stats},
            mla_stage_stats={"model": stage_stats},
        )
    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
