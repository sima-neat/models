"""Measure BlueV3 on English FLEURS prompts from phoneme IDs to peak-limited 44.1 kHz PCM.

Latency times one request at a time. Throughput overlaps CPU preparation, denoising and decoding,
counting only complete requests and their valid audio in the timed interval. The phoneme IDs come
from the external BlueTTS front end. Core also measures each component in isolation.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import model_report
import numpy as np
from model_inputs import fleurs

# Shared synthesis

SAMPLE_RATE = 44100
SAMPLES_PER_FRAME = 3072
CHANNELS = 144
STEPS = 8
IN_FLIGHT = 4
TIMEOUT_MS = 20000


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or list(mpks) != ["vector_estimator", "vocoder"]:
        raise SystemExit("--mpk must name vector_estimator=<path> then vocoder=<path>")
    return {name: Path(path) for name, path in mpks.items()}


def require_assets(root: Path, names: tuple[str, ...]) -> None:
    for name in names:
        if not (root / name).is_file():
            raise SystemExit(
                f"Missing {root / name}. Please extract the full BlueV3 package ZIP "
                "and pass its root directory as --resources."
            )


def runtime_path(mpks: dict[str, Path], resources: Path | None) -> Path:
    """Find the extracted package or the staged files beside the component directories."""
    if resources is not None and (resources / "blue_v3").is_dir():
        root = resources / "blue_v3"
    else:
        # The performance runner passes a separate directory containing only the pinned licenses.
        parent = mpks["vector_estimator"].parent
        root = (parent.parent if parent.name == "vector_estimator" else parent) / "blue_v3"
    require_assets(root, (
        "duration_predictor_style.onnx", "text_encoder.onnx", "noa.json", "blue_v3_runtime_data.npz",
        "vocab.json", "polyg2p_data/en.lex", "polyg2p_data/en.g2p", "polyg2p_data/en-large.g2p",
    ))
    return root


def cpu_session(path: Path, *, spin: bool = True):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    if not spin:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def tensor(value: np.ndarray):
    import pyneat

    return pyneat.Tensor.from_numpy(np.ascontiguousarray(value, dtype=np.float32), copy=True,
                                    layout=pyneat.TensorLayout.HWC)


def output_array(result) -> np.ndarray:
    """Core returns a sequence for synchronous calls or a Sample for queued ones."""
    if isinstance(result, (tuple, list)):
        outputs = result
    else:
        outputs = getattr(result, "tensors", None)
        if not outputs and getattr(result, "tensor", None) is not None:
            outputs = [result.tensor]
    if not outputs:
        raise RuntimeError(f"No inference output within {TIMEOUT_MS} ms")
    value = outputs[0].to_numpy(copy=True)
    if not np.isfinite(value).all():
        raise ValueError("Non-finite inference output")
    return value


def limit_peak(audio: np.ndarray) -> np.ndarray:
    """BlueTTS attenuates the complete output with one gain when its peak exceeds 0.95."""
    peak = float(np.max(np.abs(audio)))
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("Expected finite, non-silent audio")
    if peak > 0.95:
        return (audio.astype(np.float64) * (0.95 / peak)).astype(np.float32)
    return audio


@dataclass
class Sentence:
    frames: int
    latent: np.ndarray
    latent_mask: np.ndarray
    text: np.ndarray
    text_mask: np.ndarray
    rope: np.ndarray
    step: int = 0

    def update(self, velocity: np.ndarray) -> None:
        # Batch slots 0 and 1 are conditional and unconditional. Guidance scale 4, then Euler dt = 1/8.
        conditional, unconditional = velocity.reshape(2, *self.latent.shape)
        self.latent += (4 * conditional - 3 * unconditional) / STEPS * self.latent_mask
        self.step += 1


class Pipeline:
    """Synthesize one input chunk using the duration predictor, text encoder and both MPKs."""

    def __init__(self, mpks: dict[str, Path], resources: Path | None) -> None:
        import pyneat

        root = runtime_path(mpks, resources)
        # Let idle duration threads sleep so they do not compete with the text encoder.
        # With three workers on nine logical CPUs, throughput rose from 8.7 to 10.0 sentences/s.
        self.duration = cpu_session(root / "duration_predictor_style.onnx", spin=False)
        self.encoder = cpu_session(root / "text_encoder.onnx")
        voice = json.loads((root / "noa.json").read_text(encoding="utf-8"))
        self.speed = voice["speed_scale"]["en"]
        self.style_dp = np.asarray(voice["style_dp"]["data"], np.float32).reshape(voice["style_dp"]["dims"])
        style = np.asarray(voice["style_ttl"]["data"], np.float32).reshape(voice["style_ttl"]["dims"])
        with np.load(root / "blue_v3_runtime_data.npz") as data:
            self.rope = data["rope_sin_cos_by_length"][:, 0, :, 0, :]
            self.length = self.rope.shape[0]
            self.styles = np.stack((style, data["unconditional_style_value"]))
            self.keys = np.stack((data["conditional_style_key"], data["unconditional_style_key"]))
            self.unconditional = np.broadcast_to(data["unconditional_text"].transpose(0, 2, 1),
                                                 (1, self.length, 256))
            angles = np.arange(STEPS, dtype=np.float32)[:, None] / STEPS * 1000 * data["time_frequencies"]
            self.times = np.concatenate((np.sin(angles), np.cos(angles)), axis=1).reshape(STEPS, 1, 1, 64)

        self.models = {name: pyneat.Model(str(path)) for name, path in mpks.items()}
        if self.models["vector_estimator"].compiled_batch_size() != 2:
            raise ValueError("The vector estimator needs two batch slots for guidance")
        options = pyneat.RunOptions()
        options.queue_depth = IN_FLIGHT
        options.overflow_policy = pyneat.OverflowPolicy.Block
        options.output_memory = pyneat.OutputMemory.Owned
        initial = self.prepare(english_chunks("Hello!", root)[0], 11)
        self.vector = self.models["vector_estimator"].build(self.inputs(initial), run_options=options)
        try:
            self.vocoder = self.models["vocoder"].build([tensor(initial.latent)], run_options=options)
        except Exception:
            self.vector.close()
            raise

    def prepare(self, ids: list[int], seed: int) -> Sentence:
        """Run both CPU graphs at the actual text length and pad only their MLA inputs."""
        tokens = len(ids)
        if not 1 <= tokens <= self.length:
            raise ValueError(f"{tokens} text tokens outside 1..{self.length}, split the input")
        feeds = {"text_ids": np.asarray([ids], np.int64), "text_mask": np.ones((1, 1, tokens), np.float32)}
        seconds = self.duration.run(None, {**feeds, "style_dp": self.style_dp})[0] / self.speed
        samples = int(float(seconds.item()) * SAMPLE_RATE)
        frames = (samples + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
        if not 1 <= frames <= self.length:
            raise ValueError(f"Predicted {frames} frames outside 1..{self.length}, split the input")
        embedding = self.encoder.run(None, {**feeds, "style_ttl": self.styles[0]})[0]
        if embedding.shape != (1, 256, tokens) or not np.isfinite(embedding).all():
            raise ValueError(f"Expected finite text embedding of shape (1, 256, {tokens}), got {embedding.shape}")

        text = np.zeros_like(self.unconditional)
        text[:, :tokens] = embedding.transpose(0, 2, 1)
        latent = np.zeros((1, self.length, CHANNELS), np.float32)
        # Match the release's randn draw in channel-first order before padding and moving channels last.
        noise = np.random.RandomState(seed).randn(1, CHANNELS, frames)
        latent[:, :frames] = noise.transpose(0, 2, 1)
        latent_mask = np.zeros((1, self.length, 1), np.float32)
        latent_mask[:, :frames] = 1
        text_mask = np.zeros((1, 1, self.length), np.float32)
        text_mask[..., :tokens] = 1
        positions = np.concatenate((self.rope[frames - 1], self.rope[tokens - 1]))
        return Sentence(frames, latent, latent_mask, text, text_mask, positions.T[None])

    def inputs(self, sentence: Sentence) -> list:
        def both(value: np.ndarray):
            return tensor(np.stack((value, value)))

        return [
            both(sentence.latent), tensor(np.stack((sentence.text, self.unconditional))),
            tensor(self.styles), tensor(self.keys), both(sentence.latent_mask), both(sentence.text_mask),
            both(self.times[sentence.step]), both(sentence.rope),
        ]

    def decode(self, sentence: Sentence) -> np.ndarray:
        result = self.vocoder.run([tensor(sentence.latent)], timeout_ms=TIMEOUT_MS)
        wave = output_array(result).reshape(self.length, SAMPLES_PER_FRAME)
        return wave[:sentence.frames].reshape(-1)

    def raw(self, ids: list[int], seed: int) -> np.ndarray:
        sentence = self.prepare(ids, seed)
        for _ in range(STEPS):
            result = self.vector.run(self.inputs(sentence), timeout_ms=TIMEOUT_MS)
            sentence.update(output_array(result))
        return self.decode(sentence)

    def synthesize(self, ids: list[int], seed: int = 11) -> np.ndarray:
        return limit_peak(self.raw(ids, seed))

    def close(self) -> None:
        self.vector.close()
        self.vocoder.close()


# End shared synthesis

# Timing both a full prompt cycle and at least 60 seconds keeps the same length mix at every speed.
PROMPTS = 12
# A different set of token IDs changes the timed work. Keep its identity with the performance script.
PROMPT_SHA256 = "af85c3a6e1282a048b571ea0f208fc394298d2abcd678fe7d708e0d712e3f181"
WORKERS = 3
MIN_DURATION_S = 60
MEASURED_SENTENCES = 1000
COMPONENT_SAMPLES = 1000


def english_chunks(text: str, assets: Path) -> list[list[int]]:
    """Prepare English input before timing. Each chunk includes the release's language tags."""
    import blue_onnx

    frontend = blue_onnx.TextProcessor(release={"model": "bluev3-702000"}, frontend_dir=str(assets))
    tokenizer = blue_onnx.UnicodeProcessor(str(assets / "vocab.json"))
    tokenizer.release = True
    normalized = blue_onnx.prepare_text_for_synthesis(text, lang="en", mark_slow=False)
    phones = blue_onnx.strip_lang_tags_from_phoneme_string(frontend.phonemize(normalized, lang="en"))

    def encode(chunk: str) -> list[int]:
        ids, _ = tokenizer([chunk], ["en"])
        return ids[0].tolist()

    chunks = blue_onnx.chunk_text(phones, fits=lambda chunk: len(encode(chunk)) <= 192)
    if not chunks:
        raise ValueError(f"No English phonemes for {text!r}")
    return [encode(chunk) for chunk in chunks]


def performance_prompts(dataset: Path, assets: Path) -> list[list[int]]:
    """One-chunk requests, evenly spaced from shortest to longest by phoneme count."""
    texts = sorted({item.transcription for item in fleurs.recordings(dataset)})
    encoded = [english_chunks(text, assets) for text in texts]
    prompts = sorted((parts[0] for parts in encoded if len(parts) == 1), key=len)
    if len(prompts) < PROMPTS:
        raise ValueError(f"Expected {PROMPTS} or more one-chunk FLEURS prompts, found {len(prompts)}")
    selected = [prompts[index] for index in np.linspace(0, len(prompts) - 1, PROMPTS, dtype=int)]
    digest = hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest()
    if digest != PROMPT_SHA256:
        raise ValueError(f"FLEURS phoneme IDs changed, expected SHA-256 {PROMPT_SHA256}, got {digest}")
    return selected


def measure_latency(pipeline: Pipeline, prompts: list[list[int]]) -> list[float]:
    """Seconds from the IDs to the complete waveform with nothing else in flight."""
    for ids in prompts:
        pipeline.synthesize(ids)
    seconds: list[float] = []
    end = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_SENTENCES or time.perf_counter() < end:
        for ids in prompts:
            start = time.perf_counter()
            pipeline.synthesize(ids)
            seconds.append(time.perf_counter() - start)
    return seconds


def completed_audio(pipeline: Pipeline, prompts: list[list[int]]) -> Iterator[int]:
    """Overlap CPU preparation and vocoding with up to four independent sentences on the vector estimator.

    Futures and runner outputs are consumed in input order. Each sentence returns to the tail of the queue
    after a step. Only the eighth step submits a vocoder job, and only its valid, limited samples count.
    """
    inputs = itertools.cycle(prompts)

    def decode(sentence: Sentence) -> int:
        return limit_peak(pipeline.decode(sentence)).size

    with ThreadPoolExecutor(WORKERS) as cpu, ThreadPoolExecutor(1) as vocoder:
        ready = deque(cpu.submit(pipeline.prepare, next(inputs), 11) for _ in range(IN_FLIGHT))
        pending: deque[Sentence] = deque()
        waves = deque()
        while True:
            while len(pending) < IN_FLIGHT and (not pending or ready[0].done()):
                sentence = ready.popleft().result()
                ready.append(cpu.submit(pipeline.prepare, next(inputs), 11))
                if not pipeline.vector.push(pipeline.inputs(sentence)):
                    raise RuntimeError("The vector estimator rejected a new sentence")
                pending.append(sentence)

            sentence = pending.popleft()
            sentence.update(output_array(pipeline.vector.pull(TIMEOUT_MS)))
            if sentence.step < STEPS:
                if not pipeline.vector.push(pipeline.inputs(sentence)):
                    raise RuntimeError(f"The vector estimator rejected step {sentence.step}")
                pending.append(sentence)
            else:
                waves.append(vocoder.submit(decode, sentence))
            while waves and (waves[0].done() or len(waves) == IN_FLIGHT):
                yield waves.popleft().result()


@dataclass(frozen=True)
class Throughput:
    sentences: int
    samples: int
    seconds: float
    telemetry: object


def measure_throughput(pipeline: Pipeline, prompts: list[list[int]]) -> Throughput:
    import pyneat

    monitor = pyneat.TelemetryMonitor()
    with closing(completed_audio(pipeline, prompts)) as audio:
        for _ in prompts:
            next(audio)
        monitor.start()
        try:
            start = time.perf_counter()
            sentences = samples = 0
            while True:
                for _ in prompts:
                    samples += next(audio)
                    sentences += 1
                seconds = time.perf_counter() - start
                if sentences >= MEASURED_SENTENCES and seconds >= MIN_DURATION_S:
                    # Freeze both counts before shutting down the workers and draining outstanding calls.
                    return Throughput(sentences, samples, seconds, monitor.stop())
        finally:
            if monitor.running():
                monitor.stop()


def measure_component(name: str, model) -> model_report.Report:
    """One component on its own, after the whole model: Core's benchmark of the Model the whole model ran, with its
    options and Core's synthetic inputs, giving its latency, throughput, power and MLA stats. These never enter the
    whole model's numbers."""
    import pyneat

    options = pyneat.BenchmarkOptions()
    options.num_samples = COMPONENT_SAMPLES
    options.min_duration_ms = MIN_DURATION_S * 1000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    model_report.log(f"measuring {name} alone")
    benchmark = model.benchmark(options)
    model_report.log(f"{name} alone: {benchmark.fps:.1f} inferences/s, mean latency {benchmark.latency_ms:.2f} ms")
    return model_report.from_performance(
        benchmark,
        {name: model},
        workload=f"{name} alone: Core's synthetic inputs through the options the whole model loads it with, without "
        "the CPU work between components",
    )


def benchmark_pipeline(mpks: dict[str, Path], resources: Path | None, dataset: Path, output: Path) -> None:
    import pyneat

    prompts = performance_prompts(dataset, runtime_path(mpks, resources))
    pipeline = Pipeline(mpks, resources)
    try:
        model_report.log(f"Timing single sentences from {len(prompts)} FLEURS prompts")
        latencies = measure_latency(pipeline, prompts)
        model_report.log(f"Timing sustained synthesis with {WORKERS} CPU workers")
        throughput = measure_throughput(pipeline, prompts)
    finally:
        pipeline.close()

    components = {name: measure_component(name, model) for name, model in pipeline.models.items()}
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = float(np.mean(latencies) * 1000)
    benchmark.latency_p50_ms, benchmark.latency_p95_ms, benchmark.latency_p99_ms = (
        np.percentile(latencies, [50, 95, 99]) * 1000
    )
    benchmark.fps = throughput.sentences / throughput.seconds
    benchmark.throughput_duration_ms = throughput.seconds * 1000
    benchmark.throughput_samples = throughput.sentences
    report = model_report.from_performance(
        benchmark,
        pipeline.models,
        workload=(
            f"{PROMPTS} single-chunk FLEURS English test prompts ({min(map(len, prompts))} to "
            f"{max(map(len, prompts))} tokens), Noa voice. From phoneme IDs through CPU duration and text encoding, "
            f"{STEPS} batch-2 vector calls with CPU guidance and Euler steps, then vocoder and peak-limited PCM. "
            f"Latency is one sentence at a time. Throughput uses {WORKERS} CPU workers and up to {IN_FLIGHT} "
            "sentences on the vector estimator. Not timed: text normalization and phonemization."
        ),
        telemetry=throughput.telemetry,
        components=components,
    )
    report.document["metrics"]["tts_rtfx"] = throughput.samples / SAMPLE_RATE / throughput.seconds
    report.save(output)
    model_report.log(
        f"{throughput.sentences} sentences in {throughput.seconds:.1f} s, "
        f"{benchmark.fps:.2f} sentences/s, {report.document['metrics']['tts_rtfx']:.1f} audio s/s, "
        f"mean latency {benchmark.latency_ms:.1f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, in pipeline order")
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--dataset", required=True, help="fleurs-en-us-test=<directory>")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    name, _, directory = args.dataset.partition("=")
    if name != "fleurs-en-us-test" or not directory:
        parser.error("--dataset must be fleurs-en-us-test=<directory>")
    benchmark_pipeline(parse_mpks(args.mpk), args.resources, Path(directory), args.output)


if __name__ == "__main__":
    main()
