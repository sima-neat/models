"""Measure English intelligibility by synthesizing FLEURS prompts and transcribing the resulting audio.

Use the same pinned Wav2Vec2 recognizer, greedy CTC decoder and English normalization for the host
FP32 baseline and the DevKit. Word error rate includes the recognizer's errors. Compare the two
rates on identical prompts, with one vote per reference word.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import model_report
import numpy as np
from model_inputs import fleurs, subset
from model_report import speech_error_rates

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

DATASET = "fleurs-en-us-test"
SEED = 11
# BlueTTS leaves 0.1 seconds of silence between chunks.
GAP = np.zeros(SAMPLE_RATE // 10, np.float32)


def verify_guidance(pipeline: Pipeline, assets: Path) -> None:
    """Check both batch slots against the unbatched float graph before scoring speech."""
    require_assets(assets, ("guidance.npz",))
    with np.load(assets / "guidance.npz") as reference:
        sentence = pipeline.prepare(reference["ids"].tolist(), int(reference["seed"]))
        velocities = reference["velocities"]
    expected_shape = (STEPS, 2, sentence.frames, CHANNELS)
    if velocities.shape != expected_shape:
        raise ValueError(f"Expected guidance reference shape {expected_shape}, got {velocities.shape}")

    for step, expected in enumerate(velocities, 1):
        result = pipeline.vector.run(pipeline.inputs(sentence), timeout_ms=TIMEOUT_MS)
        actual = output_array(result).reshape(2, *sentence.latent.shape)[:, 0, :sentence.frames]
        errors = np.linalg.norm(actual - expected, axis=(1, 2))
        swapped = np.linalg.norm(actual - expected[::-1], axis=(1, 2))
        # Each prediction must be nearer its own slot than the other one and beat a zero prediction.
        if not np.all(errors < np.minimum(swapped, np.linalg.norm(expected, axis=(1, 2)))):
            raise ValueError(f"Guidance mismatch at step {step}: errors {errors}, swapped {swapped}")
        # Advance with the reference so errors from earlier steps cannot change the comparison.
        padded = np.zeros((2, *sentence.latent.shape), np.float32)
        padded[:, 0, :sentence.frames] = expected
        sentence.update(padded)
    model_report.log(f"Verified both guidance slots against FP32 at all {STEPS} steps")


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


def decode(logits: np.ndarray, vocabulary: dict[int, str]) -> str:
    """Greedy CTC. Collapse adjacent repeats first, so a blank can separate two identical letters."""
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[2] != len(vocabulary) or not np.isfinite(logits).all():
        raise ValueError(f"Expected finite Wav2Vec2 logits of shape (1, time, {len(vocabulary)}), got {logits.shape}")
    tokens = (vocabulary[index] for index, _ in itertools.groupby(logits[0].argmax(axis=1)))
    return "".join(token for token in tokens if token not in {"<pad>", "<s>", "</s>"}).replace("|", " ").strip()


class Recognizer:
    """The quantized English Wav2Vec2 Base 960h scorer runs separately from the timed TTS pipeline."""

    def __init__(self, assets: Path) -> None:
        require_assets(assets, ("scorer.onnx", "scorer_vocab.json"))
        self.model = cpu_session(assets / "scorer.onnx")
        vocab = json.loads((assets / "scorer_vocab.json").read_text(encoding="utf-8"))
        self.vocabulary = {index: token for token, index in vocab.items()}

    def transcribe(self, audio: np.ndarray) -> str:
        import soxr

        samples = soxr.resample(audio, SAMPLE_RATE, 16000)
        normalized = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
        logits = self.model.run(None, {"input_values": normalized[None]})[0]
        return decode(logits, self.vocabulary)


def synthesize(raw: Callable[[list[int], int], np.ndarray], chunks: list[list[int]]) -> np.ndarray:
    """Join all chunks before applying one gain to the complete utterance."""
    parts = []
    for index, ids in enumerate(chunks):
        audio = raw(ids, SEED + index)
        if audio.ndim != 1 or not np.isfinite(audio).all() or not audio.any():
            raise ValueError(f"Expected finite, non-silent mono audio for chunk {index + 1}")
        if index:
            parts.append(GAP)
        parts.append(audio)
    if not parts:
        raise ValueError("No phoneme chunks for this prompt")
    return limit_peak(np.concatenate(parts))


def parse_dataset(value: str) -> Path:
    name, _, directory = value.partition("=")
    if name != DATASET or not directory:
        raise argparse.ArgumentTypeError(f"expected {DATASET}=<directory>")
    return Path(directory)


def score(raw: Callable[[list[int], int], np.ndarray], assets: Path, dataset: Path, limit: int | None) -> dict:
    # Speakers read some FLEURS prompts multiple times. Only the text enters synthesis.
    prompts = sorted({row.transcription for row in fleurs.recordings(dataset)})
    references = subset.sample(prompts, limit)
    recognizer = Recognizer(assets)
    transcripts = []
    inference_seconds = 0.0
    for index, text in enumerate(references, 1):
        chunks = english_chunks(text, assets)
        started = time.perf_counter()
        audio = synthesize(raw, chunks)
        inference_seconds += time.perf_counter() - started
        transcript = recognizer.transcribe(audio)
        if not transcript.strip():
            model_report.log(f"Empty transcript for prompt {index} of {len(references)}. Counting all word deletions.")
        transcripts.append(transcript)
        if index % 10 == 0:
            model_report.log(f"Scored {index} of {len(references)} prompts")

    rates = speech_error_rates.error_rates(references, transcripts, "en")
    return {
        "metrics": {"wer": rates["wer"]},
        "split": fleurs.SPLIT,
        "evaluated_samples": len(references),
        "available_samples": len(prompts),
        "details": {"inference_seconds": round(inference_seconds, 2)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, metavar="COMPONENT=PATH")
    parser.add_argument("--dataset", type=parse_dataset, required=True, metavar="NAME=DIRECTORY")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="directory with the package's blue_v3 folder")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many unique prompts")
    args = parser.parse_args(argv)
    mpks = parse_mpks(args.mpk)
    pipeline = Pipeline(mpks, args.resources)
    try:
        assets = runtime_path(mpks, args.resources)
        verify_guidance(pipeline, assets)
        entry = score(pipeline.raw, assets, args.dataset, args.limit)
    finally:
        pipeline.close()
    model_report.from_accuracy({DATASET: entry}).save(args.output)
    print(json.dumps({DATASET: {"wer": round(entry["metrics"]["wer"], 4)}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
