"""Synthesize 44.1 kHz mono English speech from text with BlueV3 on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
import json
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

# The FP32 baseline reuses the text front end and the audio steps on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

# ONNX Runtime threads inside one operator of the text models. With three sentences in preparation, a Modalix DevKit
# finishes 11.4 sentences/s on 4 threads, 12.4 on 6 and 13.1 on 8.
CPU_THREADS = 8


class BlueV3:
    """BlueV3 TTS in the Noa voice. Use synthesize() for text, or prepare_sentence() and infer() for phoneme IDs."""

    SAMPLE_RATE_HZ = 44_100
    # 512 samples per vocoder frame, six vocoder frames per latent frame.
    SAMPLES_PER_FRAME = 3_072
    # Compiled sequence limit in latent frames and in token IDs.
    MAX_LENGTH = 192
    LATENT_CHANNELS = 144
    TEXT_CHANNELS = 256
    DENOISING_STEPS = 8
    # Slot 0 of each estimator call is conditional on the text and voice, slot 1 is unconditional.
    GUIDANCE_BATCH = 2
    SEED = 11
    PEAK_LIMIT = 0.95
    # BlueTTS leaves 0.1 seconds of silence between the chunks of one text.
    GAP_SAMPLES = SAMPLE_RATE_HZ // 10
    # Estimator or vocoder calls a caller may keep queued on one runner.
    QUEUE_DEPTH = 4
    TIMEOUT_MS = 20_000

    LATENT_SHAPE = (1, MAX_LENGTH, LATENT_CHANNELS)
    RUNTIME_DIR = "blue_v3"

    def __init__(self, model_package_dir: str | Path) -> None:
        package = Path(model_package_dir)
        vector_mpk, vocoder_mpk = self._find_mpks(package)
        self._load_runtime_files(package / self.RUNTIME_DIR)

        self.vector_estimator = pyneat.Model(str(vector_mpk))
        self.vocoder = pyneat.Model(str(vocoder_mpk))
        if self.vector_estimator.compiled_batch_size() != self.GUIDANCE_BATCH:
            raise ValueError("the vector estimator needs one batch slot for each guidance branch")

        self._runners: dict[str, Any] = {}

    def __enter__(self) -> BlueV3:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        while self._runners:
            _, runner = self._runners.popitem()
            runner.close()

    def infer(self, prepared: PreparedSentence) -> np.ndarray:
        """Synthesize one prepared sentence to a 1-D float32 44.1 kHz waveform, before limit_peak()."""
        try:
            return self.decode(prepared, self.denoise(prepared))
        except BaseException:
            # A failed call may leave a request in flight, so the next call starts from new runners.
            self.close()
            raise

    def denoise(self, prepared: PreparedSentence) -> np.ndarray:
        """Run every guided step and return the final latent [1, 192, 144]."""
        latent = prepared.noise
        for step in range(self.DENOISING_STEPS):
            latent = self.guided_update(prepared, latent, self.velocities(prepared, latent, step))

        return latent

    def synthesize(self, text: str) -> np.ndarray:
        """Synthesize English text of any length to one 1-D float32 44.1 kHz waveform.

        One gain applies to the complete utterance, so the waveform is ready only after its last chunk.
        """
        chunks = []
        for index, ids in enumerate(self.english_chunks(text)):
            waveform = self.infer(self.prepare_sentence(ids, self.SEED + index))
            if index:
                chunks.append(np.zeros(self.GAP_SAMPLES, np.float32))
            chunks.append(waveform)

        return self.limit_peak(np.concatenate(chunks))

    def english_chunks(self, text: str) -> list[list[int]]:
        """Convert English text to phoneme IDs, in chunks of at most MAX_LENGTH with their language tags."""
        import blue_onnx

        if self._phonemizer is None:
            self._phonemizer = blue_onnx.TextProcessor(
                release={"model": "bluev3-702000"}, frontend_dir=str(self.runtime_dir)
            )
            self._tokenizer = blue_onnx.UnicodeProcessor(str(self.runtime_dir / "vocab.json"))
            self._tokenizer.release = True

        def encode(phonemes: str) -> list[int]:
            ids, _ = self._tokenizer([phonemes], ["en"])
            return ids[0].tolist()

        normalized = blue_onnx.prepare_text_for_synthesis(text, lang="en", mark_slow=False)
        phonemes = blue_onnx.strip_lang_tags_from_phoneme_string(self._phonemizer.phonemize(normalized, lang="en"))
        chunks = blue_onnx.chunk_text(phonemes, fits=lambda chunk: len(encode(chunk)) <= self.MAX_LENGTH)
        if not chunks:
            raise ValueError(f"no English phonemes for {text!r}")

        return [encode(chunk) for chunk in chunks]

    def encode_text(self, ids: Sequence[int]) -> tuple[int, np.ndarray]:
        """Return the number of latent frames to synthesize and the text embedding [1, 256, len(ids)]."""
        tokens = len(ids)
        if not 1 <= tokens <= self.MAX_LENGTH:
            raise ValueError(f"{tokens} token IDs outside 1..{self.MAX_LENGTH}, split the text")

        feeds = {"text_ids": np.asarray([ids], np.int64), "text_mask": np.ones((1, 1, tokens), np.float32)}
        (seconds,) = self._duration.run(None, {**feeds, "style_dp": self._style_dp})
        samples = int(float((seconds / self._speed).item()) * self.SAMPLE_RATE_HZ)
        # Round up to whole frames.
        frames = (samples + self.SAMPLES_PER_FRAME - 1) // self.SAMPLES_PER_FRAME
        if not 1 <= frames <= self.MAX_LENGTH:
            raise ValueError(f"predicted {frames} frames outside 1..{self.MAX_LENGTH}, split the text")

        (embedding,) = self._encoder.run(None, {**feeds, "style_ttl": self._style_ttl})
        if embedding.shape != (1, self.TEXT_CHANNELS, tokens) or not np.isfinite(embedding).all():
            raise ValueError(f"expected a finite embedding of {tokens} tokens, got shape {embedding.shape}")

        return frames, embedding

    @classmethod
    def initial_noise(cls, frames: int, seed: int) -> np.ndarray:
        """The release's seeded noise [1, 144, frames], drawn channels first."""
        return np.random.RandomState(seed).randn(1, cls.LATENT_CHANNELS, frames).astype(np.float32)

    def prepare_sentence(self, ids: Sequence[int], seed: int = SEED) -> PreparedSentence:
        """Run both text models on at most MAX_LENGTH token IDs and build every input the steps share."""
        frames, embedding = self.encode_text(ids)
        tokens = len(ids)

        noise = np.zeros(self.LATENT_SHAPE, np.float32)
        noise[:, :frames] = self.initial_noise(frames, seed).transpose(0, 2, 1)
        text = np.zeros_like(self._unconditional_text)
        text[:, :tokens] = embedding.transpose(0, 2, 1)
        latent_mask = np.zeros((1, self.MAX_LENGTH, 1), np.float32)
        latent_mask[:, :frames] = 1
        text_mask = np.zeros((1, 1, self.MAX_LENGTH), np.float32)
        text_mask[..., :tokens] = 1
        # Each rotary table uses the length of its own sequence.
        rope = np.concatenate((self._rope[frames - 1], self._rope[tokens - 1])).T[None]

        return PreparedSentence(
            frames=frames,
            noise=noise,
            text_emb=self.tensor(np.stack((text, self._unconditional_text))),
            latent_mask=self.tensor(self._both_slots(latent_mask)),
            text_mask=self.tensor(self._both_slots(text_mask)),
            rope_tables=self.tensor(self._both_slots(rope)),
        )

    def velocities(self, prepared: PreparedSentence, latent: np.ndarray, step: int) -> np.ndarray:
        """Both guidance branches of one step, [2, 1, 192, 144]. Slot 0 is conditional on the text and voice."""
        inputs = self.vector_inputs(prepared, latent, step)
        result = self.vector_runner(inputs).run(inputs, timeout_ms=self.TIMEOUT_MS)

        return self.output_array(result, "vector_estimator")

    def vector_inputs(self, prepared: PreparedSentence, latent: np.ndarray, step: int) -> list[Any]:
        """One estimator call in compiled input order. Only the latent is new at each step."""
        return [
            self.tensor(self._both_slots(latent)),
            prepared.text_emb,
            self._styles,
            self._style_keys,
            prepared.latent_mask,
            prepared.text_mask,
            self._times[step],
            prepared.rope_tables,
        ]

    @classmethod
    def guided_update(cls, prepared: PreparedSentence, latent: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        """Return the latent after one Euler step with guidance scale 4. Padding stays zero."""
        valid = slice(0, prepared.frames)
        conditional, unconditional = velocities.reshape(cls.GUIDANCE_BATCH, *cls.LATENT_SHAPE)[:, :, valid]
        updated = np.zeros_like(latent)
        updated[:, valid] = latent[:, valid] + (4 * conditional - 3 * unconditional) / cls.DENOISING_STEPS

        return updated

    def decode(self, prepared: PreparedSentence, latent: np.ndarray) -> np.ndarray:
        """Turn the final latent into the waveform of its valid frames."""
        waveform = self.vocode(latent)[: prepared.frames * self.SAMPLES_PER_FRAME]
        if not waveform.any():
            raise RuntimeError("vocoder returned silence")

        return waveform

    def vocode(self, latent: np.ndarray) -> np.ndarray:
        inputs = [self.tensor(latent)]
        result = self.vocoder_runner(inputs).run(inputs, timeout_ms=self.TIMEOUT_MS)

        return self.output_array(result, "vocoder").reshape(-1)

    @classmethod
    def limit_peak(cls, waveform: np.ndarray) -> np.ndarray:
        """Attenuate a complete utterance with one gain when its peak exceeds PEAK_LIMIT."""
        peak = float(np.max(np.abs(waveform)))
        if not np.isfinite(peak) or peak == 0:
            raise ValueError("expected finite, non-silent audio")
        if peak <= cls.PEAK_LIMIT:
            return waveform

        return (waveform.astype(np.float64) * (cls.PEAK_LIMIT / peak)).astype(np.float32)

    def vector_runner(self, inputs: list[Any]) -> Any:
        return self._runner("vector_estimator", self.vector_estimator, inputs)

    def vocoder_runner(self, inputs: list[Any]) -> Any:
        return self._runner("vocoder", self.vocoder, inputs)

    @staticmethod
    def tensor(value: np.ndarray) -> Any:
        """Copy an HWC array into device memory. A tensor stays valid for any number of calls."""
        contiguous = np.ascontiguousarray(value, dtype=np.float32)
        return pyneat.Tensor.from_numpy(contiguous, copy=True, layout=pyneat.TensorLayout.HWC)

    @classmethod
    def output_array(cls, result: Any, component: str) -> np.ndarray:
        """The one output of a synchronous call, or of a queued call's Sample."""
        tensors = result if isinstance(result, (list, tuple)) else result.tensors
        if not tensors:
            raise RuntimeError(f"{component} returned nothing within {cls.TIMEOUT_MS} ms")

        value = tensors[0].to_numpy(copy=True)
        if not np.isfinite(value).all():
            raise RuntimeError(f"{component} returned non-finite values")

        return value

    @staticmethod
    def _both_slots(value: np.ndarray) -> np.ndarray:
        return np.stack((value, value))

    def _runner(self, component: str, model: Any, inputs: list[Any]) -> Any:
        if component not in self._runners:
            options = pyneat.RunOptions()
            options.queue_depth = self.QUEUE_DEPTH
            options.overflow_policy = pyneat.OverflowPolicy.Block
            options.output_memory = pyneat.OutputMemory.Owned
            self._runners[component] = model.build(inputs, run_options=options)

        return self._runners[component]

    def _load_runtime_files(self, runtime_dir: Path) -> None:
        """Open the text models and build the tensors every sentence shares."""
        self.runtime_dir = runtime_dir
        voice = json.loads((runtime_dir / "noa.json").read_text(encoding="utf-8"))
        self._speed = voice["speed_scale"]["en"]
        self._style_dp, self._style_ttl = (
            np.asarray(voice[key]["data"], np.float32).reshape(voice[key]["dims"]) for key in ("style_dp", "style_ttl")
        )

        self._duration = cpu_session(runtime_dir / "duration_predictor_style.onnx")
        self._encoder = cpu_session(runtime_dir / "text_encoder.onnx")
        # The English dictionaries load with the first text. Callers with phoneme IDs never need them.
        self._phonemizer = self._tokenizer = None

        with np.load(runtime_dir / "blue_v3_runtime_data.npz") as data:
            self._rope = data["rope_sin_cos_by_length"][:, 0, :, 0, :]
            unconditional_text = data["unconditional_text"].transpose(0, 2, 1)
            styles = np.stack((self._style_ttl, data["unconditional_style_value"]))
            style_keys = np.stack((data["conditional_style_key"], data["unconditional_style_key"]))
            frequencies = data["time_frequencies"]
        self._unconditional_text = np.broadcast_to(unconditional_text, (1, self.MAX_LENGTH, self.TEXT_CHANNELS))

        self._styles, self._style_keys = self.tensor(styles), self.tensor(style_keys)
        angles = np.arange(self.DENOISING_STEPS, dtype=np.float32)[:, None] / self.DENOISING_STEPS * 1000 * frequencies
        times = np.concatenate((np.sin(angles), np.cos(angles)), axis=1).reshape(-1, 1, 1, 64)
        self._times = [self.tensor(self._both_slots(time)) for time in times]

    @classmethod
    def _find_mpks(cls, package: Path) -> tuple[Path, Path]:
        archives = []
        for component in ("vector_estimator", "vocoder"):
            matches = sorted(package.glob(f"*_{component}_mpk.tar.gz"))
            if len(matches) != 1:
                raise FileNotFoundError(f"expected one *_{component}_mpk.tar.gz in {package}, found {len(matches)}")
            archives.append(matches[0])

        return archives[0], archives[1]


@dataclass(frozen=True, eq=False)
class PreparedSentence:
    """What one sentence needs through its denoising steps. The tensors hold both guidance slots."""

    frames: int
    # Initial latent [1, 192, 144], zero after the valid frames.
    noise: np.ndarray
    text_emb: Any
    latent_mask: Any
    text_mask: Any
    rope_tables: Any


def cpu_session(graph: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    # Idle threads sleep, so sessions and concurrent sentences do not compete for the cores.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--text", required=True, help="English text to synthesize")
    parser.add_argument("--output", type=Path, required=True, help="44.1 kHz mono WAV file to write")
    args = parser.parse_args(argv)

    if not args.text.strip():
        parser.error("--text is empty")
    if args.output.is_dir():
        parser.error(f"expected a WAV output file path, got directory: {args.output}")

    try:
        model = BlueV3(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        waveform = model.synthesize(args.text)

    with wave.open(str(args.output), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(model.SAMPLE_RATE_HZ)
        stream.writeframes((waveform * 32767.0).astype("<i2").tobytes())

    print(f"wrote {args.output}: {waveform.size / model.SAMPLE_RATE_HZ:.2f} s, {model.SAMPLE_RATE_HZ} Hz mono")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
