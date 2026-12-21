r"""Speak text with Supertonic 3 on a DevKit.

Activate the PyNeat environment, install onnxruntime, and unzip the model package into
supertonic_3/. Then run

    python inference.py --model-package-dir supertonic_3 \
        --text "Hello from SiMa." --voice F1 --output speech.wav

The command writes one 44.1 kHz mono 16-bit PCM WAV file from the synthesized segments.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import unicodedata
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pyneat


class Supertonic3:
    """Synthesizes 44.1 kHz mono speech using CPU text models and MLA denoising and vocoder MPKs.

    Load a voice once with load_voice(), then call synthesize() for arbitrary text or infer() for one
    sentence that fits the 192-character tagged limit.

    Attributes:
        vector_estimator: Configured pyneat.Model for the denoising vector estimator (batch 1 or 2).
        vocoder: Configured pyneat.Model for the waveform vocoder (batch 1).
        vector_batch_size: Compiled batch size of vector_estimator (2 runs both guidance branches in one call).
        seed: Seed for initial Gaussian latent noise.
        speed: Speaking-rate divisor applied to the predicted sentence duration.
    """

    SAMPLE_RATE_HZ = 44_100
    # 512 samples per vocoder frame times chunk compress factor 6 (tts.json).
    SAMPLES_PER_FRAME = 3_072
    # Compiled sequence limit in frames and tagged characters (same as runtime_inputs.MAX_SEQUENCE_LENGTH).
    MAX_LENGTH = 192
    LATENT_CHANNELS = 144  # same as vocoder_surgery.LATENT_CHANNELS
    TEXT_CHANNELS = 256
    STYLE_TOKENS = 50
    DENOISING_STEPS = 8  # same as surgery.DENOISING_STEPS
    DEFAULT_VOICE = "F1"
    DEFAULT_LANGUAGE = "en"
    VOICES = ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5")
    TIMEOUT_MS = 10_000

    LATENT_SHAPE = (1, MAX_LENGTH, LATENT_CHANNELS)
    WAVEFORM_SAMPLES = MAX_LENGTH * SAMPLES_PER_FRAME
    RUNTIME_DATA_FILE = "supertonic_runtime_data.npz"
    SUPERTONE_DIR = "supertonic-3"

    # Public HWC input shapes of vector_estimator in compiled order (same as vector_contract.COMPILED_INPUT_SHAPES).
    VECTOR_INPUT_SHAPES: tuple[tuple[str, tuple[int, int, int]], ...] = (
        ("noisy_latent", (1, MAX_LENGTH, LATENT_CHANNELS)),
        ("text_emb", (1, MAX_LENGTH, TEXT_CHANNELS)),
        ("style_ttl", (1, STYLE_TOKENS, TEXT_CHANNELS)),
        ("style_key", (1, STYLE_TOKENS, TEXT_CHANNELS)),
        ("latent_mask", (1, MAX_LENGTH, 1)),
        ("text_mask", (1, 1, MAX_LENGTH)),
        ("time_sinusoidal", (1, 1, 64)),
        ("rope_tables", (1, MAX_LENGTH, 128)),
    )

    _RUNTIME_SHAPES: dict[str, tuple[int, ...]] = {
        "rope_sin_cos_by_length": (MAX_LENGTH, 1, 64, 1, MAX_LENGTH),
        "conditional_style_key": (1, STYLE_TOKENS, TEXT_CHANNELS),
        "unconditional_text": (1, TEXT_CHANNELS, 1),
        "unconditional_style_key": (1, STYLE_TOKENS, TEXT_CHANNELS),
        "unconditional_style_value": (1, STYLE_TOKENS, TEXT_CHANNELS),
    }

    # Exact frequency vector of the pinned upstream time encoder (same as runtime_inputs._TIME_FREQUENCIES).
    _TIME_FREQUENCIES = np.asarray(
        [
            1.0,
            0.7429639101028442,
            0.5519954562187195,
            0.4101127088069916,
            0.3046989440917969,
            0.2263803482055664,
            0.16819243133068085,
            0.12496090680360794,
            0.09284145385026932,
            0.06897785514593124,
            0.051248062402009964,
            0.03807545825839043,
            0.028288694098591805,
            0.02101748064160347,
            0.01561522763222456,
            0.011601552367210388,
            0.008619535714387894,
            0.006404004525393248,
            0.004757944494485855,
            0.0035349815152585506,
            0.00262636411935091,
            0.0019512929720804095,
            0.0014497404918074608,
            0.0010771049419417977,
            0.0008002502145245671,
            0.0005945570883341134,
            0.00044173450442031026,
            0.0003281926619820297,
            0.0002438353403704241,
            0.00018116086721420288,
            0.00013459600450005382,
            9.99999901978299e-05,
        ],
        dtype=np.float32,
    )

    _TEXT_REPLACEMENTS: dict[str, str] = {
        "\u2013": "-",
        "\u2011": "-",
        "\u2014": "-",
        "\u2012": "-",
        "\u2212": "-",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u00b4": "'",
        "`": "'",
    }
    _EMOJI_PATTERN = re.compile(
        "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff\u200d\ufe0f\u20e3]",
        flags=re.UNICODE,
    )
    _END_PUNCTUATION = ".!?;:,'\")]}"
    _SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
    _LANGUAGE_PATTERN = re.compile(r"^[a-z]{2}$")

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        seed: int = 0,
        speed: float = 1.0,
    ) -> None:
        """Checks the package, loads CPU assets, and configures both MPKs without running them.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            seed: Integer seed for the initial denoising noise generator.
            speed: Positive speaking-rate multiplier that divides the predicted duration.
        """
        self._validate_settings(seed=seed, speed=speed)
        vector_mpk, vocoder_mpk, runtime_data_path, supertone_dir = self._find_package_files(Path(model_package_dir))

        self.seed = seed
        self.speed = float(speed)
        self._rng = np.random.default_rng(seed)
        self._supertone_dir = supertone_dir

        self._indexer = self._load_indexer(supertone_dir / "onnx" / "unicode_indexer.json")
        self._runtime_data = self._load_runtime_data(runtime_data_path)
        self._duration_session, self._text_session = self._load_cpu_sessions(supertone_dir / "onnx")

        self.vector_estimator = pyneat.Model(str(vector_mpk))
        self.vocoder = pyneat.Model(str(vocoder_mpk))

        self.vector_batch_size = int(self.vector_estimator.compiled_batch_size())
        if self.vector_batch_size not in (1, 2):
            raise ValueError(f"vector_estimator must be compiled at batch 1 or 2, got {self.vector_batch_size}")

        vocoder_batch = int(self.vocoder.compiled_batch_size())
        if vocoder_batch != 1:
            raise ValueError(f"vocoder must be compiled at batch 1, got {vocoder_batch}")

        self._vector_runner: Any | None = None
        self._vocoder_runner: Any | None = None

    def __enter__(self) -> Supertonic3:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Closes explicit runners while keeping configured models and CPU assets alive."""
        vocoder_runner, vector_runner = self._vocoder_runner, self._vector_runner
        self._vocoder_runner = self._vector_runner = None

        try:
            if vocoder_runner is not None:
                vocoder_runner.close()
        finally:
            if vector_runner is not None:
                vector_runner.close()

    def infer(
        self,
        sentence: str,
        voice: Voice,
        language: str = DEFAULT_LANGUAGE,
        *,
        timeout_ms: int = TIMEOUT_MS,
    ) -> np.ndarray:
        """Synthesizes one sentence that fits the 192-character tagged limit.

        Args:
            sentence: Raw sentence text; normalized and wrapped in <language>...</language>.
            voice: Reusable voice loaded with load_voice().
            language: Two-letter lowercase language code such as "en".
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned 1-D float32 mono waveform at 44,100 Hz, trimmed to the predicted duration.
        """
        prepared = self.prepare_sentence(sentence, voice, language)
        latent = self.initial_latent(prepared)

        # A runner that failed or returned malformed tensors may hold a request in flight, so a failure closes
        # both runners and the next call builds fresh ones. A failure to close does not hide the original error.
        try:
            for step in range(self.DENOISING_STEPS):
                velocities: list[np.ndarray] = []
                for call_inputs in self.vector_inputs(prepared, latent, step):
                    output = self._run_component("vector_estimator", call_inputs, timeout_ms=timeout_ms)
                    velocities.extend(output.reshape(-1, *self.LATENT_SHAPE))

                latent = self.guided_update(latent, velocities, prepared.latent_mask)

            waveform = self._run_component("vocoder", [self.tensor(latent)], timeout_ms=timeout_ms)
            return self.trim_waveform(waveform, prepared.duration_s)
        except BaseException:
            with contextlib.suppress(Exception):
                self.close()
            raise

    def synthesize(
        self,
        text: str,
        voice: Voice,
        language: str = DEFAULT_LANGUAGE,
        *,
        timeout_ms: int = TIMEOUT_MS,
    ) -> Iterator[np.ndarray]:
        """Normalizes and splits text into segments and yields one 44.1 kHz waveform per segment in order.

        Args:
            text: Arbitrary text to normalize, split within the tagged length limit, and synthesize.
            voice: Reusable voice loaded with load_voice().
            language: Two-letter lowercase language code such as "en".
            timeout_ms: Per-call inference timeout in milliseconds.

        Yields:
            Owned 1-D float32 mono waveforms at 44,100 Hz, one per sentence segment in order.
        """
        self._validate_voice(voice)
        language = self._validate_language(language)
        sentences = self.split_sentences(text, language)

        for sentence in sentences:
            yield self.infer(sentence, voice, language, timeout_ms=timeout_ms)

    def load_voice(self, name: str = DEFAULT_VOICE) -> Voice:
        """Loads one packaged voice preset as a frozen, reusable Voice."""
        if name not in self.VOICES:
            raise ValueError(f"unknown voice {name!r}; expected one of {', '.join(self.VOICES)}")

        voice_path = self._supertone_dir / "voice_styles" / f"{name}.json"
        if not voice_path.is_file():
            raise FileNotFoundError(f"missing voice style file: {voice_path}")

        data = json.loads(voice_path.read_text(encoding="utf-8"))
        arrays: dict[str, np.ndarray] = {}
        voice_shapes = (
            ("style_ttl", (1, self.STYLE_TOKENS, self.TEXT_CHANNELS)),
            ("style_dp", (1, 8, 16)),
        )
        for key, expected_shape in voice_shapes:
            if key not in data or "data" not in data[key] or "dims" not in data[key]:
                raise ValueError(f"voice {name!r} is missing {key} tensor data in {voice_path}")

            value = np.asarray(data[key]["data"], dtype=np.float32).reshape(data[key]["dims"])
            if value.shape != expected_shape or not np.isfinite(value).all():
                raise ValueError(f"voice {name!r} {key} has shape {value.shape}, expected finite {expected_shape}")

            value = np.ascontiguousarray(value, dtype=np.float32)
            value.flags.writeable = False
            arrays[key] = value

        return Voice(name=name, style_ttl=arrays["style_ttl"], style_dp=arrays["style_dp"])

    def prepare_sentence(
        self,
        sentence: str,
        voice: Voice,
        language: str = DEFAULT_LANGUAGE,
    ) -> PreparedSentence:
        """Runs CPU duration prediction and text encoding to build real conditioning inputs for one sentence."""
        self._validate_voice(voice)
        language = self._validate_language(language)

        normalized = self.normalize_text(sentence)
        if not normalized:
            raise ValueError("sentence is empty after normalization")

        tagged = self.tag_sentence(normalized, language)
        ids = self.encode_text_ids(tagged, self._indexer)
        characters = int(ids.shape[1])
        cpu_text_mask = np.ones((1, 1, characters), dtype=np.float32)

        # Writable copies avoid ONNX Runtime or PyNeat views on read-only Voice arrays.
        style_dp = np.array(voice.style_dp, dtype=np.float32, order="C", copy=True)
        style_ttl = np.array(voice.style_ttl, dtype=np.float32, order="C", copy=True)

        (raw_duration,) = self._duration_session.run(
            None, {"text_ids": ids, "style_dp": style_dp, "text_mask": cpu_text_mask}
        )
        duration_s = float(np.asarray(raw_duration, dtype=np.float32).reshape(-1)[0]) / self.speed
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise RuntimeError(f"duration predictor returned invalid duration {duration_s!r} s")

        frames = math.ceil(duration_s * self.SAMPLE_RATE_HZ / self.SAMPLES_PER_FRAME)
        if not 1 <= frames <= self.MAX_LENGTH:
            raise ValueError(
                f"predicted {duration_s:.2f} s needs {frames} frames; the compiled limit is {self.MAX_LENGTH}"
            )

        (raw_text_emb,) = self._text_session.run(
            None, {"text_ids": ids, "style_ttl": style_ttl, "text_mask": cpu_text_mask}
        )
        text_emb = np.asarray(raw_text_emb, dtype=np.float32)
        expected_emb_shape = (1, self.TEXT_CHANNELS, characters)
        if text_emb.shape != expected_emb_shape or not np.isfinite(text_emb).all():
            raise RuntimeError(f"text encoder returned shape {text_emb.shape}, expected finite {expected_emb_shape}")

        return self._build_prepared_sentence(duration_s, frames, text_emb, voice)

    def initial_latent(self, prepared: PreparedSentence) -> np.ndarray:
        """Draws the sentence's noise from the seeded generator and masks it to the predicted duration."""
        return self._rng.standard_normal(self.LATENT_SHAPE, dtype=np.float32) * prepared.latent_mask

    def vector_inputs(self, prepared: PreparedSentence, latent: np.ndarray, step: int) -> list[list[Any]]:
        """Builds PyNeat tensors for one denoising step (one batch-2 call or two batch-1 calls)."""
        calls = self.vector_step_arrays(prepared, latent, step, self.vector_batch_size)
        return [[self.tensor(array) for array in call] for call in calls]

    @classmethod
    def vector_step_arrays(
        cls,
        prepared: PreparedSentence,
        latent: np.ndarray,
        step: int,
        batch_size: int,
    ) -> list[list[np.ndarray]]:
        """Builds float32 input arrays for one denoising step in compiled input order.

        Batch 2 stacks slot 0 (conditional) and slot 1 (unconditional) along axis 0 in one call.
        Batch 1 returns two calls: conditional first, unconditional second.
        """
        if batch_size not in (1, 2):
            raise ValueError(f"batch_size must be 1 or 2, got {batch_size}")

        latent_array = np.asarray(latent, dtype=np.float32)
        if latent_array.shape != cls.LATENT_SHAPE:
            raise ValueError(f"noisy_latent shape {latent_array.shape} != {cls.LATENT_SHAPE}")

        step_embedding = cls.time_sinusoidal(step)
        per_branch: list[list[np.ndarray]] = []

        for branch in prepared.branches:
            values = {**branch, "noisy_latent": latent_array, "time_sinusoidal": step_embedding}
            call = [np.ascontiguousarray(values[name], dtype=np.float32) for name, _ in cls.VECTOR_INPUT_SHAPES]
            for array, (name, expected_shape) in zip(call, cls.VECTOR_INPUT_SHAPES, strict=True):
                if array.shape != expected_shape:
                    raise RuntimeError(f"{name} shape {array.shape} != {expected_shape}")
            per_branch.append(call)

        if batch_size == 2:
            return [[np.stack(pair) for pair in zip(*per_branch, strict=True)]]

        return per_branch

    @classmethod
    def guided_update(
        cls,
        latent: np.ndarray,
        velocities: list[np.ndarray],
        latent_mask: np.ndarray,
    ) -> np.ndarray:
        """Applies classifier-free guidance (4 * cond - 3 * uncond) and one masked Euler step."""
        if len(velocities) != 2:
            raise RuntimeError(
                f"a denoising step needs conditional and unconditional velocities, got {len(velocities)}"
            )

        conditional, unconditional = velocities
        if conditional.shape != cls.LATENT_SHAPE or unconditional.shape != cls.LATENT_SHAPE:
            raise RuntimeError(
                f"unexpected velocity shapes {conditional.shape} and {unconditional.shape}, expected {cls.LATENT_SHAPE}"
            )

        if not (np.isfinite(conditional).all() and np.isfinite(unconditional).all()):
            raise RuntimeError("vector_estimator returned non-finite velocities")

        guided_velocity = (4.0 * conditional - 3.0 * unconditional) / cls.DENOISING_STEPS
        updated = (latent + guided_velocity) * latent_mask

        return np.ascontiguousarray(updated, dtype=np.float32)

    @classmethod
    def trim_waveform(cls, waveform: np.ndarray, duration_s: float) -> np.ndarray:
        """Flattens vocoder output and returns an owned mono float32 array trimmed to duration_s."""
        flat = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if flat.size != cls.WAVEFORM_SAMPLES:
            raise RuntimeError(f"vocoder returned {flat.size} samples, expected {cls.WAVEFORM_SAMPLES}")

        if not np.isfinite(flat).all():
            raise RuntimeError("vocoder returned non-finite audio samples")

        sample_count = int(duration_s * cls.SAMPLE_RATE_HZ)
        if not 1 <= sample_count <= cls.WAVEFORM_SAMPLES:
            raise ValueError(
                f"trimmed sample count {sample_count} from duration {duration_s:.4f} s "
                f"is outside 1..{cls.WAVEFORM_SAMPLES}"
            )

        return np.array(flat[:sample_count], dtype=np.float32, copy=True)

    @classmethod
    def time_sinusoidal(cls, step: int) -> np.ndarray:
        """Builds the [1, 1, 64] float32 sinusoidal timestep input for step in 0..DENOISING_STEPS-1."""
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < cls.DENOISING_STEPS:
            raise ValueError(f"step must be an integer in 0..{cls.DENOISING_STEPS - 1}, got {step!r}")

        ratio = np.float32(step) / np.float32(cls.DENOISING_STEPS)
        angles = ratio * np.float32(1000.0) * cls._TIME_FREQUENCIES
        table = np.concatenate((np.sin(angles), np.cos(angles)))

        return np.ascontiguousarray(table.reshape(1, 1, 64), dtype=np.float32)

    @classmethod
    def pack_rope(cls, rope_bank: np.ndarray, frames: int, characters: int) -> np.ndarray:
        """Selects rows (frames - 1) and (characters - 1) of the RoPE bank and returns HWC [1, 192, 128]."""
        if not 1 <= frames <= cls.MAX_LENGTH or not 1 <= characters <= cls.MAX_LENGTH:
            raise ValueError(f"RoPE lengths frames={frames}, characters={characters} must be in 1..{cls.MAX_LENGTH}")

        packed = np.concatenate([rope_bank[frames - 1], rope_bank[characters - 1]], axis=1)
        return np.ascontiguousarray(packed.transpose(0, 2, 3, 1).reshape(1, cls.MAX_LENGTH, 128), dtype=np.float32)

    @classmethod
    def normalize_text(cls, text: str) -> str:
        """NFKD normalization, emoji removal, plain punctuation, single spaces, and trailing period."""
        normalized = unicodedata.normalize("NFKD", text)
        normalized = cls._EMOJI_PATTERN.sub("", normalized)
        for source, target in cls._TEXT_REPLACEMENTS.items():
            normalized = normalized.replace(source, target)

        normalized = re.sub(r"\s+", " ", normalized).strip()
        if normalized and normalized[-1] not in cls._END_PUNCTUATION:
            normalized += "."

        return normalized

    @staticmethod
    def tag_sentence(sentence: str, language: str) -> str:
        """Wraps a normalized sentence in its language tags, e.g. <en>Hello.</en>."""
        return f"<{language}>{sentence}</{language}>"

    @classmethod
    def character_budget(cls, language: str) -> int:
        """Maximum sentence characters allowed after accounting for <lang>...</lang> tags."""
        language = cls._validate_language(language)
        return cls.MAX_LENGTH - len(cls.tag_sentence("", language))

    @classmethod
    def split_sentences(cls, text: str, language: str = DEFAULT_LANGUAGE) -> list[str]:
        """Normalizes text and splits it into sentences that each fit MAX_LENGTH once tagged."""
        limit = cls.character_budget(language)
        normalized_text = cls.normalize_text(text)
        if not normalized_text:
            raise ValueError("text is empty after normalization")

        sentences: list[str] = []
        for piece in cls._SENTENCE_SPLIT_PATTERN.split(normalized_text):
            piece = cls.normalize_text(piece)
            if not piece:
                continue

            if len(piece) <= limit:
                sentences.append(piece)
                continue

            chunk = ""
            for word in piece.split(" "):
                candidate = f"{chunk} {word}" if chunk else word
                if len(cls.normalize_text(candidate)) <= limit:
                    chunk = candidate
                elif not chunk:
                    raise ValueError(f"a word of {len(word)} characters cannot fit the {limit}-character limit")
                else:
                    sentences.append(cls.normalize_text(chunk))
                    if len(cls.normalize_text(word)) > limit:
                        raise ValueError(f"a word of {len(word)} characters cannot fit the {limit}-character limit")
                    chunk = word

            if chunk:
                sentences.append(cls.normalize_text(chunk))

        if not sentences:
            raise ValueError("text is empty after normalization")

        return sentences

    @classmethod
    def encode_text_ids(cls, tagged: str, indexer: list[int]) -> np.ndarray:
        """Maps a tagged sentence to int64 [1, len(tagged)] unicode indices."""
        if len(tagged) > cls.MAX_LENGTH:
            raise ValueError(f"tagged sentence has {len(tagged)} characters; the compiled limit is {cls.MAX_LENGTH}")

        ids = [indexer[ord(char)] if ord(char) < len(indexer) else -1 for char in tagged]
        unknown = sorted({char for char, index in zip(tagged, ids, strict=True) if index < 0})
        if unknown:
            raise ValueError(f"characters the model has no index for: {unknown!r}")

        return np.asarray([ids], dtype=np.int64)

    @staticmethod
    def tensor(value: np.ndarray) -> Any:
        """Copies a float32 array into an owned HWC PyNeat tensor."""
        # A writable C-order copy avoids DLPack views of read-only or broadcast arrays.
        owned = np.array(value, dtype=np.float32, order="C", copy=True)
        return pyneat.Tensor.from_numpy(owned, copy=True, layout=pyneat.TensorLayout.HWC)

    @staticmethod
    def first_output(result: Any, component: str, timeout_ms: int) -> np.ndarray:
        """Extracts the first float32 output tensor from a PyNeat runner result as an owned copy."""
        if isinstance(result, (list, tuple)):
            tensors = result
        elif hasattr(result, "tensors"):
            tensors = result.tensors
        elif getattr(result, "tensor", None) is not None:
            tensors = [result.tensor]
        else:
            tensors = []

        if not tensors:
            raise RuntimeError(f"{component} returned nothing within {timeout_ms} ms")

        return np.array(tensors[0].to_numpy(copy=False), dtype=np.float32, copy=True)

    def _build_prepared_sentence(
        self,
        duration_s: float,
        frames: int,
        text_emb: np.ndarray,
        voice: Voice,
    ) -> PreparedSentence:
        characters = int(text_emb.shape[2])

        latent_mask = np.zeros((1, self.MAX_LENGTH, 1), dtype=np.float32)
        latent_mask[:, :frames] = 1.0
        latent_mask.flags.writeable = False

        text_mask = np.zeros((1, 1, self.MAX_LENGTH), dtype=np.float32)
        text_mask[..., :characters] = 1.0
        text_mask.flags.writeable = False

        padded_text = np.zeros((1, self.MAX_LENGTH, self.TEXT_CHANNELS), dtype=np.float32)
        padded_text[:, :characters] = text_emb.transpose(0, 2, 1)
        padded_text.flags.writeable = False

        unconditional_text = np.ascontiguousarray(
            np.broadcast_to(
                self._runtime_data["unconditional_text"].transpose(0, 2, 1),
                (1, self.MAX_LENGTH, self.TEXT_CHANNELS),
            ),
            dtype=np.float32,
        )
        unconditional_text.flags.writeable = False

        rope_tables = self.pack_rope(self._runtime_data["rope_sin_cos_by_length"], frames, characters)
        rope_tables.flags.writeable = False

        shared = {
            "latent_mask": latent_mask,
            "text_mask": text_mask,
            "rope_tables": rope_tables,
        }
        conditional = {
            "text_emb": padded_text,
            "style_ttl": voice.style_ttl,
            "style_key": self._runtime_data["conditional_style_key"],
            **shared,
        }
        unconditional = {
            "text_emb": unconditional_text,
            "style_ttl": self._runtime_data["unconditional_style_value"],
            "style_key": self._runtime_data["unconditional_style_key"],
            **shared,
        }

        return PreparedSentence(
            duration_s=duration_s,
            frames=frames,
            characters=characters,
            latent_mask=latent_mask,
            branches=(conditional, unconditional),
        )

    def _run_component(self, component: str, tensors: list[Any], *, timeout_ms: int) -> np.ndarray:
        if component == "vector_estimator":
            if self._vector_runner is None:
                self._vector_runner = self._build_runner(self.vector_estimator, tensors)
            runner = self._vector_runner
        elif component == "vocoder":
            if self._vocoder_runner is None:
                self._vocoder_runner = self._build_runner(self.vocoder, tensors)
            runner = self._vocoder_runner
        else:
            raise ValueError(f"unknown component {component!r}")

        result = runner.run(tensors, timeout_ms=timeout_ms)
        return self.first_output(result, component, timeout_ms)

    @staticmethod
    def _build_runner(model: Any, seeds: list[Any]) -> Any:
        run_options = pyneat.RunOptions()
        run_options.queue_depth = 2
        run_options.output_memory = pyneat.OutputMemory.Owned

        return model.build(seeds, run_options=run_options)

    @staticmethod
    def _validate_settings(*, seed: int, speed: float) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"seed must be an integer, got {seed!r}")

        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
            raise ValueError(f"speed must be a positive finite number, got {speed!r}")

    @staticmethod
    def _validate_voice(voice: Voice) -> None:
        if not isinstance(voice, Voice):
            raise TypeError(f"expected Voice from load_voice(), got {type(voice).__name__}")

    @classmethod
    def _validate_language(cls, language: str) -> str:
        if not isinstance(language, str) or not cls._LANGUAGE_PATTERN.match(language):
            raise ValueError(f"language must be a two-letter lowercase code such as 'en', got {language!r}")

        return language

    @classmethod
    def _find_package_files(cls, model_package_dir: Path) -> tuple[Path, Path, Path, Path]:
        """Finds both MPKs of one build, supertonic_runtime_data.npz, and supertonic-3/."""
        if model_package_dir.suffix.lower() == ".zip":
            raise ValueError(f"unzip the downloaded package and pass the directory it creates, not {model_package_dir}")

        if not model_package_dir.is_dir():
            raise NotADirectoryError(
                f"expected the directory created by unzipping the model package: {model_package_dir}"
            )

        roles = ("vector_estimator", "vocoder")
        archives: dict[str, Path] = {}
        builds: set[str] = set()

        for archive in sorted(model_package_dir.glob("*_mpk.tar.gz")):
            stem = archive.name.removesuffix("_mpk.tar.gz")
            role = next((candidate for candidate in roles if stem.endswith(f"_{candidate}")), None)
            if role is None or not archive.is_file() or not archive.match(f"supertonic_3_?*_{role}_mpk.tar.gz"):
                raise ValueError(f"not a supertonic_3 vector_estimator or vocoder MPK: {archive}")

            if role in archives:
                raise ValueError(f"more than one {role} MPK: {archives[role]} and {archive}")

            archives[role] = archive
            builds.add(stem.removesuffix(f"_{role}"))

        for role in roles:
            if role not in archives:
                raise FileNotFoundError(
                    f"no {role} MPK named supertonic_3_<build>_{role}_mpk.tar.gz in {model_package_dir}"
                )

        if len(builds) > 1:
            raise ValueError(
                f"the vector_estimator and vocoder MPKs come from different builds: "
                f"{archives['vector_estimator']}, {archives['vocoder']}"
            )

        runtime_data = model_package_dir / cls.RUNTIME_DATA_FILE
        if not runtime_data.is_file():
            raise FileNotFoundError(f"missing runtime data file: {runtime_data}")

        supertone_dir = model_package_dir / cls.SUPERTONE_DIR
        required_files = [
            "onnx/unicode_indexer.json",
            "onnx/duration_predictor.onnx",
            "onnx/text_encoder.onnx",
            *(f"voice_styles/{voice}.json" for voice in cls.VOICES),
        ]
        missing = [relative for relative in required_files if not (supertone_dir / relative).is_file()]
        if missing:
            raise FileNotFoundError(f"{supertone_dir} is missing {', '.join(missing)}")

        return archives["vector_estimator"], archives["vocoder"], runtime_data, supertone_dir

    @staticmethod
    def _load_indexer(path: Path) -> list[int]:
        indexer = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(indexer, list)
            or not indexer
            or not all(isinstance(entry, int) and not isinstance(entry, bool) for entry in indexer)
        ):
            raise ValueError(f"expected a non-empty list of character indices in {path}")

        return indexer

    @classmethod
    def _load_runtime_data(cls, path: Path) -> dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as archive:
            missing = sorted(set(cls._RUNTIME_SHAPES) - set(archive.files))
            if missing:
                raise KeyError(f"{path} is missing required runtime arrays: {', '.join(missing)}")

            arrays: dict[str, np.ndarray] = {}
            for key, expected_shape in cls._RUNTIME_SHAPES.items():
                value = np.ascontiguousarray(archive[key], dtype=np.float32)
                if value.shape != expected_shape or not np.isfinite(value).all():
                    raise ValueError(f"{path.name}:{key} has shape {value.shape}, expected finite {expected_shape}")
                value.flags.writeable = False
                arrays[key] = value

        return arrays

    @staticmethod
    def _load_cpu_sessions(onnx_dir: Path) -> tuple[Any, Any]:
        """Opens the CPU ONNX Runtime sessions for duration prediction and text encoding."""
        sessions = []
        for filename in ("duration_predictor.onnx", "text_encoder.onnx"):
            options = ort.SessionOptions()
            options.intra_op_num_threads = min(8, os.cpu_count() or 1)
            options.inter_op_num_threads = 1
            sessions.append(
                ort.InferenceSession(str(onnx_dir / filename), sess_options=options, providers=["CPUExecutionProvider"])
            )

        return sessions[0], sessions[1]


@dataclass(frozen=True, eq=False)
class Voice:
    """Reusable packaged voice style embeddings.

    Attributes:
        name: Packaged voice preset name (F1-F5 or M1-M5).
        style_ttl: Read-only float32 [1, 50, 256] text-to-latent style tensor.
        style_dp: Read-only float32 [1, 8, 16] duration-predictor style tensor.
    """

    name: str
    style_ttl: np.ndarray
    style_dp: np.ndarray


@dataclass(frozen=True, eq=False)
class PreparedSentence:
    """Real CPU conditioning, masks, and RoPE tables shared across a sentence's denoising steps.

    Attributes:
        duration_s: Predicted sentence duration in seconds after applying speed.
        frames: Active latent frame count (1..192) derived from duration_s.
        characters: Active tagged character count (1..192).
        latent_mask: Read-only float32 [1, 192, 1] binary frame mask.
        branches: (conditional, unconditional) mappings of read-only float32 HWC tensors.
    """

    duration_s: float
    frames: int
    characters: int
    latent_mask: np.ndarray
    branches: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]


def _parse_args(argv: list[str] | None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--text", required=True, help="text to synthesize")
    parser.add_argument(
        "--voice",
        default=Supertonic3.DEFAULT_VOICE,
        choices=Supertonic3.VOICES,
        help=f"packaged voice preset (default: {Supertonic3.DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--language",
        default=Supertonic3.DEFAULT_LANGUAGE,
        help=f"two-letter lowercase language code (default: {Supertonic3.DEFAULT_LANGUAGE})",
    )
    parser.add_argument("--output", type=Path, required=True, help="44.1 kHz mono WAV file to write")
    args = parser.parse_args(argv)

    if args.output.is_dir():
        parser.error(f"expected a WAV output file path, got directory: {args.output}")

    try:
        Supertonic3.split_sentences(args.text, args.language)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    return parser, args


def main(argv: list[str] | None = None) -> int:
    parser, args = _parse_args(argv)
    try:
        model = Supertonic3(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        voice = model.load_voice(args.voice)
        segments = model.synthesize(args.text, voice, args.language)
        with wave.open(str(args.output), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(model.SAMPLE_RATE_HZ)

            for count, audio in enumerate(segments, start=1):
                pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
                stream.writeframes(pcm.tobytes())

            duration_s = stream.getnframes() / model.SAMPLE_RATE_HZ

    print(f"wrote {args.output}: {duration_s:.2f} s ({count} segments, {model.SAMPLE_RATE_HZ} Hz mono)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
