"""Score the intelligibility of BlueV3's speech on FLEURS English prompts on a DevKit.

See docs/getting-started.md for setup. Synthesize each prompt, transcribe the audio with the packaged Wav2Vec2
recognizer, and report the word error rate, which includes the recognizer's own errors. baseline_accuracy.py scores
the FP32 graphs with the same prompts and recognizer.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import model_report
import numpy as np
from inference import BlueV3
from model_inputs import fleurs, subset
from model_inputs.package import model_package, runtime_directory
from model_report import speech_error_rates
from utils.accuracy_helpers import DATASET, Recognizer, parse_args


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[list[str], int]:
    # Several speakers read the same FLEURS prompt. Only the text enters synthesis, so each prompt counts once.
    prompts = sorted({recording.transcription for recording in fleurs.recordings(dataset_dir)})
    return subset.sample(prompts, limit), len(prompts)


def verify_guidance(tts: BlueV3) -> None:
    """Check both batch slots of the compiled estimator against the unbatched float graph before scoring speech."""
    with np.load(tts.runtime_dir / "guidance.npz") as reference:
        prepared = tts.prepare_sentence(reference["ids"].tolist(), int(reference["seed"]))
        references = reference["velocities"]
    shape = (tts.DENOISING_STEPS, tts.GUIDANCE_BATCH, prepared.frames, tts.LATENT_CHANNELS)
    if references.shape != shape:
        raise ValueError(f"expected guidance references of shape {shape}, got {references.shape}")

    latent = prepared.noise
    for step, expected in enumerate(references):
        actual = tts.velocities(prepared, latent, step)[:, 0, : prepared.frames]
        errors = np.linalg.norm(actual - expected, axis=(1, 2))
        swapped = np.linalg.norm(actual - expected[::-1], axis=(1, 2))
        # Each prediction must be nearer its own slot than the other one and beat a zero prediction.
        if not np.all(errors < np.minimum(swapped, np.linalg.norm(expected, axis=(1, 2)))):
            raise ValueError(f"guidance mismatch at step {step}: errors {errors}, swapped {swapped}")

        # Advance with the reference, so an earlier step's error cannot change the comparison.
        padded = np.zeros((tts.GUIDANCE_BATCH, *tts.LATENT_SHAPE), np.float32)
        padded[:, 0, : prepared.frames] = expected
        latent = tts.guided_update(prepared, latent, padded)

    model_report.log(f"verified both guidance slots against FP32 at all {tts.DENOISING_STEPS} steps")


def predict(tts: BlueV3, references: list[str]) -> tuple[list[str], float]:
    """Return the transcript of each synthesized prompt and the seconds spent on synthesis.

    Prompts run one at a time because the recognizer takes most of the stage on the CPU cores the text models use.
    """
    recognizer = Recognizer(tts.runtime_dir)
    transcripts = []
    seconds = 0.0
    for count, text in enumerate(references, start=1):
        started = time.perf_counter()
        waveform = tts.synthesize(text)
        seconds += time.perf_counter() - started

        transcript = recognizer.transcribe(waveform, tts.SAMPLE_RATE_HZ)
        if not transcript:
            model_report.log(f"empty transcript for prompt {count}: every word counts as deleted")
        transcripts.append(transcript)
        if count % 10 == 0:
            model_report.log(f"scored {count} of {len(references)} prompts")

    return transcripts, seconds


def evaluate(references: list[str], available: int, transcripts: list[str], seconds: float) -> dict[str, Any]:
    rates = speech_error_rates.error_rates(references, transcripts, "en")

    return {
        "metrics": {"wer": rates["wer"]},
        "split": fleurs.SPLIT,
        "evaluated_samples": len(references),
        "available_samples": available,
        "details": {"inference_seconds": round(seconds, 1)},
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(__doc__, argv)
    references, available = load_dataset(args.dataset_dir, args.limit)

    runtime_dir = runtime_directory(
        args.mpks["vector_estimator"],
        args.resources,
        component="vector_estimator",
        folder=BlueV3.RUNTIME_DIR,
        marker="text_encoder.onnx",
    )

    with (
        model_package("blue_v3", args.mpks, {BlueV3.RUNTIME_DIR: runtime_dir}) as model_package_dir,
        BlueV3(model_package_dir) as tts,
    ):
        verify_guidance(tts)
        transcripts, seconds = predict(tts, references)

    result = evaluate(references, available, transcripts, seconds)
    model_report.from_accuracy({DATASET: result}).save(args.output)
    print(json.dumps({DATASET: {"wer": round(result["metrics"]["wer"], 4)}}))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
