"""Score the four original BlueV3 ONNX graphs against the same prompts as accuracy.py.

Run on the host with requirements-accuracy.txt installed. Give --checkpoint the pinned upstream folder
containing onnx_plain/ and voices/, and --resources the package folder containing blue_v3/.
Use --dataset fleurs-en-us-test=<directory>, --limit 100 and --output <path to a JSON file>.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np


class FloatPipeline:
    """Run the original dynamically sized graph with its built-in guidance and Euler update."""

    def __init__(self, checkpoint: Path):
        graphs = checkpoint / "onnx_plain"
        self.duration = accuracy.cpu_session(graphs / "duration_predictor_style.onnx", spin=False)
        self.encoder = accuracy.cpu_session(graphs / "text_encoder.onnx")
        self.vector = accuracy.cpu_session(graphs / "vector_estimator.onnx")
        self.vocoder = accuracy.cpu_session(graphs / "vocoder.onnx")
        voice = json.loads((checkpoint / "voices/noa.json").read_text(encoding="utf-8"))
        self.speed = voice["speed_scale"]["en"]
        self.style_dp = np.asarray(voice["style_dp"]["data"], np.float32).reshape(voice["style_dp"]["dims"])
        self.style = np.asarray(voice["style_ttl"]["data"], np.float32).reshape(voice["style_ttl"]["dims"])

    def raw(self, ids: list[int], seed: int) -> np.ndarray:
        feeds = {"text_ids": np.asarray([ids], np.int64), "text_mask": np.ones((1, 1, len(ids)), np.float32)}
        seconds = self.duration.run(None, {**feeds, "style_dp": self.style_dp})[0] / self.speed
        samples = int(float(seconds.item()) * accuracy.SAMPLE_RATE)
        frames = (samples + accuracy.SAMPLES_PER_FRAME - 1) // accuracy.SAMPLES_PER_FRAME
        embedding = self.encoder.run(None, {**feeds, "style_ttl": self.style})[0]
        latent = np.random.RandomState(seed).randn(1, accuracy.CHANNELS, frames).astype(np.float32)
        inputs = {
            "text_emb": embedding,
            "style_ttl": self.style,
            "text_mask": feeds["text_mask"],
            "latent_mask": np.ones((1, 1, frames), np.float32),
            "total_step": np.array([accuracy.STEPS], np.float32),
            "cfg_scale": np.array([4.0], np.float32),
        }
        for step in range(accuracy.STEPS):
            inputs["current_step"] = np.array([step], np.float32)
            inputs["noisy_latent"] = latent
            latent = self.vector.run(None, inputs)[0]
        return self.vocoder.run(None, {"latent": latent})[0].reshape(-1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--dataset", type=accuracy.parse_dataset, required=True, metavar="NAME=DIRECTORY")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many unique prompts")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the FP32 baseline")
    args = parser.parse_args(argv)
    pipeline = FloatPipeline(args.checkpoint)
    entry = accuracy.score(pipeline.raw, args.resources / "blue_v3", args.dataset, args.limit)
    args.output.write_text(json.dumps({accuracy.DATASET: entry}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({accuracy.DATASET: {"wer": round(entry["metrics"]["wer"], 4)}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
