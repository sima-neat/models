"""Score BlueV3 in FP32 on a host. See docs/local-accuracy-development.md for setup.

Reuse accuracy.py's prompts, recognizer and scorer, and the inference class's text models, noise, guidance and peak
limit. Run the converted estimator and vocoder in ONNX Runtime in place of the MPKs, one guidance branch per call.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import accuracy
import numpy as np
from inference import BlueV3, PreparedSentence
from model_registry.model import conversion_outputs
from model_report import onnx_baseline
from runtime_inputs import stage_runtime_files

MODEL_DIR = Path(__file__).resolve().parents[1]
CONDITIONS = (
    "Noa at speed 1, eight steps with guidance scale 4 and seed 11 plus the chunk index, "
    "Wav2Vec2 Base 960h with quantized ONNX weights, greedy CTC decoding and Whisper English normalization"
)


class FP32BlueV3(BlueV3):
    def __init__(self, converted_dir: Path, runtime_dir: Path) -> None:
        self._load_runtime_files(runtime_dir)
        self.graphs = {
            converted_dir / name: onnx_baseline.open_session(converted_dir / name)
            for name in ("vector_estimator.onnx", "vocoder.onnx")
        }
        self.estimator, self.waveform_decoder = self.graphs.values()

    def close(self) -> None:
        pass

    @staticmethod
    def tensor(value: np.ndarray) -> np.ndarray:
        return value

    def velocities(self, prepared: PreparedSentence, latent: np.ndarray, step: int) -> np.ndarray:
        inputs = self.vector_inputs(prepared, latent, step)
        names = [port.name for port in self.estimator.get_inputs()]
        branches = []
        for slot in range(self.GUIDANCE_BATCH):
            feeds = {name: channels_first(value[slot]) for name, value in zip(names, inputs, strict=True)}
            (velocity,) = self.estimator.run(None, feeds)
            branches.append(velocity.transpose(0, 2, 3, 1)[0])

        return np.stack(branches)

    def vocode(self, latent: np.ndarray) -> np.ndarray:
        (frames,) = self.waveform_decoder.run(None, {"latent": channels_first(latent)})
        return frames.transpose(0, 2, 3, 1).reshape(-1)


def channels_first(value: np.ndarray) -> np.ndarray:
    """One HWC tensor as the [1, C, H, W] input of the converted graph."""
    return np.ascontiguousarray(value.transpose(2, 0, 1)[None], dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    references, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        references = references[:1]

    with tempfile.TemporaryDirectory() as temporary:
        runtime_dir = Path(temporary) / BlueV3.RUNTIME_DIR
        _, _, *runtime_files = conversion_outputs(MODEL_DIR)
        stage_runtime_files([(name, args.model_dir / name) for name in runtime_files], runtime_dir)
        tts = FP32BlueV3(args.model_dir, runtime_dir)
        transcripts, seconds = accuracy.predict(tts, references)

    if args.validate_only:
        return 0

    result = accuracy.evaluate(references, available, transcripts, seconds)
    onnx_baseline.save(args, tts.graphs, references, available, result["metrics"], CONDITIONS, split=result["split"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
