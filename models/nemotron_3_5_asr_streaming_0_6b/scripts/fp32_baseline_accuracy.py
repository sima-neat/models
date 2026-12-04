"""Score the FP32 source model on FLEURS English test as accuracy.py scores the package, on a host CPU.

Run it from the repository root, on a host with PyTorch, transformers, onnxsim and the accuracy requirements:

    PYTHONPATH=tools python models/nemotron_3_5_asr_streaming_0_6b/scripts/fp32_baseline_accuracy.py \\
        --weights <weights.pth from convert.py> --graphs <export directory> \\
        --dataset fleurs-en-us-test=<extracted dataset> --output fp32-baseline.json

It reads the FP32 encoder, predictor and joiner graphs and the runtime files surgery.py exports from the bundled
checkpoint, and exports them first when --graphs does not exist. benchmark_runtime.Transcriber then runs
unchanged except for where the tensors go: the encoder runs as FP32 ONNX on ONNX Runtime instead of the BF16 MPK,
and the predictor and joiner run unquantized instead of INT8. Windowing, the log-mel frontend, greedy decoding,
the language prompt, the recording order and the scorer are the ones accuracy.py uses, so the difference is the
BF16 encoder and the INT8 CPU models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from benchmark_runtime import CPU_GRAPHS, Transcriber
from model_inputs import fleurs
from model_registry.compile_script import component_parameters
from model_report import speech_accuracy, speech_error_rates
from surgery import ENCODER_GRAPH, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
# The build profile whose chunk profile the baseline exports and scores.
BUILD_PROFILE = "w8a16"


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FP32Transcriber(Transcriber):
    """benchmark_runtime.Transcriber with the FP32 ONNX encoder, predictor and joiner on the host CPU."""

    def __init__(self, graphs: Path, threads: int, language: str) -> None:
        self.load_package(graphs)
        self.language_prompt = self.prompt_index(language)
        self.encoder = session(graphs / ENCODER_GRAPH, threads)
        self.predictor, self.joiner = (session(graphs / f"{name}.onnx", 1) for name in CPU_GRAPHS)
        self.input_shapes = {value.name: list(value.shape) for value in self.encoder.get_inputs()}
        self.output_names = [value.name for value in self.encoder.get_outputs()]
        # A recording starts from zero states, as on the DevKit.
        self.zero_states = {name: np.zeros(shape, np.float32) for name, shape in self.input_shapes.items()}
        self.run = None

    def tensor(self, value: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(value, dtype=np.float32)

    def encode(self, inputs: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        feeds = {}
        for name, shape in self.input_shapes.items():
            value = np.asarray(inputs[name], dtype=np.float32)
            # The runtime lays tensors out for the accelerator. Only axes of size 1 move, so a reshape keeps
            # every element in place.
            if [dim for dim in value.shape if dim != 1] != [dim for dim in shape if dim != 1]:
                raise ValueError(f"{name}: {value.shape} does not reshape to the FP32 encoder input {shape}")
            feeds[name] = value.reshape(shape)
        outputs = dict(zip(self.output_names, self.encoder.run(None, feeds), strict=True))
        encoded = outputs[self.config["encoded_output"]]
        if not np.isfinite(encoded).all():
            raise RuntimeError("the encoder returned non-finite features")
        return encoded, outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="weights.pth from convert.py, to export a missing --graphs")
    parser.add_argument("--graphs", type=Path, required=True, help="FP32 export directory, created when missing")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="encoder ONNX Runtime threads")
    parser.add_argument("--limit", type=int, help="measure a seeded sample of recordings")
    args = parser.parse_args()
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<extracted directory>")
    graphs = args.graphs.resolve()
    if not graphs.exists():
        if args.weights is None:
            parser.error(f"{graphs} does not exist; pass --weights to export the FP32 graphs")
        prepare_model(
            args.weights.resolve(strict=True), graphs, component_parameters(MODEL_DIR, BUILD_PROFILE, "model")
        )

    dataset = Path(dataset_dir)
    available = fleurs.recordings(dataset)
    recordings = fleurs.sample(available, args.limit)
    audio = (fleurs.read_audio(dataset, recording) for recording in recordings)
    with FP32Transcriber(graphs, args.threads, accuracy.PROMPT_LANGUAGE) as transcriber:
        transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
            transcriber.transcribe, audio, total=len(recordings)
        )
    references = [recording.transcription for recording in recordings]
    result = {
        "dataset": accuracy.DATASET,
        "split": fleurs.SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": len(available),
        "language": accuracy.PROMPT_LANGUAGE,
        "precision": "fp32",
        "inference_seconds": round(inference_seconds, 1),
        "metrics": speech_error_rates.error_rates(references, transcripts, accuracy.TRANSCRIPT_LANGUAGE),
        "transcripts": [
            {"file": recording.filename, "reference": recording.transcription, "transcript": text}
            for recording, text in zip(recordings, transcripts, strict=True)
        ],
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
