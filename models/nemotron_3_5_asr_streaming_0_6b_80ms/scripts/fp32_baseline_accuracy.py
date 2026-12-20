r"""Score the FP32 source model on FLEURS English test on a host CPU, the way accuracy.py scores the package.

The script reads the FP32 encoder, predictor and joiner graphs and the runtime files the conversion writes beside
--model. inference.py's Nemotron_3_5_AsrStreaming_0_6b_80ms then runs unchanged except where the tensors go: ONNX
Runtime runs the FP32 encoder in place of the BF16 MPK, and the predictor and joiner run unquantized in place of
INT8. Windowing, the log-mel frontend, greedy decoding, the language prompt, the recording order and the scorer are
the ones accuracy.py uses, so the difference is the BF16 encoder and the INT8 CPU models.

The fp32_baseline entry in model.yaml scores all 647 FLEURS recordings, which is what the script scores without
--limit. The accuracy stage scores a seeded sample of 200, the number accuracy.samples sets. Add --limit 200 to
score that same sample.

Set dataset to the extracted fleurs-en-us-test directory. From the repository root, with convert.py's output in
build/nemotron_3_5_asr_streaming_0_6b_80ms/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install -r models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/requirements-accuracy.txt
    python models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/fp32_baseline_accuracy.py \
        --model build/nemotron_3_5_asr_streaming_0_6b_80ms/onnx/model.onnx \
        --dataset "fleurs-en-us-test=$dataset" \
        --output build/nemotron_3_5_asr_streaming_0_6b_80ms/fp32-baseline.json

It writes build/nemotron_3_5_asr_streaming_0_6b_80ms/fp32-baseline.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from inference import Nemotron_3_5_AsrStreaming_0_6b_80ms
from model_inputs import fleurs


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1

    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FP32Transcriber(Nemotron_3_5_AsrStreaming_0_6b_80ms):
    """inference.py's Nemotron_3_5_AsrStreaming_0_6b_80ms with FP32 ONNX models on the host CPU."""

    def __init__(self, encoder_graph: Path, threads: int) -> None:
        converted_dir = encoder_graph.parent
        self.config, self.prompts, self.filters, self.window, self.tokenizer = self._load_assets(converted_dir)

        self.encoder = session(encoder_graph, threads)
        self.predictor, self.joiner = (session(converted_dir / f"{name}.onnx", 1) for name in self.CPU_GRAPHS)

        self.input_shapes = {value.name: list(value.shape) for value in self.encoder.get_inputs()}
        self.output_names = [value.name for value in self.encoder.get_outputs()]

        # A recording starts from zero states, as on the DevKit.
        self.zero_states = {name: np.zeros(shape, np.float32) for name, shape in self.input_shapes.items()}
        self.run = None
        self._active_state = None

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


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="the converted model.onnx, with the rest beside it")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="encoder ONNX Runtime threads")
    parser.add_argument("--limit", type=int, help="measure a seeded sample of recordings")
    args = parser.parse_args(argv)

    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    recordings, available = accuracy.load_dataset(args.dataset_dir, args.limit)

    with FP32Transcriber(args.model.resolve(strict=True), args.threads) as transcriber:
        transcripts, inference_seconds = accuracy.predict(transcriber, args.dataset_dir, recordings)

    metrics = accuracy.evaluate(recordings, transcripts)

    result = {
        "dataset": accuracy.DATASET,
        "split": fleurs.SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": available,
        "language": accuracy.PROMPT_LANGUAGE,
        "precision": "fp32",
        "inference_seconds": round(inference_seconds, 1),
        "metrics": metrics,
        "transcripts": [
            {"file": recording.filename, "reference": recording.transcription, "transcript": text}
            for recording, text in zip(recordings, transcripts, strict=True)
        ],
    }

    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in metrics.items()}))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
