"""Score the FP32 Parakeet TDT 0.6B v3 graphs on FLEURS English test as accuracy.py scores the package, on a host
CPU.

Run it from the repository root, on a host with the Model Compiler's Python packages and the accuracy
requirements installed:

    PYTHONPATH=tools python models/parakeet_tdt_0_6b_v3/scripts/fp32_baseline_accuracy.py \\
        --weights <weights.pth from convert.py> --graphs <export directory> \\
        --dataset fleurs-en-us-test=<extracted dataset> --output fp32-baseline.json

It reads the ONNX graphs and runtime files surgery.py writes for the w8a16 build profile, and exports them from
--weights when --graphs does not exist yet. benchmark_runtime.Transcriber then runs unchanged except for where
the tensors go: the encoder runs as FP32 ONNX on ONNX Runtime in place of the compiled package, and the
predictor and joiner run unquantized. The windows, the log-mel frontend, the greedy decoding, the recording
order and the scorer are the ones accuracy.py uses, so the scores differ from the DevKit's only by the BF16
encoder and the INT8 CPU graphs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import onnxruntime as ort
from benchmark_runtime import Transcriber, encoded_rows, load_frontend
from model_inputs import fleurs
from model_report import speech_accuracy, speech_error_rates
from tokenizers import Tokenizer

BUILD_PROFILE = "w8a16"


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FP32Transcriber(Transcriber):
    """benchmark_runtime.Transcriber with the FP32 ONNX encoder, predictor and joiner on the host CPU."""

    def __init__(self, graphs: dict[str, Path], threads: int):
        package = graphs["model"].parent
        self.config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        self.frontend = load_frontend(package)
        self.tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
        self.encoder = session(graphs["model"], threads)
        self.predictor, self.joiner = (session(graphs[name], 1) for name in ("predictor", "joiner"))
        self.runner = None

    def encode(self, inputs):
        # The Model API takes a 4D tensor channels last and the ONNX graph channels first. Every encoder input
        # has one channel, so the reshape keeps the element order.
        feeds = {port.name: inputs[port.name].reshape(port.shape) for port in self.encoder.get_inputs()}
        (encoded,) = self.encoder.run(None, feeds)
        return encoded_rows(self.config, encoded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="weights.pth from convert.py, to export the graphs from")
    parser.add_argument("--graphs", type=Path, required=True, help="surgery.py's output directory")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="encoder ONNX Runtime threads")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args()
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<directory>")
    # surgery.py needs PyTorch and the registry tooling, which scoring exported graphs does not.
    import surgery

    graphs_dir = args.graphs.resolve()
    graphs = {name: graphs_dir / filename for name, filename in surgery.GRAPHS.items()}
    if not graphs_dir.exists():
        if args.weights is None:
            parser.error("--weights is required to export the FP32 graphs")
        parameters = surgery.component_parameters(surgery.MODEL_DIR, BUILD_PROFILE, surgery.COMPONENT_ID)
        surgery.prepare_model(args.weights.resolve(strict=True), graphs_dir, surgery.Window.from_parameters(parameters))

    dataset = Path(dataset_dir)
    available = fleurs.recordings(dataset)
    recordings = fleurs.sample(available, args.limit)
    audio = (fleurs.read_audio(dataset, recording) for recording in recordings)
    with FP32Transcriber(graphs, args.threads) as transcriber:
        transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
            transcriber.transcribe, audio, total=len(recordings)
        )
    references = [recording.transcription for recording in recordings]
    result = {
        "dataset": accuracy.DATASET,
        "split": fleurs.SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": len(available),
        "precision": "fp32",
        "inference_seconds": round(inference_seconds, 1),
        "metrics": speech_error_rates.error_rates(references, transcripts, accuracy.TRANSCRIPT_LANGUAGE),
        "transcripts": [
            dict(file=recording.filename, reference=recording.transcription, transcript=text)
            for recording, text in zip(recordings, transcripts, strict=True)
        ],
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
