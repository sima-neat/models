"""Score the FP32 Parakeet TDT 0.6B v3 graphs on FLEURS English test with accuracy.py's pipeline and scorer, on
a host CPU.

Run it from the repository root, on a host with the Model Compiler's Python packages and the accuracy
requirements installed:

    PYTHONPATH=tools python models/parakeet_tdt_0_6b_v3/scripts/fp32_baseline_accuracy.py \\
        --weights <weights.pth from convert.py> --graphs <export directory> \\
        --dataset fleurs-en-us-test=<extracted dataset> --output fp32-baseline.json

It reads the ONNX graphs and runtime files surgery.py writes for the w8a16 build profile, and exports them from
--weights when --graphs does not exist yet. benchmark_runtime.Transcriber then runs unchanged except for where
the tensors go: the encoder runs as FP32 ONNX on ONNX Runtime in place of the compiled package, and the
predictor and joiner run unquantized. The windows, the log-mel frontend, the greedy decoding, the recording
order and the scorer are accuracy.py's own, so the scores differ from the DevKit's only by the BF16 encoder and
the INT8 CPU graphs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import accuracy
import onnxruntime as ort
from benchmark_runtime import Transcriber, encoded_rows, load_frontend, read_audio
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

    directory = Path(dataset_dir)
    available = accuracy.recordings(directory)
    selected = accuracy.sample(available, args.limit)
    references, transcripts = [], []
    started = time.monotonic()
    with FP32Transcriber(graphs, args.threads) as transcriber:
        for row in selected:
            audio = read_audio(directory / "audio" / accuracy.SPLIT / row[1])
            if len(audio) != int(row[5]):
                raise SystemExit(f"FLEURS sample count differs from the TSV: {row[1]}")
            references.append(row[2])
            transcripts.append(accuracy.transcribe(transcriber, audio))
    result = {
        "dataset": accuracy.DATASET,
        "split": accuracy.SPLIT,
        "evaluated_samples": len(selected),
        "available_samples": len(available),
        "precision": "fp32",
        "inference_seconds": round(time.monotonic() - started, 1),
        "metrics": accuracy.scores(references, transcripts),
        "transcripts": [
            dict(file=row[1], reference=reference, transcript=text)
            for row, reference, text in zip(selected, references, transcripts, strict=True)
        ],
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
