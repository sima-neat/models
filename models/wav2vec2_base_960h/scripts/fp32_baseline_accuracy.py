"""Score the converted FP32 ONNX with the same FLEURS windows and speech scorer as the DevKit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np
from model_inputs import fleurs
from model_report import speech_accuracy, speech_error_rates


class IdentityFrontend:
    """Pass the normalized window to the full FP32 graph, which includes its frontend."""

    def run(self, _outputs, inputs):
        return [inputs["input_values"]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    dataset_id, separator, directory = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<directory>")

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = accuracy.CPU_THREADS
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    transcriber = accuracy.Transcriber.__new__(accuracy.Transcriber)
    transcriber.vocab = json.loads((Path(__file__).parent / "vocab.json").read_text(encoding="utf-8"))
    transcriber.window_samples = session.get_inputs()[0].shape[1]
    transcriber.frontend = IdentityFrontend()
    transcriber.encode = lambda features: np.asarray(session.run(None, {"input_values": features})[0]).reshape(
        -1, len(transcriber.vocab)
    )
    dataset = Path(directory)
    rows = fleurs.sample(fleurs.recordings(dataset), args.limit)
    transcripts, _ = speech_accuracy.transcribe_recordings(
        transcriber.transcribe, (fleurs.read_audio(dataset, row) for row in rows), total=len(rows)
    )
    metrics = speech_error_rates.error_rates([row.transcription for row in rows], transcripts, "en")
    result = {"dataset": dataset_id, "evaluated_samples": len(rows), "metrics": metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
