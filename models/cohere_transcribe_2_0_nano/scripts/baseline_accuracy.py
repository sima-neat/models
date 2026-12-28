"""Score Cohere Transcribe 2.0 Nano in FP32 on a host. See docs/local-accuracy-development.md for setup.

Reuse accuracy.py's recordings, frontend, prompt, greedy decoding and scorer. Run the converted encoder and
decoder in ONNX Runtime in place of the compiled encoder and INT8 decoder.
"""

# Adapted from models/parakeet_tdt_0_6b_v3/scripts/baseline_accuracy.py.

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
from inference import CohereTranscribe_2_0_Nano, _Decoder, encoded_rows
from model_report import onnx_baseline, speech_baseline

CONDITIONS = "quiet-point splits into clips up to 35 seconds, English verbatim prompt, no dither"


class FP32Transcriber(CohereTranscribe_2_0_Nano):
    def __init__(self, converted_dir: Path) -> None:
        self.config, self.processor, self.frontend, self.tokenizer = self._load_assets(converted_dir)

        self.graphs = {
            converted_dir / name: onnx_baseline.open_session(converted_dir / name)
            for name in ("model.onnx", "decoder.onnx")
        }
        self.encoder, decoder = self.graphs.values()
        self.decoder = _Decoder(decoder, self.config)
        self.runner = None

    def encode(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        # The Model API takes a 4D tensor channels last and the ONNX graph channels first. Every encoder input
        # has one channel, so the reshape keeps the element order.
        feeds = {port.name: inputs[port.name].reshape(port.shape) for port in self.encoder.get_inputs()}
        (encoded,) = self.encoder.run(None, feeds)

        return encoded_rows(self.config, encoded)


def main(argv: list[str] | None = None) -> int:
    args = speech_baseline.parse_args(__file__, __doc__, argv)

    samples = {
        name: accuracy.load_dataset(name, dataset_dir, args.limits[name]) for name, dataset_dir in args.datasets.items()
    }
    if args.validate_only:
        samples = {name: (recordings[:1], available) for name, (recordings, available) in samples.items()}

    results = {}
    with FP32Transcriber(args.model_dir) as transcriber:
        for name, (recordings, available) in samples.items():
            transcripts, inference_seconds = accuracy.predict(transcriber, name, args.datasets[name], recordings)
            results[name] = accuracy.evaluate(name, recordings, available, transcripts, inference_seconds)

    if not args.validate_only:
        speech_baseline.save(
            args, transcriber.graphs, samples, results, CONDITIONS, graph_description="encoder and decoder"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
