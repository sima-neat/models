"""Score the FP32 Whisper Large v3 Turbo checkpoint on FLEURS English test on a host CPU, as accuracy.py scores the
deployment.

Run it from the repository root, on a host with PyTorch and transformers installed, with the checkpoint files that
compilation.source in model.yaml pins downloaded into one folder:

    PYTHONPATH=tools python models/whisper_large_v3_turbo/scripts/fp32_baseline_accuracy.py --checkpoint <folder> \\
        --dataset fleurs-en-us-test=<extracted dataset> --output fp32-baseline.json

The deployment runs in Neat's GenAI server, which a host lacks, so this script runs the checkpoint in FP32 with
transformers and decodes it as the deployment does. The first decoder step after <|startoftranscript|> detects the
language from the language tokens alone. The decoder then starts from <|startoftranscript|>, that language,
<|transcribe|> and <|notimestamps|>, and takes the most likely token at each step until <|endoftext|> or its last
position. Each step leaves out the generation config's suppress_tokens, the standalone space, <|notimestamps|> and
the first timestamp token. The log-mel features of one 30 s window, the recording order and the scorer are the
ones accuracy.py uses, so the scores differ from the DevKit's by the quantized graphs and the runtime's BF16
features.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import accuracy
import numpy as np
from model_inputs import fleurs
from model_report import speech_accuracy, speech_error_rates
from model_report.speech_transcript import StageClock, Step

# Token 220 is a standalone space, which the deployment's decoder never emits.
STANDALONE_SPACE = 220


class FP32Transcriber:
    """The FP32 checkpoint on the host CPU, decoded as the deployment decodes. Call transcribe() for each recording."""

    def __init__(self, checkpoint: Path, threads: int) -> None:
        import torch
        from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration

        torch.set_num_threads(threads)
        self.torch = torch
        self.features = WhisperFeatureExtractor.from_pretrained(checkpoint)
        self.window_seconds = self.features.n_samples / self.features.sampling_rate
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = WhisperForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32).eval()
        token = self.tokenizer.convert_tokens_to_ids
        self.start, self.end = token("<|startoftranscript|>"), token("<|endoftext|>")
        self.task = [token("<|transcribe|>"), token("<|notimestamps|>")]
        generation = self.model.generation_config
        self.language_tokens = torch.tensor(sorted(generation.lang_to_id.values()))
        suppressed = [*generation.suppress_tokens, STANDALONE_SPACE, token("<|notimestamps|>"), token("<|0.00|>")]
        self.suppress = torch.zeros(self.model.config.vocab_size)
        self.suppress[suppressed] = -torch.inf
        self.last_position = self.model.config.max_target_positions

    def __enter__(self) -> FP32Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield one Step with the recording's whole transcript.

        Raises:
            ValueError: the recording is longer than the window, so its transcript would miss the rest.
        """
        if len(audio) > self.window_seconds * fleurs.SAMPLE_RATE:
            raise ValueError(
                f"a recording of {len(audio) / fleurs.SAMPLE_RATE:.1f} s is longer than the "
                f"{self.window_seconds:g} s window the deployment transcribes"
            )
        clock = StageClock()
        with self.torch.inference_mode():
            features = self.features(audio, sampling_rate=fleurs.SAMPLE_RATE, return_tensors="pt").input_features
            encoded = (self.model.model.encoder(features).last_hidden_state,)
            first = self.model(encoder_outputs=encoded, decoder_input_ids=self.torch.tensor([[self.start]]))
            language = self.language_tokens[first.logits[0, -1, self.language_tokens].argmax()]
            prompt = [self.start, int(language), *self.task]
            tokens, cache = self.torch.tensor([prompt]), None
            generated = []
            for _ in range(len(prompt), self.last_position + 1):
                step = self.model(
                    encoder_outputs=encoded, decoder_input_ids=tokens, past_key_values=cache, use_cache=True
                )
                cache = step.past_key_values
                generated.append(int((step.logits[0, -1] + self.suppress).argmax()))
                if generated[-1] == self.end:
                    break
                tokens = self.torch.tensor([[generated[-1]]])
        yield clock.step_without_stages(self.tokenizer.decode(generated, skip_special_tokens=True).strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="folder with the pinned checkpoint files")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU threads")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args()
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<directory>")

    dataset = Path(dataset_dir)
    available = fleurs.recordings(dataset)
    recordings = fleurs.sample(available, args.limit)
    audio = (fleurs.read_audio(dataset, recording) for recording in recordings)
    with FP32Transcriber(args.checkpoint.resolve(strict=True), args.threads) as transcriber:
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
