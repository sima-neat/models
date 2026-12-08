"""Score the Whisper Large v3 Turbo deployment's transcripts of FLEURS English test.

Usage: PYTHONPATH=tools python accuracy.py --deployment <deployment folder> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory> [--limit 20]

Transcribes each recording of the test split on its own, in filename order, and scores the transcripts against
FLEURS's raw transcriptions, as every speech model does: model_inputs.fleurs reads the recordings,
model_report.speech_accuracy runs them, and model_report.speech_error_rates gives the word and character error
rates after the shared English normalization and the word error rate as written.

Transcriber runs the model: each recording goes to Neat's GenAI server as one PCM16 WAV upload, and the server
detects the language. A recording the model gives no text for is scored as errors against its reference.
performance.py runs the model with the same code, and tests/test_speech_models.py fails when the two differ.
"""

from __future__ import annotations

import argparse
import io
import json
import socket
import urllib.error
import urllib.request
import uuid
import wave
from collections.abc import Iterator
from pathlib import Path

import model_report
import numpy as np
from model_inputs import fleurs
from model_report import speech_accuracy, speech_error_rates
from model_report.speech_transcript import StageClock, Step

DATASET = "fleurs-en-us-test"
# The language of the references, which the shared normalization needs.
TRANSCRIPT_LANGUAGE = "en"

# From here to free_port, the code that runs the model is the same as in performance.py.

# The name the server gives the deployment, which each request selects.
SERVED_NAME = "asr"
# The server detects the language each recording is spoken in.
SPOKEN_LANGUAGE = "auto"
# How long one request may take before the run stops with an error.
REQUEST_TIMEOUT_SECONDS = 600
# The server pads or cuts each recording to one window of this many seconds, so it drops the audio after it.
WINDOW_SECONDS = 30
# The largest value of a PCM16 sample, which the samples' full scale of 1 maps to.
PCM16_FULL_SCALE = 32767


def wav_upload(audio: np.ndarray) -> bytes:
    """One recording's samples, with full scale at 1, as a mono PCM16 WAV file."""
    pcm = np.clip(np.round(np.asarray(audio, dtype=np.float32) * PCM16_FULL_SCALE), -32768, PCM16_FULL_SCALE)
    file = io.BytesIO()
    with wave.open(file, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(fleurs.SAMPLE_RATE)
        stream.writeframes(pcm.astype("<i2").tobytes())
    return file.getvalue()


def transcription_request(url: str, wav: bytes) -> urllib.request.Request:
    """The request that uploads one WAV file to the server's transcription endpoint and asks for the whole
    transcript in one response."""
    boundary = uuid.uuid4().hex
    fields = {"model": SERVED_NAME, "language": SPOKEN_LANGUAGE, "stream": "false"}
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    )
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode()
    body += wav + f"\r\n--{boundary}--\r\n".encode()
    return urllib.request.Request(
        f"{url}/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )


class Transcriber:
    """Neat's GenAI server with the deployment loaded. Call transcribe() for each recording."""

    def __init__(self, deployment: Path) -> None:
        import pyneat

        options = pyneat.genai.GenAIServerOptions()
        options.host, options.port = "127.0.0.1", free_port()
        self.server = pyneat.genai.GenAIServer(options)
        self.server.add_model(str(deployment), SERVED_NAME)
        self.server.start()
        self.url = f"http://{options.host}:{options.port}"

    def close(self) -> None:
        self.server.stop()

    def __enter__(self) -> Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield one Step: the recording's transcript and the seconds from its upload to the whole response.

        The server takes a recording in one request and runs the log-mel features, the encoder and the decoder
        inside it, so the step is the whole recording and its stages cannot be timed apart.

        Raises:
            ValueError: the recording is longer than WINDOW_SECONDS, so its transcript would miss the rest.
        """
        if len(audio) > WINDOW_SECONDS * fleurs.SAMPLE_RATE:
            raise ValueError(
                f"a recording of {len(audio) / fleurs.SAMPLE_RATE:.1f} s is longer than the {WINDOW_SECONDS} s "
                "window the server transcribes, which drops the rest"
            )
        clock = StageClock()
        request = transcription_request(self.url, wav_upload(audio))
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                text = json.loads(response.read())["text"]
        except urllib.error.HTTPError as error:
            # The server gives its reason in the body, which the exception's own text leaves out.
            reason = error.read().decode("utf-8", "replace")
            raise RuntimeError(f"the server answered the transcription with HTTP {error.code}: {reason}") from error
        yield clock.step_without_stages(text)


def free_port() -> int:
    """A local port no process listens on, for the server."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args(argv)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    dataset = Path(dataset_dir)

    available = fleurs.recordings(dataset)
    recordings = fleurs.sample(available, args.limit)
    audio = (fleurs.read_audio(dataset, recording) for recording in recordings)
    with Transcriber(args.deployment.resolve(strict=True)) as transcriber:
        transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
            transcriber.transcribe, audio, total=len(recordings)
        )
    references = [recording.transcription for recording in recordings]

    report = model_report.from_accuracy({
        dataset_id: {
            "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE),
            "split": fleurs.SPLIT,
            "evaluated_samples": len(recordings),
            "available_samples": len(available),
            "details": {"inference_seconds": round(inference_seconds, 1)},
        },
    })
    report.save(args.output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
