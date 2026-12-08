"""Measure how fast the Whisper Large v3 Turbo deployment transcribes FLEURS English test speech on a DevKit.

Usage: PYTHONPATH=tools python performance.py --deployment <deployment folder> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory>

Whisper transcribes one 30 s window per request and pads shorter audio with silence, so each measured clip joins
consecutive recordings of the test split, in filename order, as far as they fit in the window. One FLEURS
recording holds about 10 s, and measured alone it would time mostly the padding. model_report.speech_performance
times the clips and writes the report, as for every speech model: RTFx, the seconds of audio transcribed per second,
and the latency of one step.

Transcriber runs each clip through Neat's GenAI server as one request, so a step is a whole clip: its latency runs
from the upload to the whole transcript, every step counts toward it, and the report holds no stage latencies. It is
the same code as in accuracy.py, and tests/test_speech_models.py fails when the two differ.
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

import numpy as np
from model_inputs import fleurs
from model_report import speech_performance
from model_report.speech_transcript import StageClock, Step

DATASET = "fleurs-en-us-test"
# Enough clips that the latency percentiles rest on more than a few requests.
CLIP_COUNT = 10
# The model runs inside the server, so the script holds no pyneat.Model to export a plan or MLA stats from.
NO_EXECUTION_PLAN = "The model runs inside Neat's GenAI server, which exports no execution plan"
MLA_LAYER_STATS = {"status": "not requested", "layers": []}
MLA_STAGE_STATS = {"status": "not requested", "stages": []}
PIPELINE = (
    f"The first {CLIP_COUNT} clips of consecutive {DATASET} recordings in filename order, each as many recordings "
    "as fit in Whisper's 30 s window, as one PCM16 WAV upload to the transcription endpoint of Neat's GenAI server, "
    "which detects the language and runs the log-mel features, the encoder and the decoder. One step is one whole "
    "clip, from its upload to its whole transcript."
)

# From here to free_port, the code that runs the model is the same as in accuracy.py.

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    dataset = Path(dataset_dir)

    clips = fleurs.window_clips(dataset, WINDOW_SECONDS, CLIP_COUNT)
    audio = [np.concatenate([fleurs.read_audio(dataset, recording) for recording in clip]) for clip in clips]
    with Transcriber(args.deployment.resolve(strict=True)) as transcriber:
        # A request sets nothing up in the loaded server, so a clip's only step counts toward the latency.
        measured = speech_performance.measure_transcription(
            transcriber.transcribe, audio, sample_rate=fleurs.SAMPLE_RATE, first_step_includes_setup=False
        )
    report = speech_performance.report(
        measured,
        {"model": speech_performance.ModelWithoutExecutionPlan(NO_EXECUTION_PLAN)},
        recordings=["+".join(recording.filename for recording in clip) for clip in clips],
        pipeline=PIPELINE,
        mla_layer_stats={"model": MLA_LAYER_STATS},
        mla_stage_stats={"model": MLA_STAGE_STATS},
    )
    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
