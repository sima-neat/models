"""Transcribe audio with a deployment loaded in Neat's GenAI server on a DevKit.

A speech model that runs behind the server, such as Whisper, starts it from its performance.py and accuracy.py
with TranscriptionServer and sends each request through it. The scripts keep what they choose: the language, the
window a request may hold, and what they time. A benchmark fingerprint hashes this module for each speech model
packaged as a deployment folder.

It imports pyneat when it starts the server, because the DevKit test environment has only NumPy and pytest.
"""

from __future__ import annotations

import io
import json
import socket
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np

# The name the server gives the deployment, which each request selects.
SERVED_NAME = "asr"
# How long one request may take before the run stops with an error.
REQUEST_TIMEOUT_SECONDS = 600
# The largest value of a PCM16 sample, which the samples' full scale of 1 maps to.
PCM16_FULL_SCALE = 32767


def wav_upload(audio: np.ndarray, sample_rate: int) -> bytes:
    """One recording's samples, with full scale at 1, as a mono PCM16 WAV file."""
    pcm = np.clip(np.round(np.asarray(audio, dtype=np.float32) * PCM16_FULL_SCALE), -32768, PCM16_FULL_SCALE)
    file = io.BytesIO()
    with wave.open(file, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.astype("<i2").tobytes())
    return file.getvalue()


def transcription_request(url: str, wav: bytes, language: str) -> urllib.request.Request:
    """The request that uploads one WAV file to the server's transcription endpoint and asks for the whole
    transcript in one response. language is a language code, or "auto" for the server to detect it."""
    boundary = uuid.uuid4().hex
    fields = {"model": SERVED_NAME, "language": language, "stream": "false"}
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


class TranscriptionServer:
    """Neat's GenAI server on a free local port with one deployment loaded. Call transcribe() for each request."""

    def __init__(self, deployment: Path) -> None:
        import pyneat

        options = pyneat.genai.GenAIServerOptions()
        options.host, options.port = "127.0.0.1", _free_port()
        self.server = pyneat.genai.GenAIServer(options)
        self.server.add_model(str(deployment), SERVED_NAME)
        self.server.start()
        self.url = f"http://{options.host}:{options.port}"

    def close(self) -> None:
        self.server.stop()

    def __enter__(self) -> TranscriptionServer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str:
        """The whole transcript of one recording, sent as one request.

        Raises:
            RuntimeError: the server refused the request, with the reason it gave.
        """
        request = transcription_request(self.url, wav_upload(audio, sample_rate), language)
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return json.loads(response.read())["text"]
        except urllib.error.HTTPError as error:
            # The server gives its reason in the body, which the exception's own text leaves out.
            reason = error.read().decode("utf-8", "replace")
            raise RuntimeError(f"the server answered the transcription with HTTP {error.code}: {reason}") from error


def _free_port() -> int:
    """A local port no process listens on, for the server."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
