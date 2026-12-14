"""Tests for the image listing, image reading, 720p frame, FLEURS recordings, GenAI server requests, and the DevKit
end of closed-loop accuracy runs that model scripts share."""

from __future__ import annotations

import io
import json
import random
import socket
import struct
import tarfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from model_inputs import closed_loop, fleurs, genai_transcription, subset
from model_inputs.frame import FILL, FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.images import image_names, read_images

FILES = {
    "coco/cal2017/b.jpg": b"b",
    "coco/cal2017/a.JPG": b"a",
    # macOS tar writes this companion beside an image with extended attributes. It holds no image.
    "coco/cal2017/._a.JPG": b"\x00\x05\x16\x07",
    "coco/README.md": b"notes",
}


def _write_directory(root: Path) -> Path:
    for name, content in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(content)
    return root


def _write_archive(path: Path, prefix: str = "") -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in FILES.items():
            member = tarfile.TarInfo(prefix + name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


@pytest.fixture(params=["directory", "archive", "archive with ./ names"])
def dataset(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    if request.param == "directory":
        return _write_directory(tmp_path / "dataset")
    return _write_archive(tmp_path / "dataset.tar.gz", "./" if request.param.endswith("names") else "")


def test_image_names_are_the_sorted_images_without_macos_companions(dataset: Path) -> None:
    assert image_names(dataset, (".jpg",)) == ["coco/cal2017/a.JPG", "coco/cal2017/b.jpg"]


def test_read_images_returns_each_named_image(dataset: Path) -> None:
    names = ["coco/cal2017/b.jpg", "coco/cal2017/a.JPG"]

    assert read_images(dataset, names) == {"coco/cal2017/a.JPG": b"a", "coco/cal2017/b.jpg": b"b"}


def test_read_images_reports_a_missing_image(dataset: Path) -> None:
    with pytest.raises(ValueError, match="missing 1 requested images, such as coco/cal2017/c.jpg"):
        read_images(dataset, ["coco/cal2017/a.JPG", "coco/cal2017/c.jpg"])


def test_a_file_that_is_no_archive_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "images.txt"
    path.write_text("not an archive", encoding="utf-8")

    with pytest.raises(ValueError, match="neither a dataset directory nor a tar archive"):
        image_names(path, (".jpg",))
    with pytest.raises(ValueError, match="neither a dataset directory nor a tar archive"):
        read_images(path, ["a.jpg"])


def test_read_rgb_swaps_opencvs_channel_order(tmp_path: Path) -> None:
    import cv2

    path = tmp_path / "blue.png"
    assert cv2.imwrite(str(path), np.full((2, 3, 3), (255, 0, 0), np.uint8))

    image = read_rgb(path)

    assert image.shape == (2, 3, 3)
    assert image[0, 0].tolist() == [0, 0, 255]


def test_read_rgb_rejects_a_file_opencv_cannot_decode(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")

    with pytest.raises(SystemExit, match="could not read .*broken.jpg"):
        read_rgb(path)


def test_letterbox_centers_the_image_in_a_720p_frame() -> None:
    frame = letterbox_to_720p(np.full((480, 640, 3), 200, np.uint8))

    assert frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    # A 4:3 image scales to 960x720, which leaves 160 fill columns on each side.
    assert (frame[:, :160] == FILL).all() and (frame[:, 1120:] == FILL).all()
    assert (frame[:, 160:1120] == 200).all()


def _wav(samples: np.ndarray, *, rate: int = 16000, channels: int = 1, extra_chunk: bytes = b"") -> bytes:
    """A WAV of float32 or int16 samples. Float32 files carry the fact chunk, as FLEURS's own do."""
    floating = samples.dtype == np.float32
    payload = samples.astype("<f4" if floating else "<i2").tobytes()
    width = samples.dtype.itemsize
    encoding = struct.pack("<HHIIHH", 3 if floating else 1, channels, rate, rate * width * channels,
                           width * channels, width * 8)
    chunks = b"fmt " + struct.pack("<I", len(encoding)) + encoding + extra_chunk
    if floating:
        chunks += b"fact" + struct.pack("<II", 4, len(samples))
    chunks += b"data" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def _write_fleurs(directory: Path, recordings: dict[str, tuple[str, np.ndarray]]) -> Path:
    """A FLEURS test split whose test.tsv lists the recordings in reverse filename order."""
    (directory / "audio/test").mkdir(parents=True)
    rows = []
    for name, (sentence, samples) in recordings.items():
        (directory / "audio/test" / name).write_bytes(_wav(samples))
        # FLEURS repeats a sentence ID across speakers.
        rows.append(f"5\t{name}\t{sentence}\t{sentence.lower()}\tx\t{len(samples)}\tFEMALE")
    (directory / "test.tsv").write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
    return directory


def _seconds(seconds: int) -> np.ndarray:
    return np.zeros(seconds * fleurs.SAMPLE_RATE, np.float32)


def test_fleurs_recordings_come_in_filename_order_with_their_raw_transcriptions(tmp_path: Path) -> None:
    dataset = _write_fleurs(tmp_path, {"1.wav": ("First, sentence.", _seconds(1)), "2.wav": ('"Second"', _seconds(2))})

    assert fleurs.recordings(dataset) == [
        fleurs.Recording("1.wav", "First, sentence.", 16000),
        fleurs.Recording("2.wav", '"Second"', 32000),
    ]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("5\t1.wav\tFirst\tfirst\tx\t16000\n", "7-column FLEURS test.tsv, and line 1 of .* holds 6 columns"),
        ("", "lists no recording"),
        ("5\taudio/1.wav\tFirst\tfirst\tx\t16000\tMALE\n", "without folders in line 1 of .*: 'audio/1.wav'"),
        ("5\t1.flac\tFirst\tfirst\tx\t16000\tMALE\n", "WAV file name .*: '1.flac'"),
        ("5\t1.wav\tFirst\tfirst\tx\t16000\tMALE\n" * 2, "lists 1.wav twice, and line 2 is the second"),
        ("5\t1.wav\tFirst\tfirst\tx\tmany\tMALE\n", "a sample count in line 1 of .*: 'many'"),
    ],
)
def test_fleurs_rejects_a_listing_that_is_not_the_original_split(tmp_path: Path, rows: str, message: str) -> None:
    (tmp_path / "test.tsv").write_text(rows, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        fleurs.recordings(tmp_path)


def test_fleurs_sample_is_the_same_seeded_recordings_every_time() -> None:
    available = [fleurs.Recording(f"{index:03}.wav", "", 1) for index in range(100)]

    sampled = fleurs.sample(available, 10)

    assert sampled == fleurs.sample(available, 10) and len(set(sampled)) == 10
    assert sampled == sorted(sampled, key=lambda recording: recording.filename)
    # A sample of the whole split, not its first recordings.
    assert sampled != available[:10] and sampled[-1].filename > "050.wav"
    assert fleurs.sample(available, None) == available
    assert fleurs.sample(available, 0) == []


def test_subset_sample_without_a_limit_is_a_copy_of_every_item() -> None:
    available = ("b.jpg", "a.jpg")

    sampled = subset.sample(available, None)

    assert sampled == ["b.jpg", "a.jpg"] and isinstance(sampled, list)


@pytest.mark.parametrize("limit", [0, -1, 4])
def test_subset_sample_rejects_a_limit_outside_the_population(limit: int) -> None:
    with pytest.raises(ValueError, match=f"cannot select {limit} samples from 3"):
        subset.sample(["a", "b", "c"], limit)


def test_subset_sample_keeps_the_populations_order() -> None:
    available = [f"{index:04}" for index in reversed(range(1000))]

    sampled = subset.sample(available, 100)

    chosen = set(sampled)
    assert sampled == [name for name in available if name in chosen]


@pytest.mark.parametrize(("population", "limit"), [(50000, 5000), (5000, 2000), (1000, 100), (7, 3)])
def test_subset_sample_selects_what_the_inline_seeded_draw_selected(population: int, limit: int) -> None:
    available = [f"{index:06}.jpg" for index in range(population)]

    sampled = subset.sample(available, limit)

    # Accuracy scripts drew sorted(random.Random(0).sample(available, limit)) before this module.
    assert sampled == sorted(random.Random(0).sample(available, limit))


def test_subset_sample_draws_the_classes_the_inline_draw_drew() -> None:
    sampled = subset.sample(list(range(1000)), 100)

    assert set(sampled) == set(random.Random(0).sample(range(1000), 100))


def test_fleurs_performance_recordings_are_the_first_that_hold_thirty_seconds(tmp_path: Path) -> None:
    lengths = {"1.wav": 16, "2.wav": 13, "3.wav": 2, "4.wav": 9}
    dataset = _write_fleurs(tmp_path, {name: ("Sentence.", _seconds(length)) for name, length in lengths.items()})

    selected = fleurs.performance_recordings(dataset)

    # Whole recordings: the third one takes the audio past 30 s and is kept in full.
    assert [recording.filename for recording in selected] == ["1.wav", "2.wav", "3.wav"]
    (dataset / "test.tsv").write_text("5\t1.wav\ta\ta\tx\t16000\tMALE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="less than 30 s of audio"):
        fleurs.performance_recordings(dataset)


def test_fleurs_window_clips_join_consecutive_recordings_as_far_as_they_fit(tmp_path: Path) -> None:
    lengths = {"1.wav": 16, "2.wav": 13, "3.wav": 2, "4.wav": 9, "5.wav": 30, "6.wav": 4}
    dataset = _write_fleurs(tmp_path, {name: ("Sentence.", _seconds(length)) for name, length in lengths.items()})

    clips = fleurs.window_clips(dataset, 30, 3)

    # A clip of exactly the window keeps its last recording, and a recording past it starts the next clip.
    filenames = [[recording.filename for recording in clip] for clip in clips]
    assert filenames == [["1.wav", "2.wav"], ["3.wav", "4.wav"], ["5.wav"]]
    with pytest.raises(ValueError, match="gives 4 clips of at most 30 s, fewer than 5"):
        fleurs.window_clips(dataset, 30, 5)
    with pytest.raises(ValueError, match="5.wav holds 30.0 s, more than the 29 s window"):
        fleurs.window_clips(dataset, 29, 1)


def test_fleurs_audio_reads_float32_and_pcm16_as_the_same_samples(tmp_path: Path) -> None:
    samples = np.array([0.0, 0.5, -0.5, 0.25], np.float32)
    folder = tmp_path / "audio/test"
    folder.mkdir(parents=True)
    # A chunk the reader does not know, of odd size, sits before the audio with its padding byte.
    (folder / "float.wav").write_bytes(_wav(samples, extra_chunk=b"LIST" + struct.pack("<I", 3) + b"abc\x00"))
    (folder / "pcm.wav").write_bytes(_wav((samples * 32768).astype(np.int16)))

    audio = [fleurs.read_audio(tmp_path, fleurs.Recording(name, "", 4)) for name in ("float.wav", "pcm.wav")]

    assert all(read.dtype == np.float32 for read in audio)
    assert np.array_equal(audio[0], samples) and np.array_equal(audio[1], samples)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_fleurs_audio_reads_what_scipy_writes(tmp_path: Path, dtype: type) -> None:
    wavfile = pytest.importorskip("scipy.io.wavfile")
    samples = (np.random.default_rng(0).uniform(-0.5, 0.5, 1600) * (32768 if dtype is np.int16 else 1)).astype(dtype)
    (tmp_path / "audio/test").mkdir(parents=True)
    wavfile.write(tmp_path / "audio/test/1.wav", fleurs.SAMPLE_RATE, samples)

    audio = fleurs.read_audio(tmp_path, fleurs.Recording("1.wav", "", 1600))

    assert np.array_equal(audio, samples.astype(np.float32) / (32768 if dtype is np.int16 else 1))


@pytest.mark.parametrize(
    ("content", "sample_count", "message"),
    [
        (_wav(np.zeros(4, np.float32)), 5, "holds 4 samples, and test.tsv gives 5"),
        (_wav(np.zeros(4, np.float32), channels=2), 4, "16000 Hz mono audio, found 16000 Hz with 2 channels"),
        (_wav(np.zeros(4, np.float32), rate=8000), 4, "found 8000 Hz"),
        (_wav(np.zeros(4, np.uint8)), 4, "PCM16 or float32 samples, found format 1 with 8 bits"),
        (_wav(np.full(4, np.nan, np.float32)), 4, "nonempty finite audio"),
        (_wav(np.zeros(0, np.float32)), 0, "nonempty finite audio"),
        (b"ID3 not a wave file", 4, "is not a WAV file"),
        (b"RIFF\x04\x00\x00\x00WAVE", 4, "no format or no audio chunk"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt \x02\x00\x00\x00\x01\x00data\x00\x00\x00\x00", 4, "format chunk of 2 bytes"),
        (_wav(np.zeros(4, np.int16))[:-1], 4, "ends inside a sample: its audio chunk holds 7 bytes"),
    ],
)
def test_fleurs_audio_rejects_what_is_not_the_listed_recording(
    tmp_path: Path, content: bytes, sample_count: int, message: str
) -> None:
    (tmp_path / "audio/test").mkdir(parents=True)
    (tmp_path / "audio/test/1.wav").write_bytes(content)

    with pytest.raises(ValueError, match=message):
        fleurs.read_audio(tmp_path, fleurs.Recording("1.wav", "", sample_count))


def test_genai_upload_is_a_mono_pcm16_wav_at_the_given_sample_rate() -> None:
    upload = genai_transcription.wav_upload(np.array([0.0, 0.5, -1.0, 1.0, 2.0], np.float32), 16000)

    with wave.open(io.BytesIO(upload)) as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, 16000)
        samples = np.frombuffer(stream.readframes(5), "<i2")
    # A sample past full scale is clipped.
    assert samples.tolist() == [0, 16384, -32767, 32767, 32767]


def test_genai_request_asks_the_served_model_for_the_whole_transcript_in_the_given_language() -> None:
    request = genai_transcription.transcription_request("http://127.0.0.1:1234", b"RIFFwav", "auto")

    assert request.full_url == "http://127.0.0.1:1234/v1/audio/transcriptions"
    boundary = request.get_header("Content-type").removeprefix("multipart/form-data; boundary=")
    parts = request.data.split(f"--{boundary}".encode())
    fields = {
        part.split(b'name="')[1].split(b'"')[0].decode(): part.split(b"\r\n\r\n", 1)[1].removesuffix(b"\r\n")
        for part in parts[1:-1]
    }
    assert fields == {"model": b"asr", "language": b"auto", "stream": b"false", "file": b"RIFFwav"}
    assert parts[-1] == b"--\r\n"


# ---------------------------------------------------------------------- closed_loop: the DevKit end

TOKEN = "run-token"
EPISODE = {"suite": "libero_goal", "task": 3, "episode": 7, "seed": 1007}


def _free_address() -> tuple[str, int]:
    with socket.create_server(("127.0.0.1", 0)) as probe:
        return probe.getsockname()[:2]


def _report(run: closed_loop.Run) -> dict[str, bytes]:
    return {"episodes.jsonl": b"".join(json.dumps(record).encode() + b"\n" for record in run.records)}


def _devkit(address, policy=None, report=_report, hello=None, token=TOKEN, **limits):
    """The DevKit's end in a thread: its Run, its SystemExit message or another exception lands in `results`."""
    results: dict = {}

    def run() -> None:
        try:
            results["run"] = closed_loop.answer_requests(address, token, hello or {}, policy or _echo_policy, report,
                                                         **limits)
        except SystemExit as error:
            results["exit"] = str(error)
        except Exception as error:
            results["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, results


def _connect(address: tuple[str, int]) -> socket.socket:
    """The host's dial, again until the DevKit listens."""
    deadline = time.monotonic() + 10
    while True:
        try:
            return socket.create_connection(address, timeout=10)
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)


def _join(address: tuple[str, int], **accept) -> tuple[socket.socket, dict]:
    """A stand-in simulator host: connect, read the DevKit's hello and accept it."""
    connection = _connect(address)
    hello, _ = closed_loop.receive_frame(connection)
    closed_loop.send_frame(connection, {"op": "accept", **accept})
    return connection, hello


def _finish(connection: socket.socket, records: list[dict]) -> tuple[dict, dict]:
    closed_loop.send_frame(connection, {"op": "done", "records": records})
    return closed_loop.receive_frame(connection)


def _request(connection: socket.socket, request_id: int, value: float) -> None:
    closed_loop.send_frame(
        connection,
        {"op": "request", "id": request_id, "episode": EPISODE, "index": request_id, "text": "open the drawer"},
        {"observation.state": np.full(8, value, np.float32)},
    )


def _echo_policy(request: closed_loop.Request) -> dict[str, np.ndarray]:
    return {"actions": np.full((50, 7), request.arrays["observation.state"][0], np.float32)}


@pytest.mark.parametrize(
    "arrays",
    [
        {},
        {"image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3), "state": np.linspace(0, 1, 8, dtype=np.float32)},
        {"big_endian": np.arange(4, dtype=">f4"), "empty": np.zeros((0, 7), np.float32)},
    ],
)
def test_frame_round_trip_keeps_names_dtypes_shapes_and_values(arrays):
    left, right = socket.socketpair()

    closed_loop.send_frame(left, {"op": "request", "id": 1}, arrays)
    header, received = closed_loop.receive_frame(right)

    assert header == {"op": "request", "id": 1}
    assert list(received) == list(arrays)
    for name, array in arrays.items():
        assert received[name].dtype == array.dtype.newbyteorder("<")
        np.testing.assert_array_equal(received[name], array)


def _framed(body: bytes) -> bytes:
    return len(body).to_bytes(4, "big") + body


@pytest.mark.parametrize(
    "frame, error",
    [
        ((closed_loop.MAX_HEADER_BYTES + 1).to_bytes(4, "big"), "header of"),
        (_framed(b"{}"), "malformed"),
        (_framed(b"not json"), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"object","shape":[1]}]}'), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[99999999]}]}'), "payload of"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[4294967296,4294967296]}]}'), "payload of"),
        (_framed(b"[]"), "malformed"),
        (_framed(b'"text"'), "malformed"),
        (_framed(b'{"arrays":{}}'), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[-1]}]}'), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[1.5]}]}'), "malformed"),
        (_framed(b'{"arrays":[7]}'), "malformed"),
    ],
)
def test_receive_frame_rejects_a_broken_or_oversized_frame(frame, error):
    left, right = socket.socketpair()
    left.sendall(frame)

    with pytest.raises(closed_loop.ProtocolError, match=error):
        closed_loop.receive_frame(right)


def test_receive_frame_applies_the_callers_limits():
    left, right = socket.socketpair()
    closed_loop.send_frame(left, {"op": "hello"}, {"x": np.zeros(1, np.uint8)})

    with pytest.raises(closed_loop.ProtocolError, match="payload of 1 bytes is above 0"):
        closed_loop.receive_frame(right, max_payload_bytes=0)
    left, right = socket.socketpair()
    closed_loop.send_frame(left, {"op": "hello", "pad": "x" * 100})
    with pytest.raises(closed_loop.ProtocolError, match="is above 64"):
        closed_loop.receive_frame(right, max_header_bytes=64)


def test_send_frame_rejects_an_unsupported_dtype():
    left, _ = socket.socketpair()

    with pytest.raises(ValueError, match="dtype complex64"):
        closed_loop.send_frame(left, {"op": "reply"}, {"x": np.zeros(1, np.complex64)})


@pytest.mark.parametrize(
    "environment, error",
    [
        ({}, "POLICY_HOST and POLICY_PORT must be set"),
        ({"POLICY_HOST": "devkit"}, "POLICY_HOST and POLICY_PORT must be set"),
        ({"POLICY_HOST": "devkit", "POLICY_PORT": "0"}, "POLICY_PORT is not a port number$"),
        ({"POLICY_HOST": "devkit", "POLICY_PORT": "port"}, "POLICY_PORT is not a port number$"),
        ({"POLICY_HOST": "0.0.0.0", "POLICY_PORT": "4000"}, "POLICY_HOST names every interface"),
        ({"POLICY_HOST": "[::]", "POLICY_PORT": "4000"}, "POLICY_HOST names every interface"),
    ],
)
def test_address_from_environment_names_what_is_wrong(environment, error):
    with pytest.raises(SystemExit, match=error):
        closed_loop.address_from_environment(environment)


def test_address_from_environment_reads_the_address_and_an_optional_token():
    environment = {"POLICY_HOST": "[fd00::2]", "POLICY_PORT": "4000"}

    assert closed_loop.address_from_environment(environment) == (("fd00::2", 4000), "")
    assert closed_loop.address_from_environment({**environment, "SIMULATOR_HOST_TOKEN": TOKEN})[1] == TOKEN


def test_answer_requests_answers_in_arrival_order_and_sends_the_report_in_bye():
    address = _free_address()
    devkit, results = _devkit(address, hello={"benchmark": "libero", "episodes": [[1, 2, 3]]})
    connection, hello = _join(address, copies=3)
    for request_id in range(6):  # three copies' requests, interleaved as they arrive
        _request(connection, request_id, float(request_id))
    replies = [closed_loop.receive_frame(connection) for _ in range(6)]
    bye, files = _finish(connection, [{"episode": 7, "success": True}])
    devkit.join(10)

    assert hello["protocol"] == closed_loop.PROTOCOL
    assert (hello["token"], hello["resume"], hello["episodes"]) == (TOKEN, False, [[1, 2, 3]])
    assert [header["id"] for header, _ in replies] == list(range(6))
    assert [float(arrays["actions"][0, 0]) for _, arrays in replies] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert bye["op"] == "bye" and bye["requests"] == 6 and "report_error" not in bye
    assert files["episodes.jsonl"].tobytes() == b'{"episode": 7, "success": true}\n'
    assert results["run"].records == [{"episode": 7, "success": True}]
    assert results["run"].host["copies"] == 3


@pytest.mark.skipif(not socket.has_ipv6, reason="no IPv6")
def test_answer_requests_serves_on_an_ipv6_address():
    try:
        with socket.create_server(("::1", 0), family=socket.AF_INET6) as probe:
            address = probe.getsockname()[:2]
    except OSError:
        pytest.skip("no IPv6 loopback")
    devkit, results = _devkit(address)
    connection, _ = _join(address)
    _finish(connection, [])
    devkit.join(10)

    assert results["run"].devkit["sessions"] == 1


def test_answer_requests_turns_a_policy_failure_into_an_error_reply_and_continues():
    def failing_policy(request):
        if request.id == 0:
            raise RuntimeError("model timed out")
        return _echo_policy(request)

    address = _free_address()
    devkit, results = _devkit(address, policy=failing_policy)
    connection, _ = _join(address)
    _request(connection, 0, 1.0)
    _request(connection, 1, 2.0)
    replies = [closed_loop.receive_frame(connection)[0] for _ in range(2)]
    _finish(connection, [])
    devkit.join(10)

    assert replies[0] == {"op": "error", "id": 0, "message": "RuntimeError: model timed out"}
    assert replies[1]["op"] == "reply" and replies[1]["id"] == 1
    assert results["run"].devkit["errors"] == 1 and results["run"].devkit["requests"] == 1


def test_answer_requests_ignores_a_readiness_check_and_a_peer_outside_the_protocol():
    address = _free_address()
    devkit, results = _devkit(address)
    _connect(address).close()  # the link's check: connect and close without a word
    foreign = _connect(address)
    closed_loop.receive_frame(foreign)
    foreign.sendall(b"GET / HTTP/1.1\r\n\r\n")  # not a frame
    wrong = _connect(address)
    closed_loop.receive_frame(wrong)
    closed_loop.send_frame(wrong, {"op": "request"})  # a frame, but not accept or reject
    connection, hello = _join(address)
    _finish(connection, [{"episode": 1, "success": False}])
    devkit.join(10)
    foreign.close()
    wrong.close()

    assert hello["resume"] is False
    assert results["run"].records == [{"episode": 1, "success": False}] and results["run"].devkit["sessions"] == 1


def test_answer_requests_resumes_the_same_session_when_the_host_connects_again():
    answered = []

    def policy(request):
        answered.append(request.id)
        return _echo_policy(request)

    address = _free_address()
    devkit, results = _devkit(address, policy=policy)
    first, hello = _join(address)
    _request(first, 0, 1.0)
    closed_loop.receive_frame(first)
    _request(first, 1, 2.0)
    first.close()  # the connection drops, perhaps before request 1's reply left
    second, resumed = _join(address)
    _request(second, 1, 2.0)  # the host sends the unanswered request again
    closed_loop.receive_frame(second)
    _finish(second, [{"episode": 7, "success": False}])
    devkit.join(10)

    assert (hello["resume"], resumed["resume"]) == (False, True)
    assert hello["session"] == resumed["session"]
    assert answered.count(0) == 1 and answered[-1] == 1
    assert results["run"].records == [{"episode": 7, "success": False}] and results["run"].devkit["sessions"] == 2


def test_answer_requests_takes_a_new_connection_while_the_old_one_still_looks_open():
    address = _free_address()
    devkit, results = _devkit(address)
    old, _ = _join(address)  # stays open: the host lost it on a dead path that this side cannot see
    new, resumed = _join(address)
    _request(new, 0, 3.0)
    reply, arrays = closed_loop.receive_frame(new)
    _finish(new, [])
    devkit.join(10)
    old.close()

    assert resumed["resume"] is True and reply["id"] == 0 and float(arrays["actions"][0, 0]) == 3.0
    assert results["run"].devkit["sessions"] == 2


def test_answer_requests_waits_for_the_host_again_when_it_goes_silent():
    address = _free_address()
    devkit, results = _devkit(address, idle_limit_s=0.3)
    hung, _ = _join(address)  # a hung host: the connection stays open and nothing arrives
    assert _closed_by_peer(hung)
    connection, resumed = _join(address)
    _finish(connection, [{"episode": 7, "success": True}])
    devkit.join(10)

    assert resumed["resume"] is True
    assert results["run"].records == [{"episode": 7, "success": True}] and results["run"].devkit["sessions"] == 2


def test_answer_requests_sends_the_same_bye_again_when_done_arrives_again():
    written, connections = [], []

    def report(run):
        if not written:  # the connection is reset while the report is written, so its bye cannot leave
            connections[0].setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            connections[0].close()
            time.sleep(0.2)
        written.append(run.records)
        return _report(run)

    address = _free_address()
    devkit, results = _devkit(address, report=report)
    connections.append(_join(address)[0])
    closed_loop.send_frame(connections[0], {"op": "done", "records": [{"episode": 1}]})
    second, _ = _join(address)
    bye, files = _finish(second, [{"episode": 1}])
    devkit.join(10)

    assert len(written) == 1 and bye["op"] == "bye" and list(files) == ["episodes.jsonl"]
    assert results["run"].devkit["sessions"] == 2


def test_answer_requests_tells_the_host_why_there_is_no_report():
    def report(run):
        raise SystemExit("2 of 6 episodes have no result")

    address = _free_address()
    devkit, results = _devkit(address, report=report)
    connection, _ = _join(address)
    bye, files = _finish(connection, [])
    devkit.join(10)

    assert bye["report_error"] == "2 of 6 episodes have no result" and files == {}
    assert results["exit"] == "2 of 6 episodes have no result"


def test_answer_requests_raises_a_failed_reports_os_error_at_once_after_telling_the_host():
    def report(run):
        raise PermissionError("cannot write model-report.json")

    address = _free_address()
    devkit, results = _devkit(address, report=report, rejoin_wait_s=30)
    connection, _ = _join(address)
    bye, files = _finish(connection, [])
    devkit.join(5)  # not after the rejoin wait: a failed report is no lost connection

    assert not devkit.is_alive()
    assert bye["report_error"] == "cannot write model-report.json" and files == {}
    assert isinstance(results["error"], PermissionError)


def test_answer_requests_keeps_serving_while_a_second_connection_stays_silent(monkeypatch):
    monkeypatch.setattr(closed_loop, "RECONNECT_HANDSHAKE_TIMEOUT_S", 0.3)
    address = _free_address()
    devkit, results = _devkit(address)
    connection, _ = _join(address)
    silent = _connect(address)  # sends no accept: it may hold the DevKit only for the short limit
    time.sleep(0.1)
    started = time.monotonic()
    _request(connection, 0, 1.0)
    reply, _ = closed_loop.receive_frame(connection)
    waited = time.monotonic() - started
    _finish(connection, [])
    devkit.join(10)
    silent.close()

    assert reply["id"] == 0 and waited < 5
    assert results["run"].devkit["sessions"] == 1


def test_answer_requests_stops_on_a_reject_with_the_reason():
    address = _free_address()
    devkit, results = _devkit(address, token="other")
    connection = _connect(address)
    closed_loop.receive_frame(connection)
    closed_loop.send_frame(connection, {"op": "reject", "reason": "the token does not match this host's"})
    devkit.join(10)

    assert results["exit"] == "the simulator host rejected the run: the token does not match this host's"


@pytest.mark.parametrize(
    "drop, message",
    [(False, "no simulator host connected in 0 s"), (True, "the simulator host did not come back within 0 s")],
)
def test_answer_requests_gives_up_when_no_host_comes(drop, message, capfd):
    address = _free_address()
    devkit, results = _devkit(address, connect_wait_s=0.3 if not drop else 10, rejoin_wait_s=0.3)
    if drop:
        connection, _ = _join(address)
        connection.close()
    devkit.join(10)

    assert results["exit"] == message
    logged = "".join(capfd.readouterr())
    assert address[0] not in logged + results["exit"] and str(address[1]) not in logged + results["exit"]


def _closed_by_peer(connection: socket.socket) -> bool:
    connection.settimeout(10)
    try:
        return connection.recv(1) == b""
    except ConnectionResetError:
        return True
