"""Tests for the image listing, image reading, 720p frame, FLEURS and LibriSpeech recordings, and GenAI server
requests that model scripts share."""

from __future__ import annotations

import io
import random
import struct
import tarfile
import wave
from pathlib import Path

import numpy as np
import pytest
from model_inputs import fleurs, genai_transcription, librispeech, subset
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
    # The archive holds b.jpg twice more, as tar -r appends a file again and under the other "./" spelling. A
    # directory holds each path once, so both must list it once.
    repeats = [(prefix + "coco/cal2017/b.jpg", b"b"), (("" if prefix else "./") + "coco/cal2017/b.jpg", b"b")]
    with tarfile.open(path, "w:gz") as archive:
        for name, content in [*((prefix + name, content) for name, content in FILES.items()), *repeats]:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


@pytest.fixture(params=["directory", "archive", "archive with ./ names"])
def dataset(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    if request.param == "directory":
        return _write_directory(tmp_path / "dataset")
    return _write_archive(tmp_path / "dataset.tar.gz", "./" if request.param.endswith("names") else "")


def test_image_names_are_the_sorted_unique_images_without_macos_companions(dataset: Path) -> None:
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
    encoding = struct.pack(
        "<HHIIHH", 3 if floating else 1, channels, rate, rate * width * channels, width * channels, width * 8
    )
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


def _write_librispeech(directory: Path, chapters: dict[str, dict[str, tuple[str, int]]]) -> Path:
    """A LibriSpeech test-other split: each chapter's transcript file lists its recordings in reverse order, and
    each recording is a PCM16 WAV of that many samples whose value is its position in the chapter."""
    for chapter, recordings in chapters.items():
        speaker, book = chapter.split("-")
        folder = directory / librispeech.SPLIT / speaker / book
        folder.mkdir(parents=True)
        lines = []
        for position, (utterance, (text, samples)) in enumerate(recordings.items(), start=1):
            with wave.open(str(folder / f"{utterance}.wav"), "wb") as stream:
                stream.setparams((1, 2, librispeech.SAMPLE_RATE, 0, "NONE", "not compressed"))
                stream.writeframes(np.full(samples, position, "<i2").tobytes())
            lines.append(f"{utterance} {text}")
        (folder / f"{chapter}.trans.txt").write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    return directory


def test_librispeech_recordings_come_in_filename_order_with_their_transcripts(tmp_path: Path) -> None:
    dataset = _write_librispeech(
        tmp_path,
        {
            "7902-96591": {"7902-96591-0000": ("FIRST SENTENCE", 16000), "7902-96591-0001": ("IT'S SECOND", 8000)},
            "367-130732": {"367-130732-0000": ("THIRD", 4000)},
        },
    )

    assert librispeech.recordings(dataset) == [
        librispeech.Recording("367-130732-0000.wav", "THIRD", 4000),
        librispeech.Recording("7902-96591-0000.wav", "FIRST SENTENCE", 16000),
        librispeech.Recording("7902-96591-0001.wav", "IT'S SECOND", 8000),
    ]


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ("7902-96591-0000\n", "expected '<utterance ID> <TEXT>' in line 1 of .*: '7902-96591-0000'"),
        ("7902-96591-0000  \n", "expected '<utterance ID> <TEXT>' in line 1"),
        ("7902-96592-0000 TEXT\n", "line 1 of .* names '7902-96592-0000', not a recording of 7902-96591"),
        ("7902-96591-0000 TEXT\n7902-96591-0000 AGAIN\n", "7902-96591-0000 is listed twice, and line 2 of .* is the"),
        ("7902-96591-0001 TEXT\n", "lists 7902-96591-0001, and .*7902-96591-0001.wav is missing"),
    ],
)
def test_librispeech_rejects_a_listing_that_is_not_a_chapter_transcript(
    tmp_path: Path, lines: str, message: str
) -> None:
    dataset = _write_librispeech(tmp_path, {"7902-96591": {"7902-96591-0000": ("TEXT", 160)}})
    (dataset / librispeech.SPLIT / "7902/96591/7902-96591.trans.txt").write_text(lines, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        librispeech.recordings(dataset)


def test_librispeech_requires_a_transcript_file(tmp_path: Path) -> None:
    (tmp_path / librispeech.SPLIT).mkdir()

    with pytest.raises(ValueError, match="holds no .trans.txt file"):
        librispeech.recordings(tmp_path)


def test_librispeech_audio_reads_pcm16_as_float32_at_full_scale(tmp_path: Path) -> None:
    dataset = _write_librispeech(tmp_path, {"1-2": {"1-2-0000": ("A", 3), "1-2-0001": ("B", 2)}})
    # An unknown chunk of odd size, with its padding byte, sits between the format and the audio.
    path = dataset / librispeech.SPLIT / "1/2/1-2-0001.wav"
    samples = np.array([0, 16384, -32768], "<i2")
    data = b"data" + struct.pack("<I", 6) + samples.tobytes()
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
    chunks = fmt + b"LIST" + struct.pack("<I", 3) + b"abc\x00" + data
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks)
    first, second = librispeech.recordings(dataset)

    audio = librispeech.read_audio(dataset, second)

    assert second.sample_count == 3 and audio.dtype == np.float32
    assert audio.tolist() == [0.0, 0.5, -1.0]
    assert librispeech.read_audio(dataset, first).tolist() == [1 / 32768] * 3


def _format(encoding: int, channels: int, rate: int, bits: int) -> bytes:
    """A WAV header with this format chunk and no audio chunk."""
    block = channels * bits // 8
    chunk = struct.pack("<IHHIIHH", 16, encoding, channels, rate, rate * block, block, bits)
    return b"RIFF\x00\x00\x00\x00WAVEfmt " + chunk


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"fLaC not a wave file", "is not a WAV file"),
        (b"RIFF\x04\x00\x00\x00WAVE", "no format or no audio chunk"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt \x02\x00\x00\x00\x01\x00data\x00\x00\x00\x00", "format chunk of 2 bytes"),
        (b"RIFF\x00\x00\x00\x00WAVEdata\x00\x00\x00\x00", "audio chunk before its format chunk"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00", "ends inside its format chunk"),
        (_format(1, 2, 16000, 16), "found 16000 Hz with 2 channels"),
        (_format(1, 1, 8000, 16), "found 8000 Hz"),
        (_format(3, 1, 16000, 32), "expected PCM16 samples, found format 3 with 32 bits"),
        (_format(1, 1, 16000, 16) + b"data\x03\x00\x00\x00abc", "ends inside a sample: its audio chunk holds 3 bytes"),
        (_format(1, 1, 16000, 16) + b"data\x00\x00\x00\x00", "expected nonempty audio"),
    ],
)
def test_librispeech_rejects_a_file_that_is_not_a_pcm16_recording(tmp_path: Path, content: bytes, message: str) -> None:
    dataset = _write_librispeech(tmp_path, {"1-2": {"1-2-0000": ("A", 4)}})
    (dataset / librispeech.SPLIT / "1/2/1-2-0000.wav").write_bytes(content)

    with pytest.raises(ValueError, match=message):
        librispeech.recordings(dataset)


def test_librispeech_audio_rejects_a_recording_that_changed_since_it_was_listed(tmp_path: Path) -> None:
    dataset = _write_librispeech(tmp_path, {"1-2": {"1-2-0000": ("A", 4), "1-2-0001": ("B", 4)}})
    replaced, truncated = librispeech.recordings(dataset)
    folder = dataset / librispeech.SPLIT / "1/2"
    with wave.open(str(folder / "1-2-0000.wav"), "wb") as stream:
        stream.setparams((1, 2, librispeech.SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(2))
    content = (folder / "1-2-0001.wav").read_bytes()
    (folder / "1-2-0001.wav").write_bytes(content[:-2])

    with pytest.raises(ValueError, match="holds 1 samples, and its listing gave 4"):
        librispeech.read_audio(dataset, replaced)
    with pytest.raises(ValueError, match="ends inside its audio chunk: it holds 6 of 8 bytes"):
        librispeech.read_audio(dataset, truncated)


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


def test_package_reuses_one_build_and_isolates_separate_stage_files(tmp_path):
    from model_inputs.package import model_package

    encoder = tmp_path / "demo_w8_text_encoder_mpk.tar.gz"
    detector = tmp_path / "demo_w8_detector_mpk.tar.gz"
    encoder.touch()
    detector.touch()
    assets = tmp_path / "prompt_assets"
    assets.mkdir()
    components = {"text_encoder": encoder, "detector": detector}

    with model_package("demo", components, {"prompt_assets": assets}) as package:
        assert package == tmp_path

    # A stage selects verified files even if the build cache has extra archives.
    (tmp_path / "demo_other_detector_mpk.tar.gz").touch()
    with pytest.raises(RuntimeError, match="measurement failed"):
        with model_package("demo", components, {"prompt_assets": assets}) as staged:
            assert staged != tmp_path
            assert {p.resolve() for p in staged.iterdir()} == {encoder, detector, assets}
            raise RuntimeError("measurement failed")

    assert not staged.exists()
    assert encoder.exists() and detector.exists() and assets.exists()


def test_package_rejects_mixed_components(tmp_path):
    from model_inputs.package import model_package

    components = {
        "backbone": tmp_path / "demo_w8_backbone_mpk.tar.gz",
        "decoder": tmp_path / "demo_w16_decoder_mpk.tar.gz",
    }
    for path in components.values():
        path.touch()

    with pytest.raises(ValueError, match="different builds"), model_package("demo", components):
        pytest.fail("the staged components cannot belong to one model package")


def test_package_accepts_renamed_archive_for_a_single_component(tmp_path):
    from model_inputs.package import model_package

    archive = tmp_path / "encoder_mpk.tar.gz"
    archive.touch()

    with model_package("demo", {"encoder": archive}) as package:
        assert (package / "demo_staged_mpk.tar.gz").samefile(archive)

    assert not package.exists()
    assert archive.exists()


def test_package_rejects_missing_or_misplaced_inputs(tmp_path):
    from model_inputs.package import model_package

    archive = tmp_path / "demo_w8_backbone_mpk.tar.gz"
    with pytest.raises(ValueError, match="at least one"), model_package("demo", {}):
        pytest.fail()
    with pytest.raises(FileNotFoundError, match="missing backbone"), model_package("demo", {"backbone": archive}):
        pytest.fail()

    archive.touch()
    components = {"decoder": archive, "backbone": archive}
    with pytest.raises(ValueError, match="unexpected demo decoder"), model_package("demo", components):
        pytest.fail()

    single = {"model": archive}
    with pytest.raises(FileNotFoundError, match="missing assets"), model_package("demo", single, {"assets": archive}):
        pytest.fail()
    with pytest.raises(ValueError, match="invalid package entry"), model_package("demo", single, {"..": tmp_path}):
        pytest.fail()


def test_package_rejects_another_models_archive_before_renaming_it(tmp_path):
    from model_inputs.package import model_package

    for name in ("resnet_18_w8a8_mpk.tar.gz", "resnet_50_2_w16a16_mpk.tar.gz"):
        archive = tmp_path / name
        archive.touch()
        with pytest.raises(ValueError, match="belongs to resnet_"), model_package("resnet_50", {"model": archive}):
            pytest.fail("staging would present another model's archive under resnet_50's name")

    detector = tmp_path / "demo_w16a16_w8a8_mixed_detector_mpk.tar.gz"
    encoder = tmp_path / "other_w16a16_w8a8_mixed_text_encoder_mpk.tar.gz"
    detector.touch()
    encoder.touch()
    components = {"text_encoder": encoder, "detector": detector}
    with pytest.raises(ValueError, match="text_encoder archive belongs to other"), model_package("demo", components):
        pytest.fail()


def test_package_rejects_one_archive_for_several_components(tmp_path):
    from model_inputs.package import model_package

    archive = tmp_path / "encoder_mpk.tar.gz"
    archive.touch()
    alias = tmp_path / "detector_mpk.tar.gz"
    alias.symlink_to(archive)

    for detector in (archive, alias):
        components = {"text_encoder": archive, "detector": detector}
        with pytest.raises(ValueError, match="text_encoder and detector use the same archive"):
            with model_package("demo", components):
                pytest.fail()


def test_package_stages_renamed_archives_of_several_components(tmp_path):
    from model_inputs.package import model_package

    encoder = tmp_path / "text_encoder_mpk.tar.gz"
    detector = tmp_path / "detector_mpk.tar.gz"
    encoder.touch()
    detector.touch()

    with model_package("demo", {"text_encoder": encoder, "detector": detector}) as package:
        assert (package / "demo_staged_text_encoder_mpk.tar.gz").samefile(encoder)
        assert (package / "demo_staged_detector_mpk.tar.gz").samefile(detector)


def test_load_frame_picks_a_reproducible_720p_frame(tmp_path: Path) -> None:
    import cv2
    from model_inputs.frame import load_frame

    images_dir = tmp_path / "val2017"
    images_dir.mkdir()
    for name, color in (("a.jpg", (255, 0, 0)), ("b.jpg", (0, 255, 0))):
        assert cv2.imwrite(str(images_dir / name), np.full((240, 320, 3), color, np.uint8))

    first_path, first_frame = load_frame(tmp_path, "val2017")
    second_path, second_frame = load_frame(tmp_path, "val2017")
    assert first_path == second_path
    assert first_frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    np.testing.assert_array_equal(first_frame, second_frame)

    with pytest.raises(SystemExit, match="has no \\*.png images"):
        load_frame(tmp_path, "val2017", "*.png")


def test_report_stage_helpers_import_without_pyneat_cv2_or_numpy() -> None:
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    code = """
import builtins
blocked = {"pyneat", "cv2", "numpy", "afe", "sima_utils"}
real_import = builtins.__import__
def guard(name, *args, **kwargs):
    if name.partition(".")[0] in blocked:
        raise ImportError(f"blocked import: {name}")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guard
import model_report.accuracy as a
import model_report.performance as p
assert hasattr(a, "RunnerQueue") and hasattr(a, "prefetched") and hasattr(a, "save_accuracy_report")
assert hasattr(p, "parse_performance_args") and hasattr(p, "parse_multi_performance_args")
"""
    env = {**os.environ, "PYTHONPATH": str(root / "tools")}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_report_stage_helpers_parsers_mpks_queue_prefetch_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sys
    from types import SimpleNamespace

    from model_report.accuracy import (
        RunnerQueue,
        log_progress,
        parse_accuracy_args,
        parse_mpk,
        prefetched,
        save_accuracy_report,
    )
    from model_report.performance import (
        parse_mpks,
        parse_multi_performance_args,
        parse_performance_args,
    )

    perf = parse_performance_args(
        "Perf.", ["--mpk", "m.tar.gz", "--dataset", f"coco={tmp_path}", "--output", str(tmp_path / "out")]
    )
    assert perf.mpk == Path("m.tar.gz") and perf.dataset_id == "coco" and perf.dataset_dir == tmp_path

    multi = parse_multi_performance_args(
        "Multi.",
        [
            "--mpk",
            "backbone=a.tar.gz",
            "--mpk",
            "decoder=b.tar.gz",
            "--dataset",
            f"coco={tmp_path}",
            "--output",
            str(tmp_path),
        ],
    )
    assert parse_mpks(multi.mpk, ("backbone", "decoder")) == {
        "backbone": Path("a.tar.gz"),
        "decoder": Path("b.tar.gz"),
    }

    acc = parse_accuracy_args(
        "Acc.", ["--mpk", "model=m.tar.gz", "--dataset", f"coco={tmp_path}", "--output", str(tmp_path), "--limit", "5"]
    )
    assert parse_mpk(acc.mpk) == Path("m.tar.gz") and acc.limit == 5

    with pytest.raises(SystemExit, match="model=<path>"):
        parse_mpk(["other=m.tar.gz"])
    with pytest.raises(SystemExit, match="duplicate"):
        parse_mpks(["a=1", "a=2"], ("a",))

    assert list(prefetched(lambda x: x * 2, [1, 2, 3, 4], workers=2, prefetch=2)) == [2, 4, 6, 8]

    closed = []

    class FakeRunner:
        def __init__(self) -> None:
            self.items: list[list[int]] = []

        def push(self, tensors: list[int]) -> bool:
            self.items.append(tensors)
            return True

        def pull(self, timeout_ms: int) -> SimpleNamespace:
            return SimpleNamespace(tensors=self.items.pop(0))

        def close_input(self) -> None:
            pass

        def close(self) -> None:
            closed.append(True)

    fake_model = SimpleNamespace(build=lambda tensors, run_options: FakeRunner())
    options = SimpleNamespace(queue_depth=2)
    with RunnerQueue(fake_model, options) as queue:
        queue.push(10, "first")
        queue.push([20, 30], "second")
        assert queue.full
        assert queue.pull()[0] == "first"
        item, sample = queue.pull()
        assert item == "second" and sample.tensors == [20, 30]
        queue.close_input()
    assert closed == [True]

    log_progress(1, 2, 0.0)
    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(__version__="0.6.2", build_info=lambda: {}))
    report = save_accuracy_report(
        tmp_path / "rep",
        "coco-2017-val",
        {"coco_map": 0.4},
        split="val2017",
        evaluated_samples=10,
        available_samples=5000,
        details={"inference_seconds": 1.5},
    )
    doc = json.loads((tmp_path / "rep" / "model-report.json").read_text(encoding="utf-8"))
    assert report.document == doc
    assert doc["datasets"]["coco-2017-val"]["metrics"]["coco_map"] == 0.4
