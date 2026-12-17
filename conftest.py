"""Fixtures for each model's tests under models/<id>/tests/.

A test that takes `converted`, `compiled`, `accuracy` or `performance` checks that real stage output and
runs only where it exists: scripts/run_model_tests.sh passes its path with the option of the same name.
Without the option pytest deselects the test, so a plain run checks only what needs no stage output.

A test parametrized with `profile_id` is skipped for a build profile its model.yaml leaves out, such as one
commented out until it builds.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import sys
import tarfile
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from model_registry.errors import ValidationError
from model_registry.model import MODEL_FILE, load_model
from model_registry.model_tests import STAGE_GROUP, TESTS_FILE, load_model_tests, skip_reason

STAGE_OUTPUTS = {
    "converted": "first conversion output the conversion tests check",
    "compiled": "one build's compile output directory, <root>/<model>/<build profile>",
    "accuracy": "model-report.json the accuracy tests check",
    "performance": "model-report.json the performance tests check",
}
# Compiler and DevKit modules the model scripts import but the tests never call. Where one is not
# installed, a loaded script gets a stand-in for it.
COMPILER_AND_BOARD_MODULES = (
    "afe",
    "afe.apis",
    "afe.apis.defines",
    "afe.apis.loaded_net",
    "afe.apis.model",
    "afe.core",
    "afe.core.configs",
    "afe.core.utils",
    "afe.ir",
    "afe.ir.tensor_type",
    "afe.load",
    "afe.load.importers",
    "afe.load.importers.general_importer",
    "sima_utils",
    "sima_utils.data",
    "sima_utils.data.data_generator",
    "onnxruntime",
    "pyneat",
    "faster_coco_eval",
    "faster_coco_eval.core",
    "shapely",
)
MISSING_MODULES = [
    name for name in COMPILER_AND_BOARD_MODULES if importlib.util.find_spec(name.partition(".")[0]) is None
]


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("model stage outputs")
    for name, help_text in STAGE_OUTPUTS.items():
        group.addoption(f"--{name}", type=Path, help=help_text)
    group.addoption("--build-profile", help="the build profile an accuracy or performance report measured")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the tests whose stage outputs were given, or only those needing none; skip the files tests.yaml skips."""
    given = {name for name in STAGE_OUTPUTS if config.getoption(name)}
    selected, deselected = [], []
    for item in items:
        needed = _stage_outputs(item)
        runs = bool(needed) and needed <= given if given else not needed
        (selected if runs else deselected).append(item)
        reason = _skip_reason(item.path) if runs else None
        if reason:
            item.add_marker(pytest.mark.skip(reason=f"skipped in {TESTS_FILE}: {reason}"))
        profile_id = _undeclared_profile(item) if runs else None
        if profile_id:
            item.add_marker(pytest.mark.skip(reason=f"{MODEL_FILE} does not declare build profile {profile_id}"))
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


def _stage_outputs(item: pytest.Item) -> set[str]:
    """The stage-output fixtures of this file the test takes; a test's own fixture of the same name is not one."""
    definitions = getattr(item, "_fixtureinfo", None)
    definitions = definitions.name2fixturedefs if definitions else {}
    return {
        name
        for name in STAGE_OUTPUTS
        if name in definitions and definitions[name][-1].func.__module__ == _stage_outputs.__module__
    }


def _skip_reason(path: Path) -> str | None:
    """The tests.yaml skip_reason of models/<id>/tests/<group>/test_<stage>.py, when its tests are skipped."""
    stage = path.stem.removeprefix("test_")
    if path.parent.parent.name != "tests" or STAGE_GROUP.get(stage) != path.parent.name:
        return None
    try:
        return skip_reason(load_model_tests(path.parents[2]), stage)
    except ValidationError as exc:
        raise pytest.UsageError(str(exc)) from exc


def _undeclared_profile(item: pytest.Item) -> str | None:
    """The `profile_id` a test is parametrized with, when the model.yaml of its models/<id> folder leaves it out."""
    callspec = getattr(item, "callspec", None)
    profile_id = callspec.params.get("profile_id") if callspec else None
    model_dir = next(
        (parent for parent in item.path.parents if parent.parent.name == "models" and (parent / MODEL_FILE).is_file()),
        None,
    )
    if profile_id is None or model_dir is None:
        return None
    return None if profile_id in _declared_profiles(model_dir) else profile_id


@cache
def _declared_profiles(model_dir: Path) -> frozenset[str]:
    try:
        return frozenset(profile["id"] for profile in load_model(model_dir)["build_profiles"])
    except ValidationError as exc:
        raise pytest.UsageError(str(exc)) from exc


def _given(request: pytest.FixtureRequest, name: str) -> Path:
    path = request.config.getoption(name)
    if path is None:
        raise pytest.UsageError(f"--{name} is required by {request.node.nodeid}")
    return path


@pytest.fixture
def model_dir(request: pytest.FixtureRequest) -> Path:
    """The models/<id> folder of the requesting test."""
    for parent in request.path.parents:
        if parent.parent.name == "models" and (parent / "model.yaml").is_file():
            return parent
    raise pytest.UsageError(f"{request.path} is not inside a models/<id> folder")


@pytest.fixture
def declared_source(model_dir: Path) -> dict[str, Any]:
    """The source the model.yaml's default conversion declares."""
    return load_model(model_dir)["conversion"]["default"]["source"]


@pytest.fixture
def declared_sample_scored(model_dir: Path) -> Callable[..., None]:
    """Assert that a dataset's accuracy report scored the sample model.yaml's accuracy.samples declares, clamped to
    the dataset's size, less the recordings the script left out."""
    declared = load_model(model_dir)["accuracy"]["samples"]

    def check(accuracy: dict[str, Any], dataset_name: str, available: int, left_out: int = 0) -> None:
        dataset = accuracy["datasets"][dataset_name]
        assert dataset["available_samples"] == available
        assert dataset["evaluated_samples"] == min(declared, available) - left_out

    return check


@pytest.fixture
def load_script(model_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], ModuleType]:
    """Import one of the model's scripts by its path under scripts/, such as "compile" or "calibration"."""
    for name in MISSING_MODULES:
        monkeypatch.setitem(sys.modules, name, MagicMock())

    def load(name: str) -> ModuleType:
        path = model_dir / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"{model_dir.name}_{name.replace('/', '_')}", path)
        assert spec and spec.loader, f"cannot load {path}"
        module = importlib.util.module_from_spec(spec)
        # A script's dataclasses look their module up while it runs.
        monkeypatch.setitem(sys.modules, spec.name, module)
        # Scripts import their siblings by name, so another model's sibling must not stand in for this one's.
        shadowed = {item.stem: sys.modules.pop(item.stem, None) for item in path.parent.glob("*.py")}
        sys.path.insert(0, str(path.parent))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(str(path.parent))
            for sibling, previous in shadowed.items():
                if previous is None:
                    sys.modules.pop(sibling, None)
                else:
                    sys.modules[sibling] = previous
        return module

    return load


class _SavedAsJson(SimpleNamespace):
    """A Core result whose save() writes its fields as the JSON Core would."""

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


class _Clock:
    """Stands in for the time module: a test moves `now`, so it decides how long a step takes."""

    now = 0.0

    def perf_counter(self) -> float:
        return self.now


@pytest.fixture
def encode_image() -> Callable[..., bytes]:
    """Encodes a width x height image of one RGB colour as PNG bytes."""
    import cv2
    import numpy as np

    def encode(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
        image = np.zeros((height, width, 3), np.uint8)
        image[:] = colour[::-1]  # OpenCV writes BGR.
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        return encoded.tobytes()

    return encode


@pytest.fixture
def write_tar_gz() -> Callable[[Path, dict[str, bytes]], Path]:
    """Writes a gzip tar archive at the path that holds each named file with its content."""

    def write(path: Path, files: dict[str, bytes]) -> Path:
        with tarfile.open(path, "w:gz") as archive:
            for name, content in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
        return path

    return write


@pytest.fixture
def speech_measurement_clock(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Lets a speech model's performance.py run without a DevKit.

    PyNeat and the clock of model_report.speech_performance are stand-ins, and a measurement ends after two
    measured passes. The test's transcriber moves the returned clock's `now` by what a recording takes.
    It follows load_script, whose own stand-in for PyNeat it replaces.
    """
    from model_report import speech_performance

    clock = _Clock()
    monkeypatch.setattr(speech_performance, "time", clock)
    monkeypatch.setattr(speech_performance, "MIN_PASSES", 2)
    monkeypatch.setattr(speech_performance, "MIN_SPAN_SECONDS", 0)
    pyneat = SimpleNamespace(
        TelemetryMonitor=lambda: SimpleNamespace(start=lambda: None, stop=_SavedAsJson),
        BenchmarkReport=_SavedAsJson,
        __version__="0.6.2",
        build_info=lambda: {"version": "0.6.2"},
    )
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    return clock


@pytest.fixture
def write_silent_fleurs() -> Callable[[Path, dict[str, int]], None]:
    """Writes a FLEURS test split of silent PCM16 recordings: each file name with its length in seconds, listed
    in the order given."""
    import wave

    def write(directory: Path, seconds: dict[str, int]) -> None:
        (directory / "audio/test").mkdir(parents=True)
        for name, length in seconds.items():
            with wave.open(str(directory / "audio/test" / name), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(bytes(length * 16000 * 2))
        rows = [f"5\t{name}\tSentence.\tsentence\tx\t{length * 16000}\tMALE" for name, length in seconds.items()]
        (directory / "test.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    return write


@pytest.fixture
def write_librispeech() -> Callable[[Path, dict[str, tuple[str, Any]]], None]:
    """Writes a LibriSpeech test-other split: each <speaker>-<chapter>-<utterance>.wav with its transcript and its
    PCM16 samples, listed in its chapter's transcript file in the order given."""
    import wave

    import numpy as np

    def write(directory: Path, recordings: dict[str, tuple[str, Any]]) -> None:
        for name, (transcript, audio) in recordings.items():
            speaker, chapter, _ = name.split("-")
            folder = directory / "test-other" / speaker / chapter
            folder.mkdir(parents=True, exist_ok=True)
            with wave.open(str(folder / name), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(np.asarray(audio, "<i2").tobytes())
            with (folder / f"{speaker}-{chapter}.trans.txt").open("a", encoding="utf-8") as listing:
                listing.write(f"{name.removesuffix('.wav')} {transcript}\n")

    return write


# The fixtures below serve the tests of the Parakeet TDT family: Parakeet TDT and Fluid Speech Pro.


@pytest.fixture
def small_parakeet_tdt() -> Callable[..., tuple[ModuleType, Any]]:
    """Builds a random two-block Parakeet TDT model from the upstream classes, returned with torch. Its encoder
    scales its input unless the caller passes scale_input=False."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    def build(scale_input: bool = True) -> tuple[ModuleType, Any]:
        encoder = transformers.ParakeetEncoderConfig(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            num_mel_bins=16,
            subsampling_conv_channels=8,
            scale_input=scale_input,
        )
        config = transformers.ParakeetTDTConfig(
            encoder_config=encoder, decoder_hidden_size=24, num_decoder_layers=2, vocab_size=11, blank_token_id=10
        )
        torch.manual_seed(0)
        model = transformers.ParakeetForTDT(config).eval()
        # Upstream starts these biases at zero, which would leave their part of the attention untested.
        for block in model.encoder.layers:
            torch.nn.init.normal_(block.self_attn.bias_u)
            torch.nn.init.normal_(block.self_attn.bias_v)
        return torch, model

    return build


@pytest.fixture
def small_frame_cleaner() -> Callable[[ModuleType, ModuleType], Any]:
    """Builds upstream's frame cleaner block for small_parakeet_tdt's model through surgery.upstream_frame_cleaner,
    from random tensors as convert.py saves them to frame_cleaner.pt."""
    # The kernel reaches 7 rows to each side, past the 11 rows of audio in the tests' shorter window.
    kernel = 15

    def build(torch: ModuleType, surgery: ModuleType) -> Any:
        generator = torch.Generator().manual_seed(1)
        shapes = _frame_cleaner_shapes(hidden_size=32, size=16, kernel=kernel)
        weights = {name: torch.randn(shape, generator=generator) * 0.3 for name, shape in shapes.items()}
        return surgery.upstream_frame_cleaner({"state_dict": weights, "kernel_size": kernel})

    return build


def _frame_cleaner_shapes(hidden_size: int, size: int, kernel: int) -> dict[str, list[int]]:
    """The shape of each frame cleaner tensor, by its name in frame_cleaner.pt."""
    return {
        "ln.weight": [hidden_size],
        "ln.bias": [hidden_size],
        "down.weight": [size, hidden_size],
        "down.bias": [size],
        "mix.weight": [size, 1, kernel],
        "mix.bias": [size],
        "up.weight": [hidden_size, size],
        "up.bias": [hidden_size],
    }


@pytest.fixture
def padded_speech_features() -> Callable[[ModuleType, ModuleType, Any, int, int], tuple[Any, Any, Any, Any]]:
    """Builds seeded features with zeros after the valid frames, and the upstream and exported forms of the
    padding: the attention mask, and surgery.padding_inputs' masks and bias."""
    import numpy as np

    def build(torch: ModuleType, surgery: ModuleType, window: Any, valid: int, bins: int) -> tuple[Any, Any, Any, Any]:
        features = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, window.mel_frames, bins))).float()
        features[:, valid:] = 0
        masks, bias = (torch.from_numpy(value) for value in surgery.padding_inputs(window, valid))
        return features, (torch.arange(window.mel_frames)[None] < valid).long(), masks, bias

    return build


@pytest.fixture
def encoder_mpk_manifest() -> Callable[[Any, ModuleType], dict[str, Any]]:
    """Builds the manifest a BF16 build of the encoder carries: a cast per input, the MLA segment, a cast back."""

    def build(window: Any, surgery: ModuleType) -> dict[str, Any]:
        inputs = [{"name": name, "size": math.prod(shape) * 4} for name, shape in window.input_shapes.items()]
        casts = [
            {"processor": "EV74", "config_params": {"kernel": "cast_transform", "params": {"out_dtype": "bfloat16"}}}
            for _ in inputs
        ]
        output = {"name": surgery.OUTPUT, "size": math.prod(window.output_shape) * 4}
        return {
            "input_nodes": inputs,
            "plugins": [
                *casts,
                {"processor": "MLA", "config_params": {}},
                {
                    "processor": "EV74",
                    "config_params": {"kernel": "cast_transform", "params": {"in_dtype": "bfloat16"}},
                    "output_nodes": [output],
                },
            ],
        }

    return build


@pytest.fixture
def write_mpk() -> Callable[..., Path]:
    """Writes an MPK archive at the path: the manifest as model_mpk.json, and each named member empty."""

    def write(path: Path, manifest: dict[str, Any], members: Sequence[str] = ("model.elf",)) -> Path:
        with tarfile.open(path, "w:gz") as archive:
            for name, data in [("model_mpk.json", json.dumps(manifest).encode()), *((name, b"") for name in members)]:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return path

    return write


@pytest.fixture
def small_parakeet_tdt_config() -> Callable[[int], Any]:
    """Builds a two-block Parakeet TDT configuration of the hidden size, with a feed-forward four times as wide, no
    input scaling and no attention bias."""
    transformers = pytest.importorskip("transformers")

    def build(hidden_size: int) -> Any:
        encoder = transformers.ParakeetEncoderConfig(
            hidden_size=hidden_size,
            intermediate_size=4 * hidden_size,
            num_attention_heads=4,
            num_hidden_layers=2,
            num_mel_bins=16,
            subsampling_conv_channels=8,
            scale_input=False,
            attention_bias=False,
        )
        return transformers.ParakeetTDTConfig(
            encoder_config=encoder, decoder_hidden_size=24, num_decoder_layers=2, vocab_size=11, blank_token_id=10
        )

    return build


@pytest.fixture
def parakeet_feature_extractor() -> Callable[[dict[str, Any]], Any]:
    """Builds upstream's feature extractor from the feature_extractor entry of a processor_config.json."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("librosa")

    def build(settings: dict[str, Any]) -> Any:
        return transformers.ParakeetFeatureExtractor(
            **{key: value for key, value in settings.items() if key != "feature_extractor_type"}
        )

    return build


@pytest.fixture
def nemo_frontend_tensors(parakeet_feature_extractor: Callable[[dict[str, Any]], Any]) -> Callable[..., dict[str, Any]]:
    """Builds NeMo's log-mel filters and window, as a NeMo checkpoint stores them, from convert.frontend_arrays of
    the feature extractor the settings describe."""

    def build(convert: ModuleType, settings: dict[str, Any]) -> dict[str, Any]:
        frontend = convert.frontend_arrays(parakeet_feature_extractor(settings))
        frontend["mel_filters"] = frontend["mel_filters"][None]
        return {nemo: frontend[name] for nemo, name in convert.NEMO_FRONTEND_TENSORS.items()}

    return build


@pytest.fixture
def nemo_name() -> Callable[[str], str]:
    """Turns a transformers Parakeet TDT tensor name into the NeMo name it comes from."""
    # transformers' names and the NeMo names they come from, in the order that turns one into the other.
    names = (
        ("encoder.subsampling.layers.", "encoder.pre_encode.conv."),
        ("encoder.subsampling.linear.", "encoder.pre_encode.out."),
        (".conv.norm.", ".conv.batch_norm."),
        ("relative_k_proj", "linear_pos"),
        ("q_proj", "linear_q"),
        ("k_proj", "linear_k"),
        ("v_proj", "linear_v"),
        ("o_proj", "linear_out"),
        ("bias_u", "pos_bias_u"),
        ("bias_v", "pos_bias_v"),
        ("decoder.embedding.", "decoder.prediction.embed."),
        ("decoder.lstm.", "decoder.prediction.dec_rnn.lstm."),
        ("decoder.decoder_projector.", "joint.pred."),
        ("encoder_projector.", "joint.enc."),
        ("joint.head.", "joint.joint_net.2."),
    )

    def rename(name: str) -> str:
        for hf, nemo in names:
            name = name.replace(hf, nemo)
        return name

    return rename


@pytest.fixture
def frame_cleaner_tensors() -> Callable[[ModuleType, int, int, int], dict[str, Any]]:
    """Builds random frame cleaner tensors of the sizes, seeded, by their names in frame_cleaner.pt."""

    def build(torch: ModuleType, hidden_size: int, size: int, kernel: int) -> dict[str, Any]:
        generator = torch.Generator().manual_seed(0)
        shapes = _frame_cleaner_shapes(hidden_size, size, kernel)
        return {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}

    return build


# The fixtures below serve the tests of the Nemotron 3.5 ASR Streaming models, one per chunk size.


@pytest.fixture
def nemotron_checkpoint_config() -> Callable[[Path], tuple[SimpleNamespace, dict[str, Any]]]:
    """Reads the pinned checkpoint's configuration from the model's tests/fixtures/checkpoint_config.json, as
    surgery.chunk_sizes reads it from transformers, with its processor configuration."""

    def read(model_dir: Path) -> tuple[SimpleNamespace, dict[str, Any]]:
        document = json.loads((model_dir / "tests/fixtures/checkpoint_config.json").read_text(encoding="utf-8"))
        encoder = SimpleNamespace(**document["config"]["encoder_config"])
        return SimpleNamespace(**{**document["config"], "encoder_config": encoder}), document["processor_config"]

    return read


@pytest.fixture
def nemotron_runtime_config(
    nemotron_checkpoint_config: Callable[[Path], tuple[SimpleNamespace, dict[str, Any]]],
) -> Callable[[Path, Callable[[str], ModuleType]], dict[str, Any]]:
    """Builds runtime_config.json as the model's surgery.py writes it for the pinned checkpoint and chunk profile."""

    def build(model_dir: Path, load_script: Callable[[str], ModuleType]) -> dict[str, Any]:
        pytest.importorskip("onnx")
        surgery = load_script("surgery")
        config, processor_config = nemotron_checkpoint_config(model_dir)
        sizes = surgery.chunk_sizes(surgery.CHUNK_PROFILE, config, processor_config)
        return surgery.runtime_config(sizes, config, processor_config)

    return build


@pytest.fixture
def nemotron_transcriber() -> Callable[..., Any]:
    """Builds the model's Transcriber without a DevKit: tensors stay NumPy arrays and the encoder returns marked
    state outputs. Each encoder call's inputs are kept in the transcriber's `calls`."""
    import numpy as np

    def build(
        benchmark: ModuleType, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, language: str = "en-US"
    ) -> Any:
        transcriber = benchmark.Transcriber.__new__(benchmark.Transcriber)
        transcriber.config = config
        transcriber.prompts = {"auto": 101, "en-US": 0}
        transcriber.language_prompt = transcriber.prompt_index(language)
        transcriber.filters = transcriber.window = transcriber.predictor = transcriber.joiner = None
        transcriber.zero_states = {name: "zero" for name in config["state_feedback"].values()}
        transcriber.zero_states[config["feature_state"]["input"]] = "zero"
        transcriber.tokenizer = SimpleNamespace(decode=lambda tokens, **_: "Hello")
        transcriber.tensor = lambda value: value
        transcriber.calls = []

        def encode(inputs: dict[str, Any]) -> tuple[Any, dict[str, str]]:
            transcriber.calls.append(dict(inputs))
            outputs = {output: f"{output}@{len(transcriber.calls)}" for output in config["state_feedback"]}
            return np.zeros((1, config["chunk_frames"], config["decoder_hidden_size"]), np.float32), outputs

        transcriber.encode = encode
        monkeypatch.setattr(benchmark, "Decoder", lambda *_: SimpleNamespace(tokens=[1], step=lambda encoded: None))
        return transcriber

    return build


@pytest.fixture
def write_marked_fleurs() -> Callable[[Path, dict[str, str]], None]:
    """Writes a FLEURS test split with one second of PCM16 sound per sentence, listed in reverse filename order.
    Each sample holds the recording's 1-based position as hundredths of full scale, so a transcriber can tell
    which recording a sound belongs to."""
    import wave

    import numpy as np

    def write(directory: Path, sentences: dict[str, str]) -> None:
        (directory / "audio/test").mkdir(parents=True)
        rows = []
        for position, (name, sentence) in enumerate(sentences.items(), start=1):
            audio = np.full(16000, round(position / 100 * 32768), "<i2")
            with wave.open(str(directory / "audio/test" / name), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(audio.tobytes())
            rows.append(f"{position}\t{name}\t{sentence}\t{sentence.lower()}\tx\t{len(audio)}\tFEMALE")
        (directory / "test.tsv").write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")

    return write


@pytest.fixture
def hugging_face_file_set() -> Callable[[ModuleType], dict[str, Any]]:
    """Builds the source a model's convert.py expects: a Hugging Face file set of its checkpoint and assets."""

    def build(convert: ModuleType) -> dict[str, Any]:
        files = [{"path": name} for name in (convert.CHECKPOINT, *convert.ASSETS)]
        return {"type": "file_set", "entrypoint": convert.CHECKPOINT, "files": files}

    return build


@pytest.fixture
def small_nemotron_asr() -> Callable[[], Any]:
    """Builds a randomly initialized upstream model with two blocks, small enough to trace in seconds."""

    def build() -> Any:
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        torch.manual_seed(0)
        config = transformers.Nemotron3_5AsrConfig(
            encoder_config={
                "model_type": "nemotron_asr_streaming_encoder",
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "intermediate_size": 32,
                "num_mel_bins": 16,
                "subsampling_conv_channels": 4,
                "sliding_window": 5,
                "attention_bias": False,
                "convolution_bias": True,
                "scale_input": True,
            },
            decoder_hidden_size=8,
            num_decoder_layers=2,
            vocab_size=11,
            blank_token_id=10,
            num_prompts=4,
            prompt_intermediate_size=12,
            default_prompt_id=1,
        )
        model = transformers.Nemotron3_5AsrForRNNT(config).eval()
        # The default initialization leaves biases at zero, which would hide a bias a rewrite drops.
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.3)
        return model

    return build


@pytest.fixture
def nemotron_upstream_trace() -> Callable[[ModuleType, Any, Any, list[Any]], dict[str, Any]]:
    """Runs upstream's streaming encoder over consecutive chunks through surgery.upstream_chunks, and returns what
    each replaced module took and returned per chunk, with the encoded output."""

    def trace_chunks(surgery: ModuleType, model: Any, sizes: Any, features: list[Any]) -> dict[str, Any]:
        trace: dict[str, Any] = {"subsampling": [], "blocks": [[] for _ in model.encoder.layers]}
        scale = model.encoder.input_scale
        hooks = [
            model.encoder.subsampling.register_forward_hook(
                # The encoder scales this tensor in place afterwards, so the hook keeps a scaled copy.
                lambda module, arguments, output: trace["subsampling"].append(output.clone() * scale)
            )
        ]
        for index, layer in enumerate(model.encoder.layers):
            hooks.append(
                layer.register_forward_hook(
                    lambda module, arguments, output, index=index: trace["blocks"][index].append(
                        (arguments[0].clone(), output.clone())
                    )
                )
            )
        trace["encoded"] = surgery.upstream_chunks(model, sizes, features)
        for hook in hooks:
            hook.remove()
        return trace

    return trace_chunks


@pytest.fixture
def blocks_with_their_own_bias_preparation() -> Callable[[ModuleType, tuple[int, ...]], Any]:
    """Builds an ONNX graph with one Slice, Transpose and Add per block on the shared attention_bias input, as
    separate exports leave them; each block slices the key count given for it."""
    pytest.importorskip("onnx")
    import numpy as np
    from model_registry.dependencies import onnx_opset_version
    from onnx import TensorProto, helper, numpy_helper

    def value(name: str, shape: tuple[int, ...]) -> Any:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))

    def build(surgery: ModuleType, key_counts: tuple[int, ...]) -> Any:
        nodes, initializers = [], []
        scores = "scores"
        for block, key_count in enumerate(key_counts):
            prefix = f"b{block:02d}/"
            for name, values in (("starts", [0]), ("ends", [key_count]), ("axes", [3])):
                initializers.append(numpy_helper.from_array(np.array(values, np.int64), prefix + name))
            slice_inputs = [surgery.ATTENTION_BIAS, prefix + "starts", prefix + "ends", prefix + "axes"]
            nodes.append(helper.make_node("Slice", slice_inputs, [prefix + "sliced"]))
            nodes.append(helper.make_node("Transpose", [prefix + "sliced"], [prefix + "bias"], perm=[0, 3, 1, 2]))
            nodes.append(helper.make_node("Add", [scores, prefix + "bias"], [prefix + "scores"]))
            scores = prefix + "scores"
        graph = helper.make_graph(
            nodes,
            "fixture",
            [value("scores", (1, 3, 1, 2)), value(surgery.ATTENTION_BIAS, (1, 1, 2, 4))],
            [value(scores, (1, 3, 1, 2))],
            initializers,
        )
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", onnx_opset_version())], ir_version=8)

    return build


@pytest.fixture
def write_nemotron_encoder_mpk() -> Callable[[Path, str, dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]], Path]:
    """Writes an encoder MPK at the path whose manifest casts each given input and output to and from BF16 around
    one MLA plugin. Each case other than "valid" breaks one property compile.audit_mpk checks; "missing input"
    leaves the last input out of the manifest."""

    def cast(name: str, shape: tuple[int, ...], source: str, to_bf16: bool) -> dict[str, Any]:
        sizes = [math.prod(shape) * 4, math.prod(shape) * 2]
        dtypes = ["float32", "bfloat16"]
        if not to_bf16:
            sizes, dtypes = sizes[::-1], dtypes[::-1]
        layout = [shape[0], *shape[2:], shape[1]]
        return {
            "name": name,
            "processor": "EV74",
            "config_params": {
                "kernel": "cast_transform",
                "params": {
                    "in_dtype": dtypes[0],
                    "out_dtype": dtypes[1],
                    "input_shapes": [layout],
                    "output_shapes": [layout],
                },
            },
            "input_nodes": [{"name": source, "size": sizes[0]}],
            "output_nodes": [{"name": name, "size": sizes[1]}],
        }

    def write(path: Path, case: str, inputs: dict[str, tuple[int, ...]], outputs: dict[str, tuple[int, ...]]) -> Path:
        input_casts = [cast(f"cast_{i}", shape, name, True) for i, (name, shape) in enumerate(inputs.items())]
        output_casts = [cast(f"cast_out_{i}", shape, f"MLA_0_{i}", False) for i, shape in enumerate(outputs.values())]
        mla = {
            "name": "MLA_0",
            "processor": "MLA",
            "config_params": {},
            "input_nodes": [plugin["output_nodes"][0] for plugin in input_casts],
            "output_nodes": [plugin["input_nodes"][0] for plugin in output_casts],
        }
        final = {
            "name": "PassThrough",
            "processor": "EV74",
            "config_params": {"kernel": "pass_through"},
            "input_nodes": [plugin["output_nodes"][0] for plugin in output_casts],
            "output_nodes": [],
        }
        plugins = [*input_casts, mla, *output_casts, final]
        members = ["encoder_mpk.json", "encoder_stage1_mla.elf"]
        if case == "host stage":
            plugins.append({"name": "slice", "processor": "EV74", "config_params": {"kernel": "slice_transform"}})
        elif case == "float32 input":
            input_casts[0]["config_params"]["params"]["out_dtype"] = "float32"
        elif case == "padded output":
            mla["output_nodes"][0] = {**mla["output_nodes"][0], "size": mla["output_nodes"][0]["size"] * 2}
        elif case == "second ELF":
            members.append("encoder_stage2_mla.elf")
        elif case == "shared object":
            members.append("libhost.so")
        manifest = {
            "input_nodes": [
                {"name": name, "size": math.prod(shape) * 4}
                for index, (name, shape) in enumerate(inputs.items())
                if not (case == "missing input" and index == len(inputs) - 1)
            ],
            "plugins": plugins,
        }
        with tarfile.open(path, "w:gz") as archive:
            for member in members:
                data = json.dumps(manifest).encode() if member.endswith(".json") else b"x"
                info = tarfile.TarInfo(member)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return path

    return write


@pytest.fixture
def converted(request: pytest.FixtureRequest) -> Path:
    """The first conversion output, with the others beside it."""
    return _given(request, "converted")


@pytest.fixture
def compiled(request: pytest.FixtureRequest) -> Path:
    """One build's compile output: compile-outputs.json and a folder per component holding its MPK."""
    return _given(request, "compiled")


@pytest.fixture
def accuracy(request: pytest.FixtureRequest) -> dict[str, Any]:
    """The build profile's DevKit accuracy report, as published (schemas/model-report.schema.json)."""
    return json.loads(_given(request, "accuracy").read_text(encoding="utf-8"))


@pytest.fixture
def performance(request: pytest.FixtureRequest) -> dict[str, Any]:
    """The build profile's DevKit performance report, as published (schemas/model-report.schema.json)."""
    return json.loads(_given(request, "performance").read_text(encoding="utf-8"))


@pytest.fixture
def build_profile(request: pytest.FixtureRequest) -> str:
    """The build profile the given compile output or DevKit report belongs to."""
    if request.config.getoption("accuracy") or request.config.getoption("performance"):
        profile = request.config.getoption("build_profile")
        if profile is None:
            raise pytest.UsageError("--build-profile is required with an accuracy or performance report")
        return profile
    if request.config.getoption("compiled"):
        outputs = json.loads((_given(request, "compiled") / "compile-outputs.json").read_text(encoding="utf-8"))
        return outputs["build_profile_id"]
    raise pytest.UsageError(f"build_profile needs --compiled, --accuracy or --performance: {request.node.nodeid}")
