"""Fixtures for each model's tests under models/<id>/tests/.

A test that takes `converted`, `compiled`, `accuracy` or `performance` checks that real stage output and
runs only where it exists: scripts/run_model_tests.sh passes its path with the option of the same name.
Without the option pytest deselects the test, so a plain run checks only what needs no stage output.

A test parametrized with `profile_id` is skipped for a build profile its model.yaml leaves out, such as one
commented out until it builds.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import json
import sys
import tarfile
import weakref
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.dependencies import onnx_opset_version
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
    "tokenizers",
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
    """Assert that a dataset's accuracy report scored the samples model.yaml's accuracy datasets declare, clamped to
    the dataset's size, less the recordings the script left out. The script takes them as its one --limit."""
    (declared,) = {pin["samples"] for pin in load_model(model_dir)["accuracy"]["datasets"].values() if "samples" in pin}

    def check(accuracy: dict[str, Any], dataset_name: str, available: int, left_out: int = 0) -> None:
        dataset = accuracy["datasets"][dataset_name]
        assert dataset["available_samples"] == available
        assert dataset["evaluated_samples"] == min(declared, available) - left_out

    return check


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


@pytest.fixture
def isolated_script_dir():
    """Let scripts import their own siblings and utils package by name, including those loaded indirectly.

    Each name, and each submodule such as utils.compile_helpers, comes from the directory while it is isolated;
    afterwards, even after a failure, the modules of those names loaded before it are back."""

    def owned(names: set[str]) -> list[str]:
        return [module for module in sys.modules if module.partition(".")[0] in names]

    @contextmanager
    def isolate(directory: Path) -> Iterator[None]:
        names = {path.stem for path in directory.glob("*.py")} | {"utils"}
        previous = {module: sys.modules.pop(module) for module in owned(names)}
        sys.path.insert(0, str(directory))
        importlib.invalidate_caches()
        try:
            yield
        finally:
            sys.path.remove(str(directory))
            for module in owned(names):
                del sys.modules[module]
            sys.modules.update(previous)

    return isolate


@pytest.fixture
def load_script(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch, isolated_script_dir
) -> Iterator[Callable[[str], ModuleType]]:
    """Import a model script by name. Each sibling loads once per test."""
    for name in MISSING_MODULES:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    with isolated_script_dir(model_dir / "scripts"):
        yield importlib.import_module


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


class _HostTensor:
    """A PyNeat input tensor stand-in that owns its array and can be weakly referenced. It ignores the layout,
    image format and memory a script passes, which only the device reads."""

    def __init__(self, array: Any, copy: bool, **metadata: Any) -> None:
        self.array = array.copy() if copy else array


class _HostOutput:
    """A PyNeat output tensor stand-in. Without a copy it hands out the runner's own buffer, as Core may."""

    def __init__(self, array: Any) -> None:
        self.array = array

    def to_numpy(self, *, copy: bool) -> Any:
        return self.array.copy() if copy else self.array


class _HostRunner:
    """A PyNeat runner stand-in whose outputs are predict(*input arrays), computed when a result is taken.

    It returns results in push order and holds queued inputs weakly, so it fails if the caller frees an input
    before its result or pushes beyond its queue depth. Where predict returns no outputs, pull returns none, as
    Core's pull does on a timeout.
    """

    def __init__(self, predict: Callable[..., list[Any]], run_options: Any) -> None:
        self.predict = predict
        self.queue_depth = getattr(run_options, "queue_depth", None)
        self.inputs: list[list[Any]] = []
        self.queued: deque[list[weakref.ref]] = deque()

    def run(self, tensors: list[_HostTensor], timeout_ms: int) -> list[_HostOutput]:
        self.inputs.append([tensor.array for tensor in tensors])
        return self._outputs(tensors)

    def push(self, tensors: list[_HostTensor]) -> bool:
        assert self.queue_depth is None or len(self.queued) < self.queue_depth, "pushed beyond the queue depth"
        self.inputs.append([tensor.array for tensor in tensors])
        self.queued.append([weakref.ref(tensor) for tensor in tensors])
        return True

    def pull(self, timeout_ms: int) -> SimpleNamespace:
        tensors = [ref() for ref in self.queued.popleft()] if self.queued else []
        return SimpleNamespace(tensors=self._outputs(tensors) if tensors else [])

    def close_input(self) -> None:
        pass

    def close(self) -> None:
        pass

    def _outputs(self, tensors: list[_HostTensor | None]) -> list[_HostOutput]:
        assert None not in tensors, "an input was released before its result"
        return [_HostOutput(array) for array in self.predict(*(tensor.array for tensor in tensors))]


@pytest.fixture
def pyneat_runners(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> Callable[[Callable[..., list[Any]]], list[_HostRunner]]:
    """Run predict on the input arrays in place of the device. Return the runners in build order."""
    pyneat = MagicMock(__version__="test")
    pyneat.Tensor.from_numpy.side_effect = _HostTensor
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)

    def running(predict: Callable[..., list[Any]]) -> list[_HostRunner]:
        runners: list[_HostRunner] = []

        def build(tensors: list[_HostTensor], run_options: Any = None) -> _HostRunner:
            runner = _HostRunner(predict, run_options)
            runners.append(runner)
            return runner

        pyneat.Model.return_value.build.side_effect = build
        return runners

    return running


@pytest.fixture
def build_mpk(model_dir: Path, tmp_path: Path) -> Path:
    """An empty archive with a w8a8 build's name, alone in its package folder."""
    path = tmp_path / f"{model_dir.name}_w8a8" / f"{model_dir.name}_w8a8_mpk.tar.gz"
    path.parent.mkdir()
    path.touch()
    return path


# ImageNet-like geometry as (height, width): landscape, portrait, wide, smaller than the crop, and an odd crop margin on
# each axis.
IMAGENET_SHAPES = [(375, 500), (500, 333), (120, 1000), (48, 32), (343, 256), (256, 343)]


@pytest.fixture
def class_logits() -> Callable[[Any], list[Any]]:
    """Predicts 1,000 logits seeded by every input byte, so a wrong or reordered input changes the prediction."""
    import numpy as np

    def predict(image: Any) -> list[Any]:
        seed = int.from_bytes(hashlib.sha256(image.tobytes()).digest()[:8], "little")
        return [np.random.default_rng(seed).standard_normal((1, 1000)).astype(np.float32)]

    return predict


@pytest.fixture
def imagenet_images(tmp_path: Path) -> list[Path]:
    """One JPEG per ImageNet-like shape in tmp_path/imagenet/val2012, in name order."""
    pil_image = pytest.importorskip("PIL.Image")
    import numpy as np

    directory = tmp_path / "imagenet" / "val2012"
    directory.mkdir(parents=True)
    paths = []
    for index, (height, width) in enumerate(IMAGENET_SHAPES):
        rows, columns = np.mgrid[0:height, 0:width]
        pixels = np.stack([rows * 255 // height, columns * 255 // width, (rows * 7 + columns * 13 + index) % 256], -1)
        paths.append(directory / f"{index:02d}.JPEG")
        pil_image.fromarray(pixels.astype(np.uint8)).save(paths[-1], quality=90)

    return paths


@pytest.fixture
def label_imagenet() -> Callable[[Sequence[Path], Sequence[int]], Path]:
    """Writes the val2012 labels file with each image's class index. Returns the dataset directory."""

    def write(images: Sequence[Path], labels: Sequence[int]) -> Path:
        dataset = images[0].parents[1]
        document = {
            "categories": [{"id": index} for index in range(1000)],
            "images": [{"id": index, "file_name": path.name} for index, path in enumerate(images)],
            "annotations": [{"image_id": index, "category_id": label} for index, label in enumerate(labels)],
        }
        (dataset / "annotations").mkdir()
        (dataset / "annotations" / "labels_val2012.json").write_text(json.dumps(document), encoding="utf-8")

        return dataset

    return write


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
def write_mpk() -> Callable[..., Path]:
    """Writes an MPK archive at the path: the manifest JSON, and each named member empty."""

    def write(
        path: Path,
        manifest: dict[str, Any],
        members: Sequence[str] = ("model.elf",),
        *,
        manifest_name: str = "model_mpk.json",
    ) -> Path:
        with tarfile.open(path, "w:gz") as archive:
            for name, data in [(manifest_name, json.dumps(manifest).encode()), *((name, b"") for name in members)]:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return path

    return write


@pytest.fixture
def numbered_coco(tmp_path: Path) -> Path:
    """Writes a COCO image archive of lossless 6x4 WebP images: numbers 0 to 20 in cal2017, 21 to 24 in val2017.
    Each image is (number, 0, 255) in OpenCV's BGR order, so its blue value names it."""
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    archive = tmp_path / "coco.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        for split, numbers in (("cal2017", range(21)), ("val2017", range(21, 25))):
            for number in numbers:
                image = np.full((4, 6, 3), (number, 0, 255), np.uint8)
                content = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes()
                info = tarfile.TarInfo(f"mini/{split}/{number:012d}.webp")
                info.size = len(content)
                stream.addfile(info, io.BytesIO(content))
    return archive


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


@pytest.fixture
def png() -> Callable[..., bytes]:
    """Make the PNG bytes of a solid RGB image: png(width, height), red unless given a colour."""
    # Pillow is imported here, as the DevKit test environment lacks it.
    from PIL import Image

    def make(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
        stream = io.BytesIO()
        Image.new("RGB", (width, height), colour).save(stream, format="PNG")
        return stream.getvalue()

    return make


@pytest.fixture
def write_archive() -> Callable[[Path, dict[str, bytes]], Path]:
    """Write a .tar.gz at a path holding each named file's bytes, and return the path."""

    def write(path: Path, files: dict[str, bytes]) -> Path:
        with tarfile.open(path, "w:gz") as archive:
            for name, content in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
        return path

    return write


@pytest.fixture
def yunet_empty_maps() -> Callable[[ModuleType], dict[str, np.ndarray]]:
    """YuNet head maps with no face anywhere, zero scores and zero offsets, shaped by a loaded accuracy.py."""

    def make(accuracy: ModuleType) -> dict[str, np.ndarray]:
        return {
            name: np.zeros(
                (accuracy.GRIDS[int(name.split("_")[1])] ** 2, accuracy.HEADS[name.split("_")[0]]), np.float32
            )
            for name in accuracy.OUTPUTS
        }

    return make


@pytest.fixture
def wider_face_truth() -> list:
    """Two WIDER FACE images: three faces the hard subset scores (one also easy), and one image without faces."""
    faces = np.array([[10, 10, 40, 40], [100, 100, 20, 20], [200, 50, 30, 30]], float)
    keep = {"easy": np.array([1]), "medium": np.array([1, 2]), "hard": np.array([1, 2, 3])}
    empty = {setting: np.zeros(0, int) for setting in ("easy", "medium", "hard")}
    return [("0--Parade", "a", faces, keep), ("0--Parade", "b", np.zeros((0, 4)), empty)]


@pytest.fixture
def yunet_like() -> Callable[..., Path]:
    """Save a small graph with YuNet's input and head tails: yunet_like(path, heads, strides, broken=None).

    Each head is Conv, Transpose(0, 2, 3, 1), Reshape, then Sigmoid on scores; the `broken` head transposes
    channels first.
    """
    # onnx is imported here, as the DevKit test environment lacks it.
    import onnx
    from onnx import helper, numpy_helper

    def save(path: Path, heads: dict[str, int], strides: tuple[int, ...], broken: str | None = None) -> Path:
        rng = np.random.RandomState(0)
        nodes, initializers, outputs = [], [], []
        for head, channels in heads.items():
            for stride in strides:
                name, side = f"{head}_{stride}", 640 // stride
                initializers.append(
                    numpy_helper.from_array(
                        rng.normal(0, 0.01, (channels, 3, stride, stride)).astype(np.float32), f"{name}_w"
                    )
                )
                initializers.append(numpy_helper.from_array(np.array([1, -1, channels], np.int64), f"{name}_shape"))
                nodes.append(
                    helper.make_node(
                        "Conv",
                        ["input", f"{name}_w"],
                        [f"{name}_conv"],
                        strides=[stride, stride],
                        kernel_shape=[stride, stride],
                    )
                )
                perm = [0, 3, 2, 1] if name == broken else [0, 2, 3, 1]
                nodes.append(helper.make_node("Transpose", [f"{name}_conv"], [f"{name}_t"], perm=perm))
                scored = head in ("cls", "obj")
                nodes.append(
                    helper.make_node("Reshape", [f"{name}_t", f"{name}_shape"], [f"{name}_r" if scored else name])
                )
                if scored:
                    nodes.append(helper.make_node("Sigmoid", [f"{name}_r"], [name]))
                outputs.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, side * side, channels]))
        graph = helper.make_graph(
            nodes,
            "yunet_like",
            [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
            outputs,
            initializers,
        )
        opset = [helper.make_opsetid("", onnx_opset_version())]
        onnx.save(helper.make_model(graph, opset_imports=opset, ir_version=10), path)
        return path

    return save


@pytest.fixture
def yunet_mpk_manifest() -> Callable[[ModuleType], dict]:
    """The model_mpk.json of a valid YuNet MPK, from a loaded compile.py: EV74, one MLA segment, EV74 pass-through."""

    def make(recipe: ModuleType) -> dict:
        (input_size,) = recipe.INPUT_BYTES.values()
        return {
            "input_nodes": [{"name": recipe.INPUT, "size": input_size}],
            "plugins": [
                {"sequence": 1, "processor": "EV74"},
                {"sequence": 2, "processor": "MLA"},
                {
                    "sequence": 3,
                    "processor": "EV74",
                    "config_params": {"kernel": "pass_through"},
                    "output_nodes": [{"size": size} for size in recipe.OUTPUT_BYTES],
                },
            ],
        }

    return make
