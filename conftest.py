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
import sys
import tarfile
from collections.abc import Callable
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
def speech_measurement_clock(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> _Clock:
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
                nodes.append(helper.make_node("Conv", ["input", f"{name}_w"], [f"{name}_conv"],
                                              strides=[stride, stride], kernel_shape=[stride, stride]))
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
            nodes, "yunet_like", [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
            outputs, initializers,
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
                {"sequence": 3, "processor": "EV74", "config_params": {"kernel": "pass_through"},
                 "output_nodes": [{"size": size} for size in recipe.OUTPUT_BYTES]},
            ],
        }

    return make
