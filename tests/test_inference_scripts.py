"""Contract tests for models/<id>/scripts/inference.py and inference fingerprints."""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import inspect
import shlex
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from model_registry.conversion import local_imports
from model_registry.errors import ValidationError
from model_registry.fingerprints import (
    INFERENCE_SCRIPT,
    NON_COMPILE_SCRIPTS,
    benchmark_fingerprint,
    compile_fingerprint,
)
from model_registry.inference_commands import MATCHERS, inference_command
from model_registry.model import compile_invocations_for, load_model, load_models

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_TOP_LEVEL_IMPORTS = sys.stdlib_module_names | {"numpy", "pyneat"}
FORBIDDEN_ANYWHERE_IMPORTS = {
    "tools",
    "models",
    "model_report",
    "model_registry",
    "model_inputs",
    "model_utils",
    "utils",
    "afe",
    "sima_utils",
}
INFERENCE_SCRIPTS = sorted(ROOT.glob("models/*/scripts/inference.py"))


def class_name_for(model_id: str) -> str:
    """Derive the inference class name from a model ID.

    Where an underscore sits between two digits it stays as a decimal or numeric separator,
    and that merged group gets a flanking underscore on each side when adjacent to other groups.
    """
    groups: list[str] = []
    for part in model_id.split("_"):
        if not part:
            continue
        if groups and groups[-1][-1].isdigit() and part[0].isdigit():
            groups[-1] = f"{groups[-1]}_{part}"
        else:
            groups.append(part)
    parts: list[str] = []
    for index, group in enumerate(groups):
        chunk = group[:1].upper() + group[1:]
        if "_" in chunk:
            if index > 0 and not parts[-1].endswith("_"):
                parts.append("_")
            parts.append(chunk)
            if index < len(groups) - 1:
                parts.append("_")
        else:
            parts.append(chunk)
    return "".join(parts)


def _imported_modules(nodes: Iterable[ast.AST]) -> set[str]:
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module.partition(".")[0])
            else:
                names.update(alias.name for alias in node.names)
    return names


def _paired_imports(tree: ast.Module, model_id: str) -> set[ast.ImportFrom]:
    """A composed example guards one optional producer import at module level."""
    imports = set()
    for block in tree.body:
        if not isinstance(block, ast.Try):
            continue
        for node in block.body:
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            match node.module.split("."):
                case ["models", producer, "scripts", "inference"] if producer != model_id:
                    assert ROOT / "models" / producer / "scripts" / "inference.py" in INFERENCE_SCRIPTS
                    assert [alias.name for alias in node.names] == [class_name_for(producer)]
                    imports.add(node)
    assert len(imports) <= 1, f"{model_id}: expected at most one paired model"
    return imports


def test_class_name_for_matches_issue_1568_examples_and_is_unique_across_all_models() -> None:
    examples = {
        "yolo26n": "Yolo26n",
        "clip_vit_b_16": "ClipVitB16",
        "rf_detr_seg_nano": "RfDetrSegNano",
        "nemotron_3_5_asr_streaming_0_6b": "Nemotron_3_5_AsrStreaming_0_6b",
        "nemotron_3_5_asr_streaming_0_6b_80ms": "Nemotron_3_5_AsrStreaming_0_6b_80ms",
        "parakeet_tdt_0_6b_v3": "ParakeetTdt_0_6b_V3",
        "qwen3_4b_dflash": "Qwen3_4b_Dflash",
        "llama_3_1_8b_instruct": "Llama_3_1_8b_Instruct",
    }
    for model_id, expected in examples.items():
        assert class_name_for(model_id) == expected

    model_ids = sorted(path.parent.name for path in ROOT.glob("models/*/model.yaml"))
    names = [class_name_for(model_id) for model_id in model_ids]
    assert all(name.isidentifier() for name in names)
    assert len(set(names)) == len(model_ids)


def test_inference_scripts_import_only_standalone_dependencies() -> None:
    assert INFERENCE_SCRIPTS, "No standalone inference scripts found"
    for path in INFERENCE_SCRIPTS:
        model_id = path.parents[1].name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        model = load_model(path.parents[1])
        allowed = ALLOWED_TOP_LEVEL_IMPORTS
        if {"image", "video"}.intersection(model["modalities"]["inputs"]):
            allowed = allowed | {"cv2"}
        extras = {
            "cv2": "opencv-python-headless",
            "PIL": "pillow",
            "onnxruntime": "onnxruntime",
            "scipy": "scipy",
            "tokenizers": "tokenizers",
        }
        imports = _imported_modules(tree.body)
        for module in (imports - allowed) & extras.keys():
            for stage in ("accuracy", "performance"):
                if path.with_name(f"{stage}.py").is_file():
                    requirements = path.with_name(f"requirements-{stage}.txt")
                    assert f"{extras[module]}==" in requirements.read_text().lower(), (requirements, module)
            allowed = allowed | {module}
        disallowed_top = sorted(imports - allowed)
        assert not disallowed_top, f"{path}: unexpected top-level imports {disallowed_top}"

        siblings = {file.stem for file in path.parent.glob("*.py")}
        assert not any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree)), path
        paired = _paired_imports(tree, model_id)
        forbidden = sorted(
            _imported_modules(node for node in ast.walk(tree) if node not in paired)
            & (FORBIDDEN_ANYWHERE_IMPORTS | siblings)
        )
        assert not forbidden, f"{path}: must not import {forbidden}"


def test_stage_imports_restore_siblings_on_failure(tmp_path, monkeypatch, isolated_script_dir):
    previous = ModuleType("inference")
    monkeypatch.setitem(sys.modules, "inference", previous)
    monkeypatch.delitem(sys.modules, "performance", raising=False)
    (tmp_path / "inference.py").write_text("class Detector: pass\n", encoding="utf-8")
    (tmp_path / "performance.py").write_text("from inference import Detector\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="stage failed"), isolated_script_dir(tmp_path):
        stage = importlib.import_module("performance")
        assert stage.Detector is importlib.import_module("inference").Detector
        raise RuntimeError("stage failed")
    assert sys.modules["inference"] is previous
    assert "performance" not in sys.modules


def test_same_named_inference_modules_stay_isolated_between_model_loads(tmp_path, monkeypatch, isolated_script_dir):
    monkeypatch.delitem(sys.modules, "inference", raising=False)
    for model_id in ("first", "second"):
        scripts = tmp_path / model_id / "scripts"
        scripts.mkdir(parents=True)
        (scripts / "inference.py").write_text(f"MODEL_ID = {model_id!r}\n", encoding="utf-8")
        with isolated_script_dir(scripts):
            assert importlib.import_module("inference").MODEL_ID == model_id
    assert "inference" not in sys.modules


def _load_standalone_module(source: Path, tmp_path: Path, name: str) -> ModuleType:
    copied = tmp_path / "inference.py"
    copied.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, copied)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _replace_device_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    profiles = SimpleNamespace(MagicLeapDemoV1="MagicLeapDemoV1", LightGlueV1="LightGlueV1")
    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(SuperPointProfile=profiles))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=object))


@pytest.mark.parametrize("model_id", [path.parents[1].name for path in INFERENCE_SCRIPTS])
def test_customer_interface_from_repository_root(model_id, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT))
    _replace_device_modules(monkeypatch)
    module_name = f"models.{model_id}.scripts.inference"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    script = importlib.import_module(module_name)
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    # The same script must also load standalone from an extracted copy without the repository tree.
    standalone = _load_standalone_module(
        ROOT / "models" / model_id / "scripts" / "inference.py",
        tmp_path,
        f"_standalone_inference_{model_id}",
    )
    model = getattr(standalone, class_name_for(model_id))
    assert getattr(script, class_name_for(model_id)).__name__ == model.__name__
    assert callable(standalone.main)
    for method in (model.infer, model.close, model.__enter__, model.__exit__):
        assert callable(method)
    # A caller can open an extracted package without any other configuration, and an empty folder fails cleanly.
    constructor = inspect.signature(model)
    constructor.bind(Path("package"))
    constructor.bind(model_package_dir=Path("package"))
    empty_package = tmp_path / "empty_package"
    empty_package.mkdir()
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        model(empty_package)

    with pytest.raises(SystemExit) as result:
        standalone.main(["--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert "--model-package-dir" in help_text
    assert any(flag in help_text for flag in ("--input", "--audio", "--text"))
    assert not any(flag in help_text for flag in ("--top-k", "--score-threshold", "--queue-depth", "--async"))

    with pytest.raises(SystemExit) as missing_args:
        standalone.main([])
    assert missing_args.value.code != 0
    capsys.readouterr()


@pytest.mark.parametrize(
    "model_id", [path.parents[1].name for path in INFERENCE_SCRIPTS if path.parents[1].name not in MATCHERS]
)
def test_inference_command_is_accepted_by_the_script(model_id: str, tmp_path: Path, monkeypatch) -> None:
    source = ROOT / "models" / model_id / INFERENCE_SCRIPT
    command = inference_command(model_id, source)["command"]
    _replace_device_modules(monkeypatch)
    script = _load_standalone_module(source, tmp_path, f"_command_inference_{model_id}")

    class Accepted(Exception):
        pass

    parse_args = argparse.ArgumentParser.parse_args

    def stop_after_parsing(parser: argparse.ArgumentParser, argv: list[str]) -> None:
        parse_args(parser, argv)
        raise Accepted

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parsing)
    # The command starts with the Python and the script. argparse rejects arguments with SystemExit.
    with pytest.raises(Accepted):
        script.main(shlex.split(command)[2:])


@pytest.mark.parametrize(
    ("model_id", "example"),
    [
        ("yolo26n", "--input frame.jpg"),
        ("raft_stereo_realtime", "--input left.png right.png --output disparity.npy"),
        ("clip_vit_b_16", """--input frame.jpg --prompts '["person", "dog"]'"""),
        ("edgetam", "--input video.mp4 --click 350 250"),
        ("cohere_transcribe_2_0_nano", "--audio speech.wav"),
        ("supertonic_3", '--text "Hello" --output output.wav'),
    ],
)
def test_inference_command_gives_each_required_argument_its_example(model_id: str, example: str) -> None:
    command = inference_command(model_id, ROOT / "models" / model_id / INFERENCE_SCRIPT)["command"]
    assert command == f"~/pyneat/bin/python inference.py --model-package-dir {model_id} {example}"


INFERENCE_CLI = """\
parser.add_argument("--model-package-dir", required=True, help="package")
parser.add_argument("--input", required=True, help="image")
"""


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"--input"', '"--mask"', "--mask is not in EXAMPLES"),
        ("--model-package-dir", "--output", "--output needs"),
        ('parser.add_argument("--model-package-dir", required=True, help="package")\n', "", "--model-package-dir and"),
        ('"--input"', '"--prompts"', "one of --input"),
        (', help="image"', "", "--input needs a help text"),
        ('help="image"', 'help="images", nargs=3', "--input needs"),
    ],
)
def test_inference_command_rejects_a_script_it_cannot_run(old: str, new: str, message: str, tmp_path: Path) -> None:
    script = tmp_path / "inference.py"
    script.write_text(INFERENCE_CLI, encoding="utf-8")
    assert inference_command("detector", script)["arguments"] == [
        {"name": "--input", "example": "frame.jpg", "help": "image"}
    ]

    script.write_text(INFERENCE_CLI.replace(old, new), encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        inference_command("detector", script)


def test_inference_command_tells_whether_the_script_imports_opencv(tmp_path: Path) -> None:
    script = tmp_path / "inference.py"
    script.write_text(INFERENCE_CLI, encoding="utf-8")
    assert inference_command("detector", script)["opencv"] is False

    script.write_text("import cv2\n" + INFERENCE_CLI, encoding="utf-8")
    assert inference_command("detector", script)["opencv"] is True


@pytest.mark.parametrize(
    "model_dir",
    [
        path.parents[1]
        for path in sorted(ROOT.glob("models/*/scripts/accuracy.py"))
        if load_model(path.parents[1])["components"][0]["interface"]["format"] == "onnx"
    ],
    ids=lambda p: p.name,
)
def test_accuracy_and_baseline_import_without_pyneat(model_dir, load_script, monkeypatch):
    for module in ("pyneat", "afe", "sima_utils"):
        monkeypatch.setitem(sys.modules, module, None)
    load_script("accuracy")
    load_script("baseline_accuracy")


def test_only_inference_examples_may_import_another_model() -> None:
    for scripts in sorted(ROOT.glob("models/*/scripts")):
        for path in scripts.rglob("*.py"):
            relative = path.relative_to(scripts.parent).as_posix()
            if relative == INFERENCE_SCRIPT:
                continue
            tree = ast.parse(path.read_bytes(), filename=str(path))
            modules = _imported_modules(ast.walk(tree))
            assert "models" not in modules, f"{path}: only a composed CLI can import another model"

            # A compile or conversion input reaching inference.py would escape its fingerprint.
            if relative not in NON_COMPILE_SCRIPTS or path.name == "convert.py":
                files, names = local_imports(scripts, path)
                assert "inference" not in names and scripts / "inference.py" not in files, path


def test_inference_script_changes_only_benchmarks_that_import_it(tmp_path: Path) -> None:
    """Editing inference.py leaves compile_fingerprint unchanged, changes benchmark_fingerprint when imported,
    and leaves benchmark_fingerprint unchanged when not imported."""
    assert INFERENCE_SCRIPT in NON_COMPILE_SCRIPTS
    fixture = ROOT / "tests/fixtures/fixture_model"
    model_dir = tmp_path / "models/fixture_model"
    model_dir.parent.mkdir(parents=True)
    shutil.copytree(ROOT / "tools", tmp_path / "tools")
    shared_dirs = ("deps", "schemas", "datasets", "scripts", ".github")
    for name in shared_dirs:
        (tmp_path / name).symlink_to(ROOT / name)

    shutil.copytree(fixture, model_dir)
    manifest = model_dir / "model.yaml"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\nperformance: {}\n", encoding="utf-8")
    tests_yaml = model_dir / "tests/tests.yaml"
    tests_yaml.write_text(
        tests_yaml.read_text(encoding="utf-8")
        + "\nperformance:\n  run_tests: false\n  skip_reason: fixture fingerprint test\n",
        encoding="utf-8",
    )
    models = load_models(tmp_path)
    model = models["fixture_model"]
    profile = model["build_profiles"][0]
    invocation = compile_invocations_for(profile)[0]
    builds = {c["id"]: {"run_id": f"run-{c['id']}", "artifact_sha256": "a" * 64} for c in model["components"]}

    def current_compile() -> str:
        return compile_fingerprint(tmp_path, "fixture_model", profile["id"], invocation["id"], "test-compiler")

    before_compile = current_compile()
    before_perf = benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance")

    # Adding an unimported inference.py changes neither compile nor benchmark fingerprints.
    inference_file = model_dir / "scripts/inference.py"
    inference_file.write_text("VALUE = 1\n", encoding="utf-8")
    assert current_compile() == before_compile
    assert benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance") == before_perf

    # Importing inference in performance.py hashes inference.py into performance without touching compile.
    perf_file = model_dir / "scripts/performance.py"
    perf_file.write_text("from inference import VALUE\n" + perf_file.read_text(encoding="utf-8"), encoding="utf-8")
    assert current_compile() == before_compile
    imported_perf = benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance")
    assert imported_perf != before_perf

    inference_file.write_text("VALUE = 2\n", encoding="utf-8")
    assert current_compile() == before_compile
    assert benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance") != imported_perf

    # Editing package staging affects only the benchmark scripts that import it.
    package = tmp_path / "tools/model_inputs/package.py"
    previous = benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance")
    package.write_text("# unused\n")
    assert benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance") == previous
    helper = model_dir / "scripts/helper.py"
    helper.write_text("from model_inputs.package import model_package\n")
    perf_file.write_text("from . import helper\n" + perf_file.read_text())
    previous = benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance")
    package.write_text("# updated\n")
    assert benchmark_fingerprint(tmp_path, model, profile["id"], builds, "performance") != previous
