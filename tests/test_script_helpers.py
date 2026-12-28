"""scripts/ holds only documented files, and local script helpers stay with their stage
(agents/skills/models-write-scripts/references/helpers.md).

An ONNX model's scripts/utils/ holds an inert __init__.py and the stage helpers. A stage script may reach,
directly or through the siblings and helpers it imports, only its own stage's helper, so a helper edit reruns
only that stage and a benchmark never loads compiler code through calibration.py. The exception is
surgery_helpers.py, which conversion, compilation and the baseline reach through surgery.py. The shared
tools/model_utils/__init__.py is inert too, because no stage fingerprint hashes it.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
from model_registry.conversion import STAGE_HELPERS, SURGERY_HELPER, local_imports
from model_registry.model import load_model

ROOT = Path(__file__).resolve().parents[1]
# The helpers each stage script may reach. Those that import surgery.py also reach its helper, which never runs on a
# DevKit.
ALLOWED_HELPERS = {
    "convert.py": {"utils/convert_helpers.py", SURGERY_HELPER},
    "surgery.py": {SURGERY_HELPER},
    "compile.py": {"utils/compile_helpers.py", SURGERY_HELPER},
    "quantize.py": {"utils/compile_helpers.py", SURGERY_HELPER},
    "calibration.py": {"utils/compile_helpers.py", SURGERY_HELPER},
    "accuracy.py": {"utils/accuracy_helpers.py"},
    # The baseline imports the steps of accuracy.py.
    "baseline_accuracy.py": {"utils/accuracy_helpers.py", SURGERY_HELPER},
    "performance.py": {"utils/performance_helpers.py"},
    "inference.py": set(),
}


# Older models that hold a file docs/adding-a-model.md does not list. Never add an entry: move the code instead.
UNDOCUMENTED_SCRIPTS = {
    "clip_vit_b_16": {"text_probe.npz"},
    "depth_anything_3_small_1view_280x504": {"preprocess.py"},
    "depth_anything_3_small_1view_378x504": {"preprocess.py"},
    "lightstereo_l": {"scene_flow.py"},
    "lightstereo_m": {"scene_flow.py"},
    "lightstereo_s": {"scene_flow.py"},
    "raft_stereo_realtime": {"scene_flow.py"},
    "siglip2_vit_b_16": {"text_encoder_check.npz"},
    "superpoint": {"keypoints.py"},
    "superpoint_open": {"keypoints.py"},
    "supertonic_3": {
        "graph_tools.py",
        "runtime_inputs.py",
        "vector_contract.py",
        "vector_transforms.py",
        "vocoder_surgery.py",
    },
    "yolo_world_l": {"clip.py", "detector.py"},
    "yolo_world_m": {"clip.py", "detector.py"},
    "yolo_world_s": {"clip.py", "detector.py"},
}


def documented_scripts() -> set[str]:
    """The files the model folder listing in docs/adding-a-model.md allows under scripts/, relative to it."""
    guide = (ROOT / "docs/adding-a-model.md").read_text(encoding="utf-8")
    listing = guide.split("\n  scripts/\n", 1)[1].split("\n  tests/", 1)[0]
    scripts, helpers = listing.split("\n    utils/", 1)
    names = set(re.findall(r"^ {4}([\w-]+\.\w+)", scripts, re.MULTILINE))
    return names | {f"utils/{name}" for name in re.findall(r"^ {6}(\w+\.py)", helpers, re.MULTILINE)}


def undocumented_scripts(models: Path) -> dict[str, set[str]]:
    """Each model's files under scripts/ that the documentation does not list."""
    allowed = documented_scripts()
    found = {}
    for scripts in sorted(models.glob("*/scripts")):
        files = {
            path.relative_to(scripts).as_posix()
            for path in scripts.rglob("*")
            if (path.is_file() or path.is_symlink()) and "__pycache__" not in path.parts and path.name != ".DS_Store"
        }
        # config.py holds the settings of a LLiMa recipe that has no compile.py.
        settings_only = "compile.sh" in files and "compile.py" not in files
        extra = files - (allowed if settings_only else allowed - {"config.py"})
        if extra:
            found[scripts.parent.name] = extra
    return found


def test_scripts_hold_only_documented_files() -> None:
    assert undocumented_scripts(ROOT / "models") == UNDOCUMENTED_SCRIPTS


@pytest.mark.parametrize("name", ["people.py", "config.py", "utils/shared_helpers.py", "data/names.json"])
def test_an_undocumented_script_is_reported(tmp_path: Path, name: str) -> None:
    write_scripts(tmp_path / "detector", {**HELPER_FILES, "compile.py": "", "requirements-convert.txt": "", name: ""})

    assert undocumented_scripts(tmp_path) == {"detector": {name}}


def test_a_linked_folder_and_a_second_llima_module_are_reported(tmp_path: Path) -> None:
    write_scripts(tmp_path / "models/llm", {"compile.sh": "", "config.py": ""})
    write_scripts(tmp_path / "models/speech", {"compile.sh": "", "compile.py": "", "config.py": ""})
    write_scripts(tmp_path / "models/linked", {"compile.py": ""})
    (tmp_path / "models/linked/scripts/lib").symlink_to(tmp_path)

    assert undocumented_scripts(tmp_path / "models") == {"linked": {"lib"}, "speech": {"config.py"}}


def holds_only_a_docstring(path: Path) -> bool:
    """Whether a package initializer is inert: empty or one docstring, so importing it runs nothing."""
    module = ast.parse(path.read_bytes())
    return len(module.body) == (0 if ast.get_docstring(module) is None else 1)


def helper_violations(model_dir: Path) -> list[str]:
    """Each way the model's scripts/utils/ breaks the stage ownership of local helpers."""
    scripts = model_dir / "scripts"
    files = [
        path.relative_to(scripts).as_posix()
        for path in sorted((scripts / "utils").rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    ]
    # A utils/ that holds only a bytecode cache is no helper package.
    if not files:
        return []
    violations = [
        f"{relative}: not utils/__init__.py or a stage helper"
        for relative in files
        if relative not in {"utils/__init__.py", *STAGE_HELPERS}
    ]
    if "utils/__init__.py" not in files:
        violations.append("utils/__init__.py: missing")
    elif not holds_only_a_docstring(scripts / "utils/__init__.py"):
        violations.append("utils/__init__.py: holds code besides its docstring")
    for name, allowed in ALLOWED_HELPERS.items():
        if (scripts / name).is_file():
            files, _ = local_imports(scripts, scripts / name)
            reached = {path.relative_to(scripts).as_posix() for path in files} & STAGE_HELPERS
            violations += [f"{name}: reaches {helper}" for helper in sorted(reached - allowed)]
    return violations


def test_onnx_models_keep_each_helper_with_its_stage() -> None:
    violations = [
        f"{path.parent.name}/scripts/{issue}"
        for path in sorted(ROOT.glob("models/*/model.yaml"))
        if load_model(path.parent)["components"][0]["interface"]["format"] == "onnx"
        for issue in helper_violations(path.parent)
    ]
    assert not violations, "\n".join(violations)


def write_scripts(model_dir: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = model_dir / "scripts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return model_dir


HELPER_FILES = {
    "utils/__init__.py": '"""Helpers, one file per stage."""\n',
    **{helper: "def run():\n    pass\n" for helper in STAGE_HELPERS},
}


def test_each_stage_may_reach_its_own_helper(tmp_path: Path) -> None:
    model_dir = write_scripts(
        tmp_path / "models/detector",
        {
            **HELPER_FILES,
            "convert.py": "from surgery import prepare_model\nfrom utils.convert_helpers import run\n",
            "surgery.py": "from utils.surgery_helpers import run\n",
            "calibration.py": "def decode_image():\n    pass\n",
            "quantize.py": "import utils.compile_helpers\n",
            "compile.py": "from calibration import decode_image\nfrom surgery import prepare_model\nimport quantize\n",
            "accuracy.py": "from calibration import decode_image\nfrom utils import accuracy_helpers\n",
            "baseline_accuracy.py": "from accuracy import decode_image\nimport surgery\n",
            "performance.py": "from models.detector.scripts.utils.performance_helpers import run\nimport inference\n",
            "inference.py": "import numpy\n",
        },
    )
    assert helper_violations(model_dir) == []

    (model_dir / "scripts/calibration.py").write_text("from utils.compile_helpers import run\n", encoding="utf-8")
    assert helper_violations(model_dir) == [
        "accuracy.py: reaches utils/compile_helpers.py",
        "baseline_accuracy.py: reaches utils/compile_helpers.py",
    ]


@pytest.mark.parametrize(
    ("files", "violations"),
    [
        pytest.param(
            {"accuracy.py": "from utils.compile_helpers import decode_image\n"},
            ["accuracy.py: reaches utils/compile_helpers.py"],
            id="from-utils-module",
        ),
        pytest.param(
            {"accuracy.py": "from utils import performance_helpers\n"},
            ["accuracy.py: reaches utils/performance_helpers.py"],
            id="from-utils-import",
        ),
        pytest.param(
            {"performance.py": "import utils.accuracy_helpers as helpers\n"},
            ["performance.py: reaches utils/accuracy_helpers.py"],
            id="import-utils-submodule",
        ),
        pytest.param(
            {"inference.py": "from models.detector.scripts.utils.performance_helpers import run\n"},
            ["inference.py: reaches utils/performance_helpers.py"],
            id="package-path",
        ),
        pytest.param(
            {"compile.py": "from surgery import prepare_model\n", "surgery.py": "from utils import convert_helpers\n"},
            ["surgery.py: reaches utils/convert_helpers.py", "compile.py: reaches utils/convert_helpers.py"],
            id="compile-through-surgery",
        ),
        pytest.param(
            {"accuracy.py": "import surgery\n", "surgery.py": "from utils import surgery_helpers\n"},
            ["accuracy.py: reaches utils/surgery_helpers.py"],
            id="benchmark-through-surgery",
        ),
        pytest.param(
            {
                "performance.py": "def measure():\n    from preprocess import resize\n",
                "preprocess.py": "from calibration import decode_image\n",
                "calibration.py": "import utils.compile_helpers\n",
            },
            ["performance.py: reaches utils/compile_helpers.py"],
            id="benchmark-through-calibration",
        ),
        pytest.param(
            {
                "accuracy.py": "import utils.accuracy_helpers\n",
                "utils/accuracy_helpers.py": "from . import compile_helpers\n",
            },
            ["accuracy.py: reaches utils/compile_helpers.py"],
            id="helper-imports-another-stage-helper",
        ),
        pytest.param(
            {
                "performance.py": "def measure():\n    from accuracy import decode\n",
                "accuracy.py": "from utils import accuracy_helpers\n",
            },
            ["performance.py: reaches utils/accuracy_helpers.py"],
            id="benchmark-through-another-stage-script",
        ),
        pytest.param(
            {
                "performance.py": "from utils import performance_helpers\n",
                "utils/performance_helpers.py": "def load():\n    from calibration import decode_image\n",
                "calibration.py": "from utils import compile_helpers\n",
            },
            ["performance.py: reaches utils/compile_helpers.py"],
            id="helper-through-calibration",
        ),
        pytest.param(
            {"utils/__init__.py": '"""Helpers."""\nfrom .compile_helpers import run\n'},
            ["utils/__init__.py: holds code besides its docstring"],
            id="init-with-code",
        ),
        pytest.param(
            {"utils/shared_helpers.py": "", "utils/accuracy/__init__.py": ""},
            [
                "utils/accuracy/__init__.py: not utils/__init__.py or a stage helper",
                "utils/shared_helpers.py: not utils/__init__.py or a stage helper",
            ],
            id="unknown-helper",
        ),
    ],
)
def test_wrong_stage_helper_is_reported(tmp_path: Path, files: dict[str, str], violations: list[str]) -> None:
    model_dir = write_scripts(tmp_path / "models/detector", {**HELPER_FILES, **files})
    assert helper_violations(model_dir) == violations


@pytest.mark.parametrize(
    ("files", "violations"),
    [
        pytest.param({"utils/accuracy_helpers.py": ""}, ["utils/__init__.py: missing"], id="helpers-without-init"),
        pytest.param({"utils/__pycache__/accuracy_helpers.cpython-310.pyc": ""}, [], id="cache-only"),
    ],
)
def test_utils_package_needs_its_initializer(tmp_path: Path, files: dict[str, str], violations: list[str]) -> None:
    assert helper_violations(write_scripts(tmp_path / "models/detector", files)) == violations


def test_model_utils_initializer_holds_only_its_docstring() -> None:
    # No stage fingerprint hashes tools/model_utils/__init__.py, so code in it could change a build unnoticed.
    assert holds_only_a_docstring(ROOT / "tools" / "model_utils" / "__init__.py")


def test_model_inputs_initializer_holds_only_its_docstring() -> None:
    # No stage fingerprint hashes tools/model_inputs/__init__.py, and calibration imports it where OpenCV may be absent.
    assert holds_only_a_docstring(ROOT / "tools" / "model_inputs" / "__init__.py")


def test_scripts_import_their_own_utils_submodules(tmp_path: Path, monkeypatch, isolated_script_dir) -> None:
    names = ("accuracy", "postprocess", "utils", "utils.accuracy_helpers")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    for model_id in ("first", "second"):
        write_scripts(
            tmp_path / model_id,
            {
                "utils/__init__.py": "",
                "utils/accuracy_helpers.py": f"DECODER = {model_id!r}\n",
                "postprocess.py": "import utils.accuracy_helpers\n\nDECODER = utils.accuracy_helpers.DECODER\n",
                "accuracy.py": "from postprocess import DECODER\nfrom utils import accuracy_helpers\n",
            },
        )
        with isolated_script_dir(tmp_path / model_id / "scripts"):
            accuracy = importlib.import_module("accuracy")
            assert accuracy.DECODER == accuracy.accuracy_helpers.DECODER == model_id
    assert not set(names) & set(sys.modules)


def test_isolated_utils_are_restored_after_a_failure(tmp_path: Path, monkeypatch, isolated_script_dir) -> None:
    previous = {name: ModuleType(name) for name in ("utils", "utils.compile_helpers")}
    for name, module in previous.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("performance", "utils.performance_helpers"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    write_scripts(
        tmp_path,
        {
            "utils/__init__.py": "",
            "utils/compile_helpers.py": "",
            "utils/performance_helpers.py": "from utils import compile_helpers\n",
            "performance.py": "import utils.performance_helpers\n",
        },
    )

    with pytest.raises(RuntimeError, match="stage failed"), isolated_script_dir(tmp_path / "scripts"):
        importlib.import_module("performance")
        assert sys.modules["utils.compile_helpers"] is not previous["utils.compile_helpers"]
        raise RuntimeError("stage failed")
    assert {name: sys.modules[name] for name in previous} == previous
    assert not {"performance", "utils.performance_helpers"} & set(sys.modules)
