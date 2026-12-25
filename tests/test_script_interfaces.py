"""Public entry points shared by ONNX recipes. Review decides which operations each model needs."""

from __future__ import annotations

import argparse
import ast
import functools
import importlib.abc
import importlib.machinery
import re
import runpy
import sys
from collections.abc import Callable, Iterator
from importlib.metadata import packages_distributions
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import tomllib
from model_registry.benchmark_declarations import benchmark_runner
from model_registry.model import conversion_outputs, load_model

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
STAGE_RUNNERS = {
    "convert": "run_model_conversion.sh",
    "compile": "run_model_compilation.sh",
    "baseline_accuracy": "run_reference_accuracy.sh",
    "performance": "run_model_performance.sh",
    "accuracy": "run_model_accuracy.sh",
}
REQUIRED = {
    "convert.py": {"validate_source", "convert", "main"},
    "surgery.py": {"prepare_model"},
    "compile.py": {"compile_model", "main"},
    "inference.py": {"main"},
    "accuracy.py": {"main"},
    "performance.py": {"main"},
    "baseline_accuracy.py": {"main"},
}
ALTERNATIVES = {
    "calibration.py": {"prepare_calibration_data", "preprocess_image", "fidelity_samples"},
    "quantize.py": {"quantization_config", "apply_mixed_precision"},
}
COMPILER_PACKAGES = {"afe", "sima_utils"}
LEAN_CONVERSION_BLOCKED = {"calibration", "PIL", "onnxsim", "onnxruntime"}
COMPILER_METHODS = {"quantize", "compile", "execute"}
NON_COMPILER_COMPILE_OWNERS = {"re", "regex", "torch"}
PYNEAT_GRAPH_CONSTRUCTORS = {"Model", "ModelOptions"}
BENCHMARK_TOPOLOGY_FILES = {
    "performance.py",
    "accuracy.py",
    "utils/performance_helpers.py",
    "utils/accuracy_helpers.py",
}


@functools.cache
def _cached_model(model_dir: Path) -> dict:
    """The model's declaration, parsed once for every test here. Callers only read it."""
    return load_model(model_dir)


def _imported_roots(nodes: list[ast.AST]) -> set[str]:
    roots: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.partition(".")[0])
        elif isinstance(node, ast.Import):
            roots.update(alias.name.partition(".")[0] for alias in node.names)
    return roots


def imports_compiler(tree: ast.Module) -> bool:
    return bool(_imported_roots(list(ast.walk(tree))) & COMPILER_PACKAGES)


def imports_compiler_at_module_level(tree: ast.Module) -> bool:
    return bool(_imported_roots(tree.body) & COMPILER_PACKAGES)


def compiler_method_calls(tree: ast.Module) -> list[str]:
    """Compiler-object method calls (.quantize, .compile, .execute), excluding regex and torch.compile."""
    calls: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        method = node.func.attr
        if method not in COMPILER_METHODS:
            continue
        if (
            method == "compile"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in NON_COMPILER_COMPILE_OWNERS
        ):
            continue
        calls.append(f".{method}()")
    return sorted(set(calls))


def pyneat_graph_calls(tree: ast.Module) -> list[str]:
    """Direct PyNeat graph construction calls via pyneat or imported Model/ModelOptions constructors."""
    pyneat_modules: set[str] = set()
    direct_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pyneat":
                    pyneat_modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module in {"pyneat", "inference"}:
            for alias in node.names:
                if alias.name in PYNEAT_GRAPH_CONSTRUCTORS:
                    direct_names.add(alias.asname or alias.name)
    calls: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in PYNEAT_GRAPH_CONSTRUCTORS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in pyneat_modules
        ):
            calls.append(f".{node.func.attr}()")
        elif isinstance(node.func, ast.Name) and node.func.id in direct_names:
            calls.append(f"{node.func.id}()")
    return sorted(set(calls))


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    left, right = test.left, test.comparators[0]

    def is_dunder_name(expr: ast.expr) -> bool:
        return isinstance(expr, ast.Name) and expr.id == "__name__"

    def is_dunder_main(expr: ast.expr) -> bool:
        return isinstance(expr, ast.Constant) and expr.value == "__main__"

    return (is_dunder_name(left) and is_dunder_main(right)) or (is_dunder_main(left) and is_dunder_name(right))


def interface_violations(scripts_dir: Path) -> list[str]:
    """Each contract violation in an ONNX model's scripts/ directory."""
    violations: list[str] = []
    for script in sorted(scripts_dir.rglob("*.py")):
        if "__pycache__" in script.parts:
            continue
        relative = script.relative_to(scripts_dir).as_posix()
        tree = ast.parse(script.read_bytes(), filename=str(script))

        if relative == "quantize.py":
            if imports_compiler_at_module_level(tree):
                violations.append(f"{relative}: keep compiler imports inside functions or TYPE_CHECKING")
            leaked = sorted(_imported_roots(tree.body) & LEAN_CONVERSION_BLOCKED)
            if leaked:
                violations.append(f"{relative}: defer lean-conversion-unsafe top-level imports {leaked}")
        elif relative != "compile.py":
            if imports_compiler(tree):
                violations.append(f"{relative}: keep compiler imports in compile.py or quantize.py")
            calls = compiler_method_calls(tree)
            if calls:
                violations.append(f"{relative}: keep compiler calls ({', '.join(calls)}) in compile.py or quantize.py")
            if relative == "utils/compile_helpers.py":
                leaked = sorted(_imported_roots(tree.body) & LEAN_CONVERSION_BLOCKED)
                if leaked:
                    violations.append(f"{relative}: defer lean-conversion-unsafe top-level imports {leaked}")

        functions = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        has_guard = any(_is_main_guard(node) for node in tree.body)
        if has_guard and "main" not in functions:
            violations.append(f"{relative}: executable script with __main__ guard must define main()")
        if "main" in functions:
            main_index = max(
                index
                for index, node in enumerate(tree.body)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "main"
            )
            trailing = tree.body[main_index + 1 :]
            if trailing and not (len(trailing) == 1 and _is_main_guard(trailing[0])):
                violations.append(f"{relative}: define main() last, immediately above the __main__ guard")

        names = set(functions)
        if relative in ALTERNATIVES:
            options = ALTERNATIVES[relative]
            if not (names & options):
                violations.append(f"{relative}: needs one of {sorted(options)}")
        elif relative in REQUIRED:
            missing = REQUIRED[relative] - names
            if missing:
                violations.append(f"{relative}: missing {sorted(missing)}")

        all_imported = _imported_roots(list(ast.walk(tree)))
        if relative in {"performance.py", "accuracy.py"} and "inference" not in all_imported:
            violations.append(
                f"{relative}: must import inference so benchmarks reuse the exact same PyNeat graph topology "
                "(see agents/skills/models-write-scripts/)"
            )
        if relative in BENCHMARK_TOPOLOGY_FILES:
            graph_calls = pyneat_graph_calls(tree)
            if graph_calls:
                violations.append(
                    f"{relative}: keep PyNeat graph construction ({', '.join(graph_calls)}) in inference.py so "
                    "benchmarks reuse its graph topology"
                )
        if relative == "convert.py" and (scripts_dir / "surgery.py").is_file() and "surgery" not in all_imported:
            violations.append(
                f"{relative}: must import surgery when surgery.py exists so convert.py stays the conversion entry "
                "point (see agents/skills/models-write-scripts/)"
            )
    return violations


def test_onnx_script_entry_points() -> None:
    violations: list[str] = []
    for manifest in sorted(MODELS.glob("*/model.yaml")):
        model = _cached_model(manifest.parent)
        if model["components"][0]["interface"]["format"] != "onnx":
            continue
        if "accuracy" in model:
            baseline = manifest.parent / "scripts" / "baseline_accuracy.py"
            assert baseline.is_file(), f"{manifest.parent.name} declares accuracy and needs {baseline}"
        violations.extend(
            f"{manifest.parent.name}/scripts/{issue}" for issue in interface_violations(manifest.parent / "scripts")
        )
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize(
    ("files", "expected_fragment"),
    [
        pytest.param({"compile.py": "def main():\n    pass\n"}, "missing ['compile_model']", id="missing-entry-point"),
        pytest.param({"calibration.py": "def helper():\n    pass\n"}, "needs one of", id="missing-alternative"),
        pytest.param(
            {"accuracy.py": "def main():\n    pass\n\ndef helper():\n    pass\n"},
            "define main() last",
            id="function-after-main",
        ),
        pytest.param(
            {
                "accuracy.py": (
                    'def main():\n    pass\n\nclass Helper:\n    pass\n\nif __name__ == "__main__":\n    main()\n'
                )
            },
            "define main() last",
            id="class-after-main-before-guard",
        ),
        pytest.param(
            {"inference.py": 'if __name__ == "__main__":\n    print("hi")\n'},
            "must define main()",
            id="guard-without-main",
        ),
        pytest.param(
            {"calibration.py": "def preprocess_image():\n    from sima_utils.data import DataGenerator\n"},
            "keep compiler imports",
            id="sima-utils-in-calibration",
        ),
        pytest.param(
            {"surgery.py": "import afe\n\ndef prepare_model():\n    pass\n"},
            "keep compiler imports",
            id="afe-in-surgery",
        ),
        pytest.param(
            {"utils/compile_helpers.py": "def run():\n    from afe.apis.model import Model\n"},
            "keep compiler imports",
            id="afe-in-compile-helper",
        ),
        pytest.param(
            {"utils/compile.py": "import afe\n"},
            "keep compiler imports",
            id="nested-compile-filename-not-exempt",
        ),
        pytest.param(
            {
                "quantize.py": (
                    "from afe.core.configs import QuantizationConfigs\n\ndef quantization_config():\n    pass\n"
                )
            },
            "inside functions or TYPE_CHECKING",
            id="top-level-afe-in-quantize",
        ),
        pytest.param(
            {"utils/compile_helpers.py": "def run(net, data):\n    return net.execute(data)\n"},
            "keep compiler calls (.execute())",
            id="compiler-execute-in-helper",
        ),
        pytest.param(
            {"calibration.py": "def prepare_calibration_data(net):\n    return net.quantize()\n"},
            "keep compiler calls (.quantize())",
            id="compiler-quantize-in-calibration",
        ),
        pytest.param(
            {"surgery.py": "def prepare_model(net):\n    return net.compile()\n"},
            "keep compiler calls (.compile())",
            id="compiler-compile-in-surgery",
        ),
        pytest.param(
            {"performance.py": "def main():\n    pass\n"},
            "must import inference",
            id="performance-missing-inference-import",
        ),
        pytest.param(
            {"accuracy.py": "def main():\n    pass\n"},
            "must import inference",
            id="accuracy-missing-inference-import",
        ),
        pytest.param(
            {
                "performance.py": (
                    "import pyneat as pn\nimport inference\n\ndef main():\n    return pn.Model('a.tar.gz')\n"
                )
            },
            "keep PyNeat graph construction (.Model()) in inference.py",
            id="performance-constructs-pyneat-model-alias",
        ),
        pytest.param(
            {
                "accuracy.py": (
                    "from pyneat import ModelOptions\nimport inference\n\ndef main():\n    return ModelOptions()\n"
                )
            },
            "keep PyNeat graph construction (ModelOptions()) in inference.py",
            id="accuracy-constructs-pyneat-options",
        ),
        pytest.param(
            {"accuracy.py": ("from inference import ModelOptions\n\ndef main():\n    return ModelOptions()\n")},
            "keep PyNeat graph construction (ModelOptions()) in inference.py",
            id="accuracy-constructs-reexported-options",
        ),
        pytest.param(
            {"utils/performance_helpers.py": ("import pyneat\n\ndef build():\n    return pyneat.ModelOptions()\n")},
            "keep PyNeat graph construction (.ModelOptions()) in inference.py",
            id="performance-helper-constructs-pyneat-options",
        ),
        pytest.param(
            {"utils/accuracy_helpers.py": ("import pyneat\n\ndef build():\n    return pyneat.Model('a.tar.gz')\n")},
            "keep PyNeat graph construction (.Model()) in inference.py",
            id="accuracy-helper-constructs-pyneat-model",
        ),
        pytest.param(
            {
                "convert.py": "def validate_source():\n    pass\n\ndef convert():\n    pass\n\ndef main():\n    pass\n",
                "surgery.py": "def prepare_model():\n    pass\n",
            },
            "must import surgery",
            id="convert-missing-surgery-import",
        ),
    ],
)
def test_interface_checks_reject_contract_violations(
    tmp_path: Path, files: dict[str, str], expected_fragment: str
) -> None:
    scripts = tmp_path / "scripts"
    for relative, text in files.items():
        path = scripts / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    violations = interface_violations(scripts)
    assert any(expected_fragment in issue for issue in violations), violations


def test_interface_checks_allow_regex_compile_and_deferred_quantize_imports(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    files = {
        "inference.py": (
            'import re\n\nPATTERN = re.compile(r"\\d+")\n\n'
            "def main():\n    pass\n\n"
            'if __name__ == "__main__":\n    main()\n'
        ),
        "quantize.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from afe.core.configs import QuantizationConfigs\n\n"
            "def quantization_config():\n"
            "    from afe.core.configs import QuantizationConfigs\n"
            "    return QuantizationConfigs()\n"
        ),
        "performance.py": (
            "import unrelated\nfrom inference import main as _run\n\n"
            "def main():\n    unrelated.Model()\n    return _run()\n"
        ),
        "accuracy.py": "import inference\n\ndef main():\n    return inference.main()\n",
        "baseline_accuracy.py": "import unrelated\n\ndef main():\n    return unrelated.Model()\n",
        "surgery.py": "def prepare_model():\n    pass\n",
        "convert.py": (
            "from surgery import prepare_model\n\n"
            "def validate_source():\n    pass\n\n"
            "def convert():\n    return prepare_model()\n\n"
            "def main():\n    pass\n"
        ),
    }
    for relative, text in files.items():
        path = scripts / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    assert interface_violations(scripts) == []


# Packages a script imports under another name. Add one when a script declares it and the host lacks it.
IMPORT_NAMES = {
    "scikit-image": "skimage",
    "scikit-learn": "sklearn",
    "ultralytics-opencv-headless": "ultralytics",
}


class ArgumentsAccepted(Exception):
    """A script parsed its command line, so the rest of it does not run."""


class StandInPackages(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports a named package as a mock, unless the host has the real one. Its submodules are then real too."""

    def __init__(self, packages: set[str]) -> None:
        self.packages = packages

    def find_spec(self, name, path=None, target=None):
        parent, _, child = name.rpartition(".")
        if name in self.packages or child and isinstance(sys.modules.get(parent), MagicMock):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return MagicMock()

    def exec_module(self, module):
        pass


@pytest.fixture
def stand_in_packages(monkeypatch) -> Iterator[Callable[[set[str]], None]]:
    def install(packages: set[str]) -> None:
        monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, StandInPackages(packages)])

    loaded = set(sys.modules)
    yield install
    for name in set(sys.modules) - loaded:
        # A module that imported a mock must not reach the next test either, nor a package that holds such a module.
        holds_mock = any(
            isinstance(value, MagicMock) for value in (sys.modules[name], *vars(sys.modules[name]).values())
        )
        if holds_mock or name.partition(".")[0] == "models":
            del sys.modules[name]


def model_format(model: dict) -> str:
    return model["components"][0]["interface"]["format"]


def stage_scripts(stage: str) -> list[Path]:
    """The scripts the stage's runner starts. A Hugging Face model compiles through compile.sh instead."""
    scripts = sorted(MODELS.glob(f"*/scripts/{stage}.py"))
    if stage == "compile":
        return [script for script in scripts if model_format(_cached_model(script.parents[1])) == "onnx"]
    return scripts


def declared_packages(requirements: Path) -> set[str]:
    """The import names of the packages a requirements file lists, or none when the model has no such file."""
    lines = requirements.read_text(encoding="utf-8").splitlines() if requirements.is_file() else []
    stripped = [line.strip() for line in lines]
    # A line that starts with a dash is a pip option, such as --extra-index-url or -r.
    entries = [line for line in stripped if line and not line.startswith(("#", "-"))]
    packages = [re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", entry)[0] for entry in entries]
    return {IMPORT_NAMES.get(package, package.replace("-", "_")) for package in packages}


def test_declared_packages_reads_only_requirement_lines(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements-convert.txt"
    requirements.write_text(
        "--extra-index-url https://download.pytorch.org/whl/cpu\n"
        "-r other.txt\n"
        "  --no-binary :all:\n"
        "\n"
        "   \t\n"
        "# a comment\n"
        "  # an indented comment\n"
        "torch==2.8.0\n"
        "  lm-eval[hf]==0.4.13  # a trailing comment\n"
        "depth-anything-3 @ https://example.com/depth.whl\n"
        "scikit-learn>=1.9\n"
        "ultralytics-opencv-headless==8.4.0\n",
        encoding="utf-8",
    )

    assert declared_packages(requirements) == {"torch", "lm_eval", "depth_anything_3", "sklearn", "ultralytics"}
    assert declared_packages(tmp_path / "missing.txt") == set()


def stage_packages(stage: str, scripts: Path, model: dict) -> set[str]:
    """What a script may import in its stage's environment besides the repository's tools."""
    if stage == "convert":
        return declared_packages(scripts / "requirements-convert.txt") | declared_packages(
            scripts / "requirements-convert-nodeps.txt"
        )
    if stage == "compile":
        return COMPILER_PACKAGES
    if stage == "baseline_accuracy":
        # scripts/install_reference_dependencies.sh installs these. The host scores without PyNeat.
        if model_format(model) == "huggingface":
            return declared_packages(ROOT / "tools/model_report/requirements-genai-baseline.txt") | {"lmms_eval"}
        return declared_packages(ROOT / "tools/model_report/requirements-onnx-baseline.txt") | declared_packages(
            scripts / "requirements-accuracy.txt"
        )
    return {"pyneat"} | declared_packages(scripts / f"requirements-{stage}.txt")


def conversion_arguments(model: dict) -> list[str]:
    return ["--conversion", next(iter(model["conversion"])), "--output-dir", "output"]


def compile_invocations(model: dict, model_dir: Path) -> list[list[str]]:
    graphs = conversion_outputs(model_dir) if "conversion" in model else ["model.onnx"]
    calibrated = [
        profile for profile in model["build_profiles"] if any("calibration" in part for part in profile["components"])
    ]
    uncalibrated = [profile for profile in model["build_profiles"] if profile not in calibrated]

    # Exercise both a calibrated profile (with --dataset) and an uncalibrated one (without it) when declared,
    # so a script that mistakenly makes --dataset required fails here rather than in CI.
    invocations = []
    for has_dataset, profiles in ((True, calibrated), (False, uncalibrated)):
        if not profiles:
            continue
        profile = profiles[0]
        arguments = [item for graph in graphs for item in ("--model", graph)]
        arguments += ["--output-dir", "output", "--build-profile", profile["id"]]
        arguments += ["--compile-invocation", profile["compile_invocations"][0]["id"]]
        if has_dataset:
            arguments += ["--dataset", "calibration"]
        if "numerical_fidelity" in model:
            arguments += ["--fidelity-dataset", "fidelity"]
        invocations.append(arguments)
    return invocations


def baseline_invocations(model: dict) -> list[list[str]]:
    arguments = [item for name in model["accuracy"]["datasets"] for item in ("--dataset", f"{name}={name}")]
    if model_format(model) == "onnx":
        arguments += ["--model-dir", "onnx"]
    base = arguments + ["--output", "reference"]
    # The runner validates with --validate-only and scores without it, so both invocations must parse.
    return [base + ["--validate-only"], base]


def benchmark_arguments(stage: str, model: dict, scripts: Path) -> list[str]:
    datasets = model.get("accuracy", {}).get("datasets", {})
    components = [component["id"] for component in model["components"]]
    runner = benchmark_runner(model)
    deployment = model_format(model) == "huggingface"

    arguments = ["--output", "output"]
    if deployment:
        arguments += ["--deployment", "deployment"]
    elif stage == "performance" and len(components) == 1:
        arguments += ["--mpk", "model.tar.gz"]
    else:
        arguments += [item for component in components for item in ("--mpk", f"{component}={component}.tar.gz")]

    if stage == "performance":
        if runner == "mole":
            has_baseline = any("benchmark_baseline" in profile for profile in model["build_profiles"])
            return arguments + (["--baseline", "benchmark-baseline.json"] if has_baseline else [])
        # The script picks its input from the first dataset.
        datasets = dict(list(datasets.items())[:1])
        has_resources = bool(model.get("resources")) and not deployment
    else:
        # A PyNeat script takes one cap for all its datasets, and a text generation script one per dataset.
        caps = {name: dataset["samples"] for name, dataset in datasets.items() if "samples" in dataset}
        limits = [f"{name}={cap}" for name, cap in caps.items()] if runner == "mole" else sorted(set(caps.values()))
        arguments += [item for limit in limits for item in ("--limit", str(limit))]
        compile_script = scripts / "compile.py"
        has_resources = compile_script.is_file() and "runtime_files=" in compile_script.read_text(encoding="utf-8")

    arguments += [item for name in datasets for item in ("--dataset", f"{name}={name}")]
    return arguments + (["--resources", "resources"] if has_resources else [])


def runner_invocations(stage: str, model: dict, scripts: Path) -> list[list[str]]:
    """Every distinct CLI invocation the stage's runner can pass this model's script."""
    if stage == "convert":
        return [conversion_arguments(model)]
    if stage == "compile":
        return compile_invocations(model, scripts.parent)
    if stage == "baseline_accuracy":
        return baseline_invocations(model)
    return [benchmark_arguments(stage, model, scripts)]


def runner_options(stage: str) -> set[str]:
    """The options in the runner's calls of the stage's script, directly or through the arrays those calls expand."""
    runner = (ROOT / "scripts" / STAGE_RUNNERS[stage]).read_text(encoding="utf-8").replace("\\\n", " ")
    calls = re.findall(rf'"(?:\$MODEL_DIR/scripts/{stage}\.py|\$SCRIPT|\$script)" (.*)', runner)
    assert calls, f"no {stage}.py call found in {STAGE_RUNNERS[stage]}"

    arrays = {name for call in calls for name in re.findall(r"\$\{(\w+)\[@\]", call)}
    values = [value for name in arrays for value in re.findall(rf"\b{name}\+?=\(([^)]*)\)", runner)]
    options = {option for text in calls + values for option in re.findall(r"(?<!\S)--[a-z][a-z-]*", text)}
    # The compile runner also imports the recipe through argparse's own --help.
    return options - {"--help"}


@pytest.mark.parametrize("stage", STAGE_RUNNERS)
def test_the_argument_check_passes_every_option_of_the_runners(stage: str) -> None:
    # A new runner option must reach `runner_invocations`, or the check below misses the scripts that refuse it.
    passed = {
        argument
        for script in stage_scripts(stage)
        for invocation in runner_invocations(stage, _cached_model(script.parents[1]), script.parent)
        for argument in invocation
        if argument.startswith("--")
    }

    assert passed == runner_options(stage)


def test_compile_invocations_catch_a_wrongly_required_dataset_option(tmp_path: Path) -> None:
    model = {
        "build_profiles": [
            {
                "id": "w8a8",
                "components": [{"id": "model", "calibration": {"dataset": "cal"}}],
                "compile_invocations": [{"id": "w8a8"}],
            },
            {
                "id": "w16a16",
                "components": [{"id": "model"}],
                "compile_invocations": [{"id": "w16a16"}],
            },
        ]
    }
    invocations = compile_invocations(model, tmp_path)
    assert len(invocations) == 2
    assert "--dataset" in invocations[0]
    assert "--dataset" not in invocations[1]

    strict_parser = argparse.ArgumentParser()
    strict_parser.add_argument("--model", action="append", required=True)
    strict_parser.add_argument("--output-dir", required=True)
    strict_parser.add_argument("--build-profile", required=True)
    strict_parser.add_argument("--compile-invocation", required=True)
    strict_parser.add_argument("--dataset", required=True)
    strict_parser.parse_args(invocations[0])
    with pytest.raises(SystemExit):
        strict_parser.parse_args(invocations[1])


@pytest.mark.parametrize(
    "script",
    [script for stage in STAGE_RUNNERS for script in stage_scripts(stage)],
    ids=lambda path: f"{path.parents[1].name}-{path.stem}",
)
def test_stage_scripts_accept_what_their_runner_passes(
    script: Path, monkeypatch, isolated_script_dir, stand_in_packages
) -> None:
    # Without this check, a refused argument shows only in the remote conversion, compile, GPU or DevKit job.
    model = _cached_model(script.parents[1])
    invocations = runner_invocations(script.stem, model, script.parent)
    parse_args = argparse.ArgumentParser.parse_args

    def parse_and_stop(parser: argparse.ArgumentParser, *args, **options):
        parse_args(parser, *args, **options)
        for extra in invocations[1:]:
            parse_args(parser, extra)
        raise ArgumentsAccepted

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_and_stop)
    monkeypatch.setattr(sys, "argv", [str(script), *invocations[0]])
    stand_in_packages(stage_packages(script.stem, script.parent, model))

    with isolated_script_dir(script.parent), pytest.raises(ArgumentsAccepted):
        runpy.run_path(str(script), run_name="__main__")


def test_benchmark_tests_import_only_what_the_devkit_job_installs() -> None:
    # The job that runs them installs this repository with its `tests` extra. The host suite has every package.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = project["dependencies"] + project["optional-dependencies"]["tests"]
    declared = {re.match(r"[\w-]+", requirement)[0].lower() for requirement in requirements}
    # A package can import under another name, such as PyYAML's `yaml`.
    installed = {name for name, owners in packages_distributions().items() if declared & {o.lower() for o in owners}}
    tools = {path.name for path in (ROOT / "tools").iterdir() if (path / "__init__.py").is_file()}
    available = sys.stdlib_module_names | installed | tools

    violations = [
        f"{path.relative_to(ROOT)}: {package}"
        for path in sorted(MODELS.glob("*/tests/benchmark/**/*.py"))
        for package in sorted(_imported_roots(ast.parse(path.read_bytes()).body) - available)
    ]

    assert not violations, "Import these inside the test that needs them:\n" + "\n".join(violations)
