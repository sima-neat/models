"""Public entry points shared by ONNX recipes. Review decides which operations each model needs."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from model_registry.model import load_model

MODELS = Path(__file__).resolve().parents[1] / "models"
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
        if relative == "convert.py" and (scripts_dir / "surgery.py").is_file() and "surgery" not in all_imported:
            violations.append(
                f"{relative}: must import surgery when surgery.py exists so convert.py stays the conversion entry "
                "point (see agents/skills/models-write-scripts/)"
            )
    return violations


def test_onnx_script_entry_points() -> None:
    violations: list[str] = []
    for manifest in sorted(MODELS.glob("*/model.yaml")):
        model = load_model(manifest.parent)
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
        "performance.py": "from inference import main as _run\n\ndef main():\n    return _run()\n",
        "accuracy.py": "import inference\n\ndef main():\n    return inference.main()\n",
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
