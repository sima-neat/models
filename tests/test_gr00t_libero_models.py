"""The GR00T N1.7 LIBERO models, one per suite checkpoint, measure the same way, so their scores compare.

Each model holds its own benchmark scripts, as every model does, and they differ only in the suite: the SUITE
constant of accuracy.py, and the suite's name where the text names the model.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted(path.parent for path in ROOT.glob("models/gr00t_n1_7_libero_*/model.yaml"))
SCRIPTS = ("accuracy.py", "fp32_baseline_accuracy.py", "performance.py")


def suite(model_dir: Path) -> str:
    """The suite a model's folder names: gr00t_n1_7_libero_spatial is the checkpoint of libero_spatial."""
    return "libero_" + model_dir.name.removeprefix("gr00t_n1_7_libero_")


def without_suite(model_dir: Path, script: str) -> str:
    """The script's text with the model's own names in neutral form: its display name, suite name and suite ID."""
    display_name = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))["display_name"]
    suite_name = display_name.removeprefix("GR00T N1.7 ")
    text = (model_dir / "scripts" / script).read_text(encoding="utf-8")
    for name, neutral in ((display_name, "<model>"), (suite_name, "<suite name>"), (suite(model_dir), "<suite>")):
        text = text.replace(name, neutral)
    return text


def test_the_repository_holds_gr00t_libero_models_to_check() -> None:
    assert MODELS


@pytest.mark.parametrize("model_dir", MODELS, ids=[path.name for path in MODELS])
def test_a_gr00t_libero_model_scores_the_suite_its_folder_names(model_dir: Path) -> None:
    source = (model_dir / "scripts" / "accuracy.py").read_text(encoding="utf-8")

    assigned = {target.id: node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Name)}

    assert ast.literal_eval(assigned["SUITE"]) == suite(model_dir)


@pytest.mark.parametrize("script", SCRIPTS)
def test_gr00t_libero_models_differ_only_in_their_suite(script: str) -> None:
    first = without_suite(MODELS[0], script)

    differing = [model_dir.name for model_dir in MODELS[1:] if without_suite(model_dir, script) != first]

    assert differing == [], f"{script} differs from {MODELS[0].name}'s beyond the suite"
