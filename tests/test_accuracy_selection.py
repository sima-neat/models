"""Every accuracy script draws its --limit sample through the shared seeded draw, so a dataset's samples in model.yaml
declares the same subset for every model."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ACCURACY_SCRIPTS = sorted(ROOT.glob("models/*/scripts/accuracy.py"))
SELECTING_SCRIPTS = sorted([*ACCURACY_SCRIPTS, *ROOT.glob("models/*/scripts/fp32_baseline_accuracy.py")])
# The shared draws. A speech model draws its recordings with fleurs.sample, which selects as subset.sample does, and
# an LLM or VLM passes its limits to genai_accuracy.evaluate, which draws each dataset's with subset.sample.
SHARED_DRAWS = {"subset.sample", "fleurs.sample", "genai_accuracy.evaluate"}
SEEDED_DRAWS = {"random.Random", "Random"}
LIMITS = {"limit", "args.limit"}
# Calls that count off the first --limit items when a limit is among their arguments.
COUNTING_CALLS = {"range", "islice", "itertools.islice"}


def _takes_the_first(node: ast.AST) -> bool:
    """`items[:limit]`, `slice(0, limit)`, `range(min(limit, n))`, or `islice(items, limit)`: the first --limit samples
    in place of a seeded draw."""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        bounds = node.slice
        start = bounds.lower is None or (isinstance(bounds.lower, ast.Constant) and bounds.lower.value in (0, None))
        return start and bounds.step is None and bounds.upper is not None and ast.unparse(bounds.upper) in LIMITS
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "slice" and node.args:
        start = len(node.args) == 1 or ast.unparse(node.args[0]) in ("0", "None")
        return start and ast.unparse(node.args[-1]) in LIMITS
    if isinstance(node, ast.Call) and ast.unparse(node.func) in COUNTING_CALLS:
        names = (part for argument in node.args for part in ast.walk(argument))
        return any(isinstance(name, ast.Name | ast.Attribute) and ast.unparse(name) in LIMITS for name in names)
    return False


def selection_errors(source: str, requires_shared_draw: bool) -> list[str]:
    """What in a script selects samples other than through a shared draw, by line."""
    tree = ast.parse(source)
    calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    errors = [
        f"line {node.lineno} seeds its own random.Random"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) in SEEDED_DRAWS
    ]
    errors += [
        f"line {node.lineno} takes the first --limit samples" for node in ast.walk(tree) if _takes_the_first(node)
    ]
    if requires_shared_draw and not SHARED_DRAWS & calls:
        errors.append("calls neither subset.sample nor fleurs.sample")
    return errors


FIRST = "line 1 takes the first --limit samples"
NO_SHARED_DRAW = "calls neither subset.sample nor fleurs.sample"


@pytest.mark.parametrize(
    ("source", "errors"),
    [
        ("names = subset.sample(available, args.limit)\n", []),
        ("recordings = fleurs.sample(fleurs.recordings(dataset), limit)\n", []),
        ("names = available[: args.limit]\n", [FIRST, NO_SHARED_DRAW]),
        ("names = available[0:args.limit]\n", [FIRST, NO_SHARED_DRAW]),
        ("names = available[slice(0, args.limit)]\n", [FIRST, NO_SHARED_DRAW]),
        ("names = subset.sample(available, None)[:limit]\n", [FIRST]),
        (
            "names = subset.sample(available, None)\nnames = sorted(random.Random(0).sample(names, args.limit))\n",
            ["line 2 seeds its own random.Random"],
        ),
        ("pairs = [pair for pair in range(min(args.limit, PAIRS)) if usable[pair]]\n", [FIRST, NO_SHARED_DRAW]),
        ("names = list(itertools.islice(available, limit))\n", [FIRST, NO_SHARED_DRAW]),
        ("names = subset.sample(range(len(available)), args.limit)\n", []),
        ("names = available[1:limit]\nchosen = subset.sample(names, args.limit)\n", []),
        ("# random.Random(0) once drew here\nnames = subset.sample(available, args.limit)\n", []),
    ],
    ids=[
        "subset",
        "fleurs",
        "first n",
        "first n from 0",
        "slice object",
        "first n after the draw",
        "own seed",
        "first n by range",
        "first n by islice",
        "draw over positions",
        "other slice",
        "comment",
    ],
)
def test_selection_errors_find_a_draw_outside_the_shared_one(source: str, errors: list[str]) -> None:
    assert selection_errors(source, requires_shared_draw=True) == errors


def test_the_repository_holds_accuracy_scripts_to_check() -> None:
    assert ACCURACY_SCRIPTS


@pytest.mark.parametrize("script", SELECTING_SCRIPTS, ids=lambda script: f"{script.parents[1].name}-{script.stem}")
def test_an_accuracy_script_draws_through_the_shared_sample(script: Path) -> None:
    errors = selection_errors(script.read_text(encoding="utf-8"), script.name == "accuracy.py")

    assert not errors, (
        f"{script.relative_to(ROOT)}: {'; '.join(errors)}. Draw the --limit sample through subset.sample, "
        "as the dataset's samples in model.yaml declares it."
    )
