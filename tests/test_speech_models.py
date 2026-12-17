"""Every speech recognition model measures through the shared speech tooling, so their results compare."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml
from model_registry.benchmark_declarations import SCRIPTS, recognizes_speech

ROOT = Path(__file__).resolve().parents[1]
# The shared functions each stage's script must call. Importing the module is not enough: a script that imports
# it and still times or scores on its own measures something else. The check reads the call as written, so a
# script calls each function through its module, as in speech_performance.report().
SHARED_CALLS = {
    "performance": {"speech_performance.measure_transcription", "speech_performance.report"},
    "accuracy": {"speech_accuracy.transcribe_recordings", "speech_error_rates.error_rates"},
}
SPEECH_MODELS = {
    path.parent: model
    for path in sorted(ROOT.glob("models/*/model.yaml"))
    for model in [yaml.safe_load(path.read_text(encoding="utf-8"))]
    if recognizes_speech(model)
}
SPEECH_SCRIPTS = [
    pytest.param(model_dir / SCRIPTS[stage], stage, id=f"{model_dir.name}-{stage}")
    for model_dir, model in SPEECH_MODELS.items()
    for stage in SHARED_CALLS
    if stage in model
]
TIMED_AND_SCORED = [model_dir for model_dir, model in SPEECH_MODELS.items() if SHARED_CALLS.keys() <= model.keys()]
# The comment that opens the code both stage scripts hold, and names the function that ends it.
SAME_CODE_COMMENT = re.compile(
    r"^# From here to (\w+), the code that runs the model is the same as in \w+\.py\.$", re.MULTILINE
)


def code_that_runs_the_model(script: Path) -> list[str]:
    """Each statement from a script's SAME_CODE_COMMENT to the function it names, as code without comments."""
    source = script.read_text(encoding="utf-8")
    comment = SAME_CODE_COMMENT.search(source)
    assert comment, f"{script} holds no comment that opens the code both stages run"
    comment_line = source.count("\n", 0, comment.start()) + 1
    statements = []
    for node in ast.parse(source).body:
        if node.lineno > comment_line:
            statements.append(ast.unparse(node))
            if getattr(node, "name", None) == comment[1]:
                return statements
    raise AssertionError(f"{script} defines no {comment[1]} after the comment that names it")


def test_the_repository_holds_speech_models_to_check() -> None:
    assert SPEECH_SCRIPTS and TIMED_AND_SCORED


@pytest.mark.parametrize(("script", "stage"), SPEECH_SCRIPTS)
def test_a_speech_model_measures_with_the_shared_functions(script: Path, stage: str) -> None:
    calls = {
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(script.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
    }

    assert SHARED_CALLS[stage] <= calls


@pytest.mark.parametrize("model_dir", TIMED_AND_SCORED, ids=lambda model_dir: model_dir.name)
def test_both_stages_of_a_speech_model_run_it_with_the_same_code(model_dir: Path) -> None:
    """Each stage's script holds its own copy of the code that runs the model, and a copy that drifts would time
    one model and score another."""
    performance, accuracy = (code_that_runs_the_model(model_dir / SCRIPTS[stage]) for stage in SHARED_CALLS)

    assert any(statement.startswith("class Transcriber") for statement in performance)
    assert performance == accuracy
