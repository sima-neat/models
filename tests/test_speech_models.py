"""Every speech recognition model measures through the shared speech tooling, so their results compare."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from model_registry.benchmark_declarations import SCRIPTS, recognizes_speech
from model_report import speech_timing, speech_transcript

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
# The comment that opens the code both stage scripts hold, and names the function that ends it. A model without
# scripts/inference.py, such as one packaged as a deployment folder, still holds that code in each stage script.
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
    """Both stages run the model through the same code, so neither times one model and scores another: the shared
    scripts/inference.py when the model has one, otherwise a copy in each stage script that must not drift."""
    if not (model_dir / "scripts/inference.py").is_file():
        performance, accuracy = (code_that_runs_the_model(model_dir / SCRIPTS[stage]) for stage in SHARED_CALLS)
        assert any(statement.startswith("class Transcriber") for statement in performance)
        assert performance == accuracy
        return
    scripts = [model_dir / SCRIPTS[stage] for stage in SHARED_CALLS]
    baseline = model_dir / "scripts/baseline_accuracy.py"
    if not baseline.is_file():
        baseline = model_dir / "scripts/fp32_baseline_accuracy.py"
    if baseline.is_file():
        scripts.append(baseline)
    for script in scripts:
        tree = ast.parse(script.read_text(encoding="utf-8"))
        imported = any(
            (isinstance(node, ast.Import) and any(alias.name == "inference" for alias in node.names))
            or (isinstance(node, ast.ImportFrom) and node.module == "inference")
            for node in ast.walk(tree)
        )
        # A host baseline can share accuracy.predict and its clock without loading a DevKit client.
        if script == baseline and any(
            isinstance(node, ast.Call) and ast.unparse(node.func) == "accuracy.predict" for node in ast.walk(tree)
        ):
            continue
        assert imported, f"{script} must import inference"
        # A script may bind per-recording choices, such as the language, with functools.partial first.
        bound = {
            target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "functools.partial"
            and node.value.args
            and _is_transcribe_method(node.value.args[0])
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        assert any(
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "speech_timing.timed_transcribe"
            and node.args
            and (_is_transcribe_method(node.args[0]) or ast.unparse(node.args[0]) in bound)
            for node in ast.walk(tree)
        ), f"{script} must wrap transcribe with speech_timing.timed_transcribe"


def _is_transcribe_method(node: ast.expr) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "transcribe"


def test_timed_transcribe_without_stage_marks_reports_only_the_request_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([1.0, 3.0, 9.0, 10.0])
    monkeypatch.setattr(speech_transcript, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))

    def server(audio: str, *, on_stage_end: Callable[[str], None]) -> Iterator[str]:
        yield audio

    transcribe = speech_timing.timed_transcribe(server)
    assert list(transcribe("one")) == [speech_transcript.Step("one", {}, 2.0)]
    assert list(transcribe("two")) == [speech_transcript.Step("two", {}, 1.0)]


def test_timed_transcribe_rejects_a_bare_string_instead_of_one_update_per_step() -> None:
    def wrong_entry(audio: str, *, on_stage_end: Callable[[str], None]) -> str:
        return "a whole sentence"

    with pytest.raises(TypeError, match="one string"):
        list(speech_timing.timed_transcribe(wrong_entry)("audio"))
