"""Every speech recognition model measures through the shared speech tooling, so their results compare."""

from __future__ import annotations

import ast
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
SPEECH_SCRIPTS = [
    pytest.param(path.parent / SCRIPTS[stage], stage, id=f"{path.parent.name}-{stage}")
    for path in sorted(ROOT.glob("models/*/model.yaml"))
    for model in [yaml.safe_load(path.read_text(encoding="utf-8"))]
    if recognizes_speech(model)
    for stage in SHARED_CALLS
    if stage in model
]


def test_the_repository_holds_speech_models_to_check() -> None:
    assert SPEECH_SCRIPTS


@pytest.mark.parametrize(("script", "stage"), SPEECH_SCRIPTS)
def test_a_speech_model_measures_with_the_shared_functions(script: Path, stage: str) -> None:
    calls = {
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(script.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
    }

    assert SHARED_CALLS[stage] <= calls
