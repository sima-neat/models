"""The helpers every convert.py shares: tools/model_utils/convert.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import model_utils.convert
import pytest
from model_registry.model import load_and_validate_model
from model_utils.convert import fetch_source, parse_arguments

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "resnet_18"


class _RefusingFetcher:
    def __init__(self) -> None:
        raise AssertionError("parse_arguments must not fetch")


def test_parse_arguments_returns_the_declared_source_and_the_resolved_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_utils.convert, "Fetcher", _RefusingFetcher)

    source, output_dir = parse_arguments("Convert.", MODEL_DIR, ["--output-dir", str(tmp_path / "work" / ".." / "out")])

    assert source == load_and_validate_model(MODEL_DIR)["conversion"]["default"]["source"]
    assert output_dir == (tmp_path / "out").resolve()


def test_parse_arguments_refuses_an_undeclared_conversion_before_fetching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(model_utils.convert, "Fetcher", _RefusingFetcher)

    with pytest.raises(SystemExit) as stopped:
        parse_arguments("Convert.", MODEL_DIR, ["--conversion", "other", "--output-dir", str(tmp_path)])

    assert stopped.value.code == 2
    assert "unknown conversion 'other'; model.yaml declares: default" in capsys.readouterr().err


def test_fetch_source_returns_the_verified_entrypoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[dict[str, Any]] = []
    entrypoint = tmp_path / "source-set" / "model.safetensors"

    class _Fetcher:
        def fetch_source(self, source: dict[str, Any]) -> tuple[Path, bool, str, int]:
            fetched.append(source)
            return entrypoint, False, "identity", 1

    monkeypatch.setattr(model_utils.convert, "Fetcher", _Fetcher)
    source = {"type": "file_set", "entrypoint": "model.safetensors", "files": []}

    assert fetch_source(source) == entrypoint
    assert fetched == [source]


def test_help_keeps_the_example_command_line_for_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(model_utils.convert, "Fetcher", _RefusingFetcher)
    example = """Convert the model.

    scripts/run_model_conversion.sh models/resnet_18 default \\
        build/resnet_18/onnx
"""

    with pytest.raises(SystemExit) as stopped:
        parse_arguments(example, MODEL_DIR, ["--help"])

    assert stopped.value.code == 0
    assert example.strip() in capsys.readouterr().out
