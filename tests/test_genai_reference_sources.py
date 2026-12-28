"""Each GenAI baseline scores the original checkpoint with the same datasets as its DevKit deployment."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import Mock

import pytest
from model_registry.benchmark_declarations import benchmark_runner
from model_registry.model import load_model

ROOT = Path(__file__).resolve().parents[1]
GENAI_MODELS = [
    path.parent.parent
    for path in sorted(ROOT.glob("models/*/scripts/accuracy.py"))
    if benchmark_runner(load_model(path.parent.parent)) == "mole"
]


@pytest.mark.parametrize("model_dir", GENAI_MODELS, ids=lambda path: path.name)
def test_baseline_passes_the_original_pinned_checkpoint_and_all_datasets(model_dir, load_script, monkeypatch, tmp_path):
    model = load_model(model_dir)
    baseline = load_script("baseline_accuracy")
    run = Mock()
    monkeypatch.setattr(baseline.genai_reference, "run", run)
    datasets = {name: tmp_path / name for name in model["accuracy"]["datasets"]}
    args = [arg for name, folder in datasets.items() for arg in ("--dataset", f"{name}={folder}")]

    baseline.main([*args, "--output", str(tmp_path)])

    run.assert_called_once()
    params = run.call_args.kwargs
    assert run.call_args.args == (model_dir / "scripts" / "baseline_accuracy.py",)
    assert params["datasets"] == datasets
    assert params["checkpoint"] is None
    assert params["output"] == tmp_path
    assert not params["validate_only"]
    assert re.fullmatch(r"[a-f0-9]{40}", params["revision"])
    assert params["revision"] != model["upstream"]["revision"]
    # Some older models name the source checkpoint only in their license attribution.
    if "derived_from" in model["upstream"]:
        assert model["upstream"]["derived_from"] == f"https://huggingface.co/{params['repository']}"
    else:
        assert params["repository"] in model["license"]["attribution"].replace(";", " ").split()
