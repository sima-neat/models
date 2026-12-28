"""Run a GenAI model's pinned source checkpoint and prepare its reference_metrics for review."""

from __future__ import annotations

import json
import math
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .genai_accuracy import SAMPLE_SEED


def _download(repository: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    try:
        # Only the Transformers weights, tokenizer, processors and templates are needed for inference.
        return Path(snapshot_download(
            repository, revision=revision,
            allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
        ))
    except GatedRepoError as error:
        raise SystemExit(
            f"{repository} requires access. Sign in with an approved Hugging Face account or pass "
            f"--checkpoint with a local copy of {revision}."
        ) from error


def _entry(pin: dict[str, Any], result: dict[str, Any], image_size: tuple[int, int] | None) -> dict[str, Any]:
    count = result["evaluated_samples"]
    expected = pin.get("samples", result["available_samples"])
    if not count or count != expected or count > result["available_samples"]:
        raise ValueError(f"{pin['id']}: scored {count} of {result['available_samples']} questions, expected {expected}")
    metrics = result["metrics"]
    if not metrics or any(not math.isfinite(value) or not 0 <= value <= 1 for value in metrics.values()):
        raise ValueError(f"{pin['id']}: expected accuracy ratios between 0 and 1, got {metrics}")
    conditions = f"BF16 Transformers, greedy decoding, {count} samples, seed {SAMPLE_SEED}"
    if image_size and pin["id"] not in {"gsm8k", "ifeval"}:
        conditions += f", {image_size[0]}x{image_size[1]} images"
    return {
        "origin": "baseline",
        "script": "scripts/baseline_accuracy.py",
        "dataset": {"id": pin["id"], "split": result["split"]},
        "conditions": conditions,
        "metrics": metrics,
    }


def run(script: Path, *, repository: str, revision: str, checkpoint: Path | None, datasets: dict[str, Path],
        output: Path, validate_only: bool) -> None:
    """Use the W4A16 profile's input sizes and sample counts for the original checkpoint."""
    import yaml

    from . import genai_baseline

    for filename in ("reference.json", "reference-metrics.yaml"):
        if (output / filename).exists():
            raise SystemExit(f"{output / filename} already exists. Choose a fresh --output directory.")
    model_dir = script.resolve().parents[1]
    model = yaml.safe_load((model_dir / "model.yaml").read_text())
    parameters = model["build_profiles"]["w4a16"]["components"]["model"]["parameters"]
    image_size = None
    if "input_width" in parameters:
        image_size = (parameters["input_width"], parameters["input_height"])
    pins = {f"{pin['id']}-{pin['variant']}": pin for pin in model["accuracy"]["datasets"]}
    if datasets.keys() != pins.keys():
        raise SystemExit(f"{model_dir.name}: expected datasets {sorted(pins)}, got {sorted(datasets)}")
    for directory in datasets.values():
        if not (directory / "source.json").is_file():
            raise SystemExit(f"Expected an extracted dataset with source.json in {directory}")
    limits = {name: pin["samples"] for name, pin in pins.items() if "samples" in pin}
    local_checkpoint = checkpoint is not None
    if checkpoint is None:
        checkpoint = _download(repository, revision)
    if not (checkpoint / "config.json").is_file():
        raise SystemExit(f"Expected {repository} checkpoint with config.json in {checkpoint}")
    output.mkdir(parents=True, exist_ok=True)
    results = genai_baseline.evaluate(
        checkpoint, datasets, limits, output, image_size=image_size, max_num_tokens=parameters["max_num_tokens"],
        validate_only=validate_only,
    )
    if validate_only:
        return

    entries = [_entry(pin, results[name], image_size) for name, pin in pins.items()]
    report = {
        "model": model_dir.name,
        "expected_checkpoint": {"repository": repository, "revision": revision},
        "checkpoint_source": "local (unverified)" if local_checkpoint else "pinned download",
        "evaluation": {name: {key: row[key] for key in ("details", "available_samples", "evaluated_samples")}
                       for name, row in results.items()},
        "versions": {package: version(package) for package in ("torch", "transformers", "lm-eval", "lmms-eval")},
        "datasets": pins, "reference_metrics": entries,
    }
    (output / "reference.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "reference-metrics.yaml").write_text(yaml.safe_dump({"reference_metrics": entries}, sort_keys=False))
    print(json.dumps({name: row["metrics"] for name, row in results.items()}))
