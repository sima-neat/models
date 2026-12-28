"""A model's benchmark declarations: what scripts/performance.py and scripts/accuracy.py must report, and for
which build profiles, plus reference scores for the source model.

datasets/<id>.yaml says which accuracy metrics every model must report on that dataset, by the model's task, so
model.yaml names only the datasets accuracy evaluates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from model_report import METRICS, accuracy_value_error

from .errors import ValidationError

BENCHMARK_STAGES = ("performance", "accuracy")
SCRIPTS = {"performance": "scripts/performance.py", "accuracy": "scripts/accuracy.py"}
# Host reference measurements run independently of all build and benchmark stages.
BASELINE_SCRIPT = "scripts/baseline_accuracy.py"
ACCURACY_REQUIREMENTS = "scripts/requirements-accuracy.txt"
PERFORMANCE_REQUIREMENTS = "scripts/requirements-performance.txt"
DATASET_REQUIREMENTS_DIR = "datasets"
DATASET_REQUIREMENTS_SCHEMA = "schemas/dataset-requirements.schema.json"
SPEECH_RECOGNITION_TASK = "automatic_speech_recognition"


def benchmarked_profiles(model: dict[str, Any], stage: str) -> list[str]:
    """The build profiles the stage benchmarks, in model.yaml order."""
    declaration = model.get(stage)
    if declaration is None:
        return []
    return declaration.get("build_profiles", [profile["id"] for profile in model["build_profiles"]])


def benchmark_runner(model: dict[str, Any]) -> str:
    """Which Python measures the model on a DevKit: "mole" for a deployment that generates text, else "pyneat".

    A speech model is packaged as a deployment folder too, and PyNeat's speech server runs it.
    """
    deployment = model["components"][0]["interface"]["format"] == "huggingface"
    return "mole" if deployment and model["compositions"][0].get("entrypoint") == "generate" else "pyneat"


def recognizes_speech(model: dict[str, Any]) -> bool:
    """Whether the model transcribes speech, so the shared speech measurement runs its performance."""
    return SPEECH_RECOGNITION_TASK in model["tasks"]


def resolve_accuracy_requirements(model: dict[str, Any], repository: Path, directory: Path) -> None:
    """Give each accuracy dataset the metrics its datasets/<id>.yaml requires for any of the model's tasks."""
    for name, dataset in model.get("accuracy", {}).get("datasets", {}).items():
        relative = f"{DATASET_REQUIREMENTS_DIR}/{dataset['id']}.yaml"
        if not (repository / relative).is_file():
            raise ValidationError(f"{directory}: accuracy dataset {name!r} needs {relative}")
        by_task = _dataset_requirements(repository, relative)
        required = [metric for task in model["tasks"] for metric in by_task.get(task, [])]
        if not required:
            raise ValidationError(
                f"{directory}: {relative} requires no metrics for the tasks {', '.join(model['tasks'])}"
            )
        dataset["required_metrics"] = list(dict.fromkeys(required))


def dataset_names(repository: str | Path) -> dict[str, str]:
    """The name the model browser shows for each dataset, by its Dataset Registry ID."""
    root = Path(repository)
    return {
        path.stem: _dataset_document(root, f"{DATASET_REQUIREMENTS_DIR}/{path.name}")["name"]
        for path in sorted((root / DATASET_REQUIREMENTS_DIR).glob("*.yaml"))
    }


def _dataset_requirements(repository: Path, relative: str) -> dict[str, list[str]]:
    return _dataset_document(repository, relative)["required_metrics"]


def _dataset_document(repository: Path, relative: str) -> dict[str, Any]:
    path = repository / relative
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        schema = json.loads((repository / DATASET_REQUIREMENTS_SCHEMA).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{path}: could not load the dataset requirements: {exc}") from exc
    errors = sorted(Draft202012Validator(schema).iter_errors(document), key=lambda error: list(error.absolute_path))
    if errors:
        location = ".".join(str(part) for part in errors[0].absolute_path) or relative
        raise ValidationError(f"{path}: {location}: {errors[0].message}")
    unknown = sorted(
        {
            name
            for names in document["required_metrics"].values()
            for name in names
            if METRICS.get(name, {}).get("stage") != "accuracy"
        }
    )
    if unknown:
        raise ValidationError(f"{path}: requires metrics model_report does not define: {', '.join(unknown)}")
    return document


def validate_benchmark_declarations(model: dict[str, Any], directory: Path) -> None:
    profiles = [profile["id"] for profile in model["build_profiles"]]
    for stage in BENCHMARK_STAGES:
        declaration = model.get(stage)
        if declaration is None:
            continue
        if not (directory / SCRIPTS[stage]).is_file():
            raise ValidationError(f"{directory}: {stage} needs {SCRIPTS[stage]}")
        unknown_profiles = set(declaration.get("build_profiles", ())) - set(profiles)
        if unknown_profiles:
            names = ", ".join(sorted(unknown_profiles))
            raise ValidationError(f"{directory}: {stage} names unknown build profiles: {names}")
    # The DevKit reads performance.samples only from the benchmark-baseline.json a baseline profile stages.
    if model.get("performance", {}).get("samples") and not any(
        profile.get("benchmark_baseline") for profile in model["build_profiles"]
    ):
        raise ValidationError(f"{directory}: performance.samples needs a build profile with a benchmark_baseline")
    datasets = model.get("accuracy", {}).get("datasets", {})
    # A PyNeat accuracy.py takes one --limit for all its datasets, so run_model_accuracy.sh passes it one count. A
    # dataset without samples is scored whole: check-accuracy-samples fails a run that capped it.
    declared_samples = {pin["samples"] for pin in datasets.values() if "samples" in pin}
    if benchmark_runner(model) == "pyneat" and len(declared_samples) > 1:
        declared = ", ".join(f"{name}: {pin['samples']}" for name, pin in datasets.items() if "samples" in pin)
        raise ValidationError(
            f"{directory}: accuracy datasets declare different samples ({declared}); a PyNeat accuracy.py takes one "
            "--limit, so every dataset that declares samples declares the same one"
        )
    _validate_reference_metrics(model.get("reference_metrics", []), {pin["id"] for pin in datasets.values()}, directory)


def _validate_reference_metrics(entries: list[dict[str, Any]], datasets: set[str], directory: Path) -> None:
    """Each reference score names an accuracy metric, in the metric's unit, at most once per origin and dataset.

    A baseline is measured on one of the model's accuracy datasets by the model's baseline script, and only one
    baseline can decide the reference check for a dataset.
    """
    baseline_datasets: set[str] = set()
    seen: set[tuple[str, str, str]] = set()
    for index, entry in enumerate(entries):
        label = f"{directory}: reference_metrics[{index}]"
        origin, dataset = entry.get("origin", "published"), entry["dataset"]["id"]
        if origin == "baseline":
            if dataset not in datasets:
                raise ValidationError(f"{label}: the baseline's dataset {dataset} is not an accuracy dataset")
            if dataset in baseline_datasets:
                raise ValidationError(f"{label}: {dataset} already has a baseline")
            baseline_datasets.add(dataset)
            if not (directory / entry["script"]).is_file():
                raise ValidationError(f"{label}: needs {entry['script']}")
        for name, value in entry["metrics"].items():
            if METRICS.get(name, {}).get("stage") != "accuracy":
                raise ValidationError(f"{label}: {name!r} is not an accuracy metric")
            if error := accuracy_value_error(name, value):
                raise ValidationError(f"{label}: {error}")
            if (origin, dataset, name) in seen:
                raise ValidationError(f"{label}: {name} on {dataset} already has a {origin} score")
            seen.add((origin, dataset, name))


def reference_metrics_by_model(models: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Export measured baselines to the browser. Published scores stay in model.yaml."""
    result = {}
    for model_id, model in sorted(models.items()):
        entries = [entry for entry in model.get("reference_metrics", []) if entry.get("origin") == "baseline"]
        if entries:
            result[model_id] = entries
    return result
