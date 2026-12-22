"""Each model's tests: one file per stage under models/<id>/tests/, set up by tests/tests.yaml.

build/ checks conversion and compilation; benchmark/ checks DevKit accuracy and performance. tests.yaml says
whether each stage's tests run and what the model is expected to deliver. No fingerprint reads these files, so
changing a test reruns nothing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from model_report import METRICS

from .benchmark_declarations import benchmarked_profiles, recognizes_speech
from .errors import ValidationError

# How far a measured value may fall below the value tests.yaml expects and still pass, relative to that value.
ACCURACY_ALLOWED_DROP = 0.05
PERFORMANCE_ALLOWED_DROP = 0.10
# How far a build profile's accuracy, expected or measured, may fall below the source model's reference score,
# relative to that score. A profile further below fails model-registry validate and its DevKit accuracy test, so
# model.yaml comments it out.
ACCURACY_ALLOWED_REFERENCE_DROP = 0.08
# How far a quantized ONNX build profile's primary accuracy metric may beat its measured FP32 baseline before
# check_onnx_regressions fails. Smaller gains are still reported as warnings in CI summaries.
ACCURACY_ALLOWED_BASELINE_GAIN = 0.02

TESTS_DIR = "tests"
TESTS_FILE = "tests.yaml"
TESTS_SCHEMA = "model-tests.schema.json"
# Each stage's test file, by the folder that names what it checks.
TEST_GROUPS = {"build": ("conversion", "compile"), "benchmark": ("accuracy", "performance")}
STAGE_GROUP = {stage: group for group, stages in TEST_GROUPS.items() for stage in stages}
TESTS_DIR_ENTRIES = {TESTS_FILE, *TEST_GROUPS, "fixtures"}
# What scripts/run_model_tests.sh prints for a stage's tests; a benchmark publishes it as its test status.
TEST_OUTCOMES = ("passed", "failed", "skipped")


def stage_test_file(stage: str) -> str:
    """The stage's test file, relative to the model's tests/ folder."""
    return f"{STAGE_GROUP[stage]}/test_{stage}.py"


def required_stages(model: dict[str, Any]) -> list[str]:
    """Stages tests.yaml must set up: what the model converts, compiles and measures on a DevKit."""
    return [
        *(["conversion"] if model.get("conversion") else []),
        "compile",
        *(["accuracy"] if "accuracy" in model else []),
        *(["performance"] if "performance" in model else []),
    ]


def require_test_outcome(outcome: str) -> str:
    if outcome not in TEST_OUTCOMES:
        raise ValidationError(f"test outcome must be one of {', '.join(TEST_OUTCOMES)}, not {outcome!r}")
    return outcome


def load_model_tests(model_dir: str | Path) -> dict[str, Any]:
    path = Path(model_dir) / TESTS_DIR / TESTS_FILE
    try:
        tests = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValidationError(f"{path}: could not load the model's tests: {exc}") from exc
    return tests if isinstance(tests, dict) else {}


def skip_reason(tests: dict[str, Any], stage: str) -> str | None:
    """Why tests.yaml skips the stage's tests, or None when they run."""
    entry = tests.get(stage) or {}
    return None if entry.get("run_tests", True) else entry["skip_reason"]


def measured_shortfalls(model_dir: str | Path, stage: str, profile_id: str, report: dict[str, Any]) -> list[str]:
    """Each value tests.yaml expects of a build profile's report that it misses by more than the stage's allowed
    drop. Accuracy expects values per dataset, named as in model.yaml, and a dataset's measured score also misses
    when it falls below the model's reference score by more than ACCURACY_ALLOWED_REFERENCE_DROP. An ONNX model's
    report also misses when it scored another sample than the live run accepts (accuracy_sample_shortfalls)."""
    config = load_model_tests(model_dir)[stage]
    if reason := config.get("pending", {}).get(profile_id):
        return [f"{profile_id} missing {stage} expectations: {reason}"]
    expected = config["expected"].get(profile_id, {})
    if not expected:
        return [f"{TESTS_FILE} expects no {stage} values of {profile_id}"]
    if stage == "performance":
        # The whole model's values, and under components each component's, measured alone or independently.
        whole = {name: value for name, value in expected.items() if name != "components"}
        independent = report.get("scope") == "components"
        if independent and whole:
            return [f"{TESTS_FILE} expects whole-model values of a report of independent components"]
        if not whole and not independent:
            return [f"{TESTS_FILE} expects only component values of a whole-model report"]
        measured = report.get("components", {})
        shortfalls = _shortfalls("", whole, report["metrics"], PERFORMANCE_ALLOWED_DROP) if whole else []
        for component, values in expected.get("components", {}).items():
            if "metrics" in measured.get(component, {}):
                shortfalls += _shortfalls(
                    f"{component}: ", values, measured[component]["metrics"], PERFORMANCE_ALLOWED_DROP
                )
            else:
                shortfalls.append(f"{component} was not measured")
        return shortfalls

    # model.py imports this module, so its loader is imported where the reference scores are needed.
    from .model import load_model

    model = load_model(model_dir)
    shortfalls = accuracy_regressions(model, expected, report)
    for dataset, values in expected.items():
        metrics = report["datasets"].get(dataset, {}).get("metrics", {})
        if reference := _reference_shortfall(model, dataset, values, metrics):
            shortfalls.append(f"{dataset}: {reference}")
    return shortfalls


def accuracy_regressions(model: dict[str, Any], expected: dict[str, Any], report: dict[str, Any]) -> list[str]:
    """Compare measured accuracy with the previous DevKit results and verify sample counts."""
    measured = report["datasets"]
    shortfalls = []
    for dataset, values in expected.items():
        if dataset not in measured:
            shortfalls.append(f"{dataset} was not evaluated")
            continue
        shortfalls += _shortfalls(f"{dataset}: ", values, measured[dataset]["metrics"], ACCURACY_ALLOWED_DROP)
    if model["components"][0]["interface"]["format"] == "onnx":
        shortfalls += _sample_shortfalls(model, report)
    return shortfalls


def accuracy_sample_shortfalls(model_dir: str | Path, report: dict[str, Any]) -> list[str]:
    """Check that each dataset scored the samples its pin in model.yaml declares, or its full split without any."""
    # model.py imports this module.
    from .model import load_model

    return _sample_shortfalls(load_model(model_dir), report)


def _sample_shortfalls(model: dict[str, Any], report: dict[str, Any]) -> list[str]:
    datasets = model["accuracy"]["datasets"]
    onnx = model["components"][0]["interface"]["format"] == "onnx"
    shortfalls = []
    for name, result in report["datasets"].items():
        declared = datasets.get(name, {}).get("samples")
        if declared is not None and not onnx:
            # A deployment may exclude recordings outside its input window. Its own tests check those counts.
            continue

        evaluated, available = result["evaluated_samples"], result["available_samples"]
        expected = available if declared is None else declared
        if evaluated != expected or evaluated > available:
            reason = (
                "its samples in model.yaml must declare a subset"
                if declared is None
                else f"its samples in model.yaml is {declared}"
            )
            shortfalls.append(f"{name}: evaluated {evaluated} of {available} samples; {reason}")

    return shortfalls


def _shortfalls(label: str, expected: dict[str, float], metrics: dict[str, float], drop: float) -> list[str]:
    shortfalls = []
    for name, value in expected.items():
        measured = metrics.get(name)
        if measured is None:
            shortfalls.append(f"{label}{name} was not measured")
        elif side := _missed_side(name, measured, value, drop):
            shortfalls.append(f"{label}{name} {measured:g} is {side} {value:g} by more than {drop:.0%}")
    return shortfalls


def _missed_side(name: str, value: float, target: float, drop: float) -> str | None:
    """The side, "above" or "below", on which a metric's value is worse than the target by more than the drop,
    relative to the target and in the metric's better direction, or None when it is not."""
    if METRICS[name]["direction"] == "lower":
        return "above" if value > target * (1 + drop) else None
    return "below" if value < target * (1 - drop) else None


def _reference_shortfall(
    model: dict[str, Any], dataset_name: str, expected: dict[str, float], metrics: dict[str, float]
) -> str | None:
    """How a build profile's accuracy on one dataset falls below the dataset's reference score by more than
    ACCURACY_ALLOWED_REFERENCE_DROP, or None. tests.yaml's `expected` values choose the metric, and `metrics` holds
    the values compared: the expected ones themselves, or a report's. A dataset without a comparable reference, or
    a metric `metrics` lacks, decides nothing."""
    reference = _reference_score(model, dataset_name, expected)
    if reference is None:
        return None
    name, score = reference
    drop = ACCURACY_ALLOWED_REFERENCE_DROP
    side = _missed_side(name, metrics[name], score, drop) if name in metrics else None
    return f"{name} {metrics[name]:g} is {side} the reference {score:g} by more than {drop:.0%}" if side else None


def _reference_score(
    model: dict[str, Any], dataset_name: str, expected: dict[str, float] | list[str]
) -> tuple[str, float] | None:
    """Use the first baseline metric the build expects on this dataset.

    Only non-ONNX formats can fall back to a published score for the evaluated split.
    """
    dataset = model["accuracy"]["datasets"][dataset_name]
    on_dataset = [
        entry
        for entry in model.get("reference_metrics", [])
        if entry["dataset"]["id"] == dataset["id"] and entry.get("accuracy_gate", True)
    ]
    allow_published = model["components"][0]["interface"]["format"] != "onnx"
    baselines = [entry for entry in on_dataset if entry.get("origin") == "baseline"]
    published = [
        entry
        for entry in on_dataset
        if allow_published
        and entry.get("origin", "published") == "published"
        and entry["dataset"]["split"] == dataset["variant"]
    ]
    reference = next(iter([*baselines, *published]), None)
    if reference is None:
        return None

    name = next((name for name in reference["metrics"] if name in expected), None)
    return (name, reference["metrics"][name]) if name else None


def baseline_shortfalls(model: dict[str, Any], report: dict[str, Any]) -> list[str]:
    """Check each ONNX dataset's primary score even when its DevKit expectations are disabled."""
    issues = []
    for name, dataset in model["accuracy"]["datasets"].items():
        reference = _reference_score(model, name, dataset["required_metrics"])
        if reference is None:
            ungated = any(
                entry["dataset"]["id"] == dataset["id"]
                and entry.get("origin") == "baseline"
                and entry.get("accuracy_gate") is False
                for entry in model.get("reference_metrics", [])
            )
            if not ungated:
                issues.append(f"{name}: missing measured baseline")
            continue
        metric, target = reference
        value = report["datasets"].get(name, {}).get("metrics", {}).get(metric)
        if value is None:
            issues.append(f"{name}: missing {metric}")
        elif _missed_side(metric, value, target, ACCURACY_ALLOWED_REFERENCE_DROP):
            gap = f"{abs(value - target) / target:.2%}" if target else "undefined for zero baseline"
            issues.append(
                f"{name}: {metric} {value:g} vs baseline {target:g}, gap {gap}, "
                f"limit {ACCURACY_ALLOWED_REFERENCE_DROP:.0%}"
            )
    return issues


def baseline_exceedances(model: dict[str, Any], report: dict[str, Any], *, allowed_gain: float = 0.0) -> list[str]:
    """Flag any dataset whose primary score beats its measured FP32 baseline beyond allowed_gain."""
    issues = []
    for name, dataset in model["accuracy"]["datasets"].items():
        reference = _reference_score(model, name, dataset["required_metrics"])
        if reference is None:
            continue
        metric, target = reference
        value = report["datasets"].get(name, {}).get("metrics", {}).get(metric)
        if value is None:
            continue
        if METRICS[metric]["direction"] == "lower":
            better = value < target * (1 - allowed_gain)
            side = "below"
        else:
            better = value > target * (1 + allowed_gain)
            side = "above"
        if better:
            gain = f"+{abs(value - target) / target:.2%}" if target else "undefined for zero baseline"
            issues.append(f"{name}: {metric} {value:g} is better ({side}) than FP32 baseline {target:g} by {gain}")
    return issues


def validate_model_tests(model_dir: str | Path, model: dict[str, Any], schema_path: str | Path) -> None:
    """Require an entry per required stage, the file of every stage whose tests run, the values every measured
    build is expected to deliver, and nothing else in tests/."""
    directory = Path(model_dir).expanduser().resolve()
    tests_dir = directory / TESTS_DIR
    path = tests_dir / TESTS_FILE
    if not path.is_file():
        raise ValidationError(f"{directory}: {TESTS_DIR}/{TESTS_FILE} is required")
    tests = load_model_tests(directory)
    try:
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{schema_path}: could not load schema: {exc}") from exc
    errors = sorted(Draft202012Validator(schema).iter_errors(tests), key=lambda error: list(error.absolute_path))
    if errors:
        location = ".".join(str(part) for part in errors[0].absolute_path) or TESTS_FILE
        raise ValidationError(f"{path}: {location}: {errors[0].message}")

    required = set(required_stages(model))
    if set(tests) != required:
        detail = [
            *(f"missing {stage}" for stage in sorted(required - set(tests))),
            *(f"unknown {stage}" for stage in sorted(set(tests) - required)),
        ]
        raise ValidationError(f"{path}: set up exactly the stages this model has: {', '.join(detail)}")
    for stage in sorted(required):
        if skip_reason(tests, stage) is not None:
            continue
        if not (tests_dir / stage_test_file(stage)).is_file():
            raise ValidationError(f"{directory}: {stage} tests run but {TESTS_DIR}/{stage_test_file(stage)} is missing")
        if stage in TEST_GROUPS["benchmark"]:
            _require_expected_values(path, stage, tests[stage], model)

    allowed = {
        tests_dir: TESTS_DIR_ENTRIES,
        **{tests_dir / group: {f"test_{stage}.py" for stage in stages} for group, stages in TEST_GROUPS.items()},
    }
    unexpected = sorted(
        entry.relative_to(directory).as_posix()
        for folder, names in allowed.items()
        if folder.is_dir()
        for entry in folder.iterdir()
        if entry.name not in names and entry.name != "__pycache__" and not entry.name.startswith(".")
    )
    if unexpected:
        raise ValidationError(
            f"{directory}: unexpected test files: {', '.join(unexpected)}; "
            f"each stage has one test file, build/test_<stage>.py or benchmark/test_<stage>.py"
        )


def _require_expected_values(path: Path, stage: str, config: dict[str, Any], model: dict[str, Any]) -> None:
    """Every benchmarked build profile expects its required metrics, for accuracy on each dataset (performance: its
    throughput), and no other declared profile expects any. A profile model.yaml leaves out, such as one commented
    out until it works, keeps its expectations unchecked."""
    profiles = benchmarked_profiles(model, stage)
    expected = config["expected"]
    pending = set(config.get("pending", {}))
    if pending - set(profiles) or pending.intersection(expected):
        raise ValidationError(f"{path}: {stage}.pending can only name benchmarked profiles without expectations")
    declared = {profile["id"] for profile in model["build_profiles"]}
    unknown_profiles = (set(expected) & declared) - set(profiles)
    if unknown_profiles:
        names = ", ".join(sorted(unknown_profiles))
        raise ValidationError(f"{path}: {stage}.expected names build profiles that are not benchmarked: {names}")
    for profile in profiles:
        if profile in pending:
            continue
        values = expected.get(profile, {})
        if stage == "performance":
            _require_performance_values(path, f"performance.expected.{profile}", values, model)
            continue
        datasets = model["accuracy"]["datasets"]
        unknown = sorted(set(values) - set(datasets))
        if unknown:
            names = ", ".join(unknown)
            raise ValidationError(f"{path}: accuracy.expected.{profile} names undeclared datasets: {names}")
        for name, dataset in datasets.items():
            _require_metric_values(
                path, stage, f"accuracy.expected.{profile}.{name}", values.get(name, {}), dataset["required_metrics"]
            )


def _require_performance_values(path: Path, label: str, values: dict[str, Any], model: dict[str, Any]) -> None:
    """A profile's performance expectations. Independent components each expect their throughput and nothing is
    expected of the whole model. A whole-model profile expects its throughput, or a speech recognition model its RTFx,
    and a model of several components may also expect, under components, the throughput of each component measured
    alone."""
    components = [component["id"] for component in model["components"]]
    whole = {name: value for name, value in values.items() if name != "components"}
    independent = model["performance"].get("scope") == "components"
    if independent and whole:
        raise ValidationError(f"{path}: {label} expects independent components only under components")
    if not independent:
        # A speech report holds RTFx in place of throughput.
        rate = "rtfx" if recognizes_speech(model) else "throughput_fps"
        _require_metric_values(path, "performance", label, whole, [rate])
    if "components" not in values and not independent:
        return
    if len(components) == 1 and not independent:
        raise ValidationError(f"{path}: {label}.components needs a model of several components")
    if set(values.get("components", {})) != set(components):
        raise ValidationError(f"{path}: {label}.components must name {sorted(components)}")
    for component in components:
        _require_metric_values(
            path, "performance", f"{label}.components.{component}", values["components"][component], ["throughput_fps"]
        )


def require_reference_accuracy(model_dir: str | Path, model: dict[str, Any]) -> None:
    """Require every benchmarked build profile to expect accuracy within ACCURACY_ALLOWED_REFERENCE_DROP of each
    dataset's reference score. model.yaml comments a profile further below out instead of shipping it.

    `model` is the model validate_model_tests accepted. model-registry validate and validate-models apply this rule
    to the checkout a contributor changes. Loading a model does not, so tooling still reads another revision of a
    model that declares such a profile, such as the target branch's during promotion.
    """
    tests = load_model_tests(model_dir)
    if "accuracy" not in model or skip_reason(tests, "accuracy") is not None:
        return
    path = Path(model_dir).expanduser().resolve() / TESTS_DIR / TESTS_FILE
    expected = tests["accuracy"]["expected"]
    for profile in benchmarked_profiles(model, "accuracy"):
        if profile in tests["accuracy"].get("pending", {}):
            continue
        for dataset, values in expected[profile].items():
            if shortfall := _reference_shortfall(model, dataset, values, values):
                raise ValidationError(
                    f"{path}: accuracy.expected.{profile}.{dataset}: {shortfall}; "
                    f"comment the {profile} profile out in model.yaml"
                )


def _require_metric_values(path: Path, stage: str, label: str, values: dict[str, Any], required: list[str]) -> None:
    missing = [metric for metric in required if metric not in values]
    if missing:
        raise ValidationError(f"{path}: {label} lacks {', '.join(missing)}")
    unknown = sorted(name for name in values if METRICS.get(name, {}).get("stage") != stage)
    if unknown:
        raise ValidationError(f"{path}: {label} has unknown {stage} metrics: {', '.join(unknown)}")
    for metric, value in values.items():
        if not math.isfinite(value):
            raise ValidationError(f"{path}: {label}.{metric} must be a finite number")
