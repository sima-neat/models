from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from model_registry.errors import ValidationError
from model_registry.model_tests import (
    accuracy_sample_shortfalls,
    measured_shortfalls,
    require_reference_accuracy,
    validate_model_tests,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_MODEL_TESTS = ROOT / "scripts" / "run_model_tests.sh"
PERFORMANCE_EXPECTED = """\
performance:
  run_tests: true
  expected:
    w8a8:
      throughput_fps: 100.0
"""
PERFORMANCE_TESTS = """
def test_needs_no_output() -> None:
    assert True


def test_throughput_meets_its_minimum(performance, build_profile) -> None:
    assert build_profile == "w8a8"
    assert performance["metrics"]["throughput_fps"] >= 100
"""


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    """A repository holding one model with performance tests, configured as this repository runs them."""
    for name in ("pyproject.toml", "conftest.py"):
        shutil.copy(ROOT / name, tmp_path / name)
    model = tmp_path / "models" / "demo"
    (model / "tests" / "benchmark").mkdir(parents=True)
    (model / "model.yaml").write_text("id: demo\n", encoding="utf-8")
    (model / "tests" / "tests.yaml").write_text(PERFORMANCE_EXPECTED, encoding="utf-8")
    (model / "tests" / "benchmark" / "test_performance.py").write_text(PERFORMANCE_TESTS, encoding="utf-8")
    return model


def performance_report(tmp_path: Path, fps: float) -> Path:
    path = tmp_path / "model-report.json"
    report = {"schema": "sima.model-report", "stage": "performance", "metrics": {"throughput_fps": fps}}
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def pytest_in(repository: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-c", str(repository / "pyproject.toml"), "--rootdir", str(repository),
         "-p", "no:cacheprovider", *args],
        capture_output=True, text=True, check=False,
    )  # fmt: skip


def run_model_tests(stage: str, model: Path, output: Path, *profile: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(RUN_MODEL_TESTS), stage, str(model), str(output), *profile],
        capture_output=True, text=True, check=False, env={**os.environ, "REGISTRY_PYTHON": sys.executable},
    )  # fmt: skip


def test_plain_run_deselects_the_tests_that_check_stage_output(model_dir: Path) -> None:
    result = pytest_in(model_dir.parents[1], str(model_dir / "tests"))

    assert result.returncode == 0, result.stdout
    assert "1 passed, 1 deselected" in result.stdout


def test_given_stage_output_runs_only_the_tests_that_check_it(model_dir: Path, tmp_path: Path) -> None:
    output = performance_report(tmp_path, 150)
    result = pytest_in(
        model_dir.parents[1], str(model_dir / "tests"), f"--performance={output}", "--build-profile=w8a8", "-v"
    )

    assert result.returncode == 0, result.stdout
    assert "test_throughput_meets_its_minimum PASSED" in result.stdout
    assert "1 passed, 1 deselected" in result.stdout


@pytest.mark.parametrize(("fps", "outcome", "exit_code"), [(150, "passed", 0), (50, "failed", 1)])
def test_stage_runner_prints_the_outcome_of_the_stage_tests(
    model_dir: Path, tmp_path: Path, fps: float, outcome: str, exit_code: int
) -> None:
    result = run_model_tests("performance", model_dir, performance_report(tmp_path, fps), "w8a8")

    assert result.stdout == f"{outcome}\n", result.stderr
    assert result.returncode == exit_code


def test_stage_runner_skips_a_stage_tests_yaml_skips(model_dir: Path, tmp_path: Path) -> None:
    (model_dir / "tests" / "tests.yaml").write_text(
        "performance:\n  run_tests: false\n  skip_reason: no published result\n", encoding="utf-8"
    )

    result = run_model_tests("performance", model_dir, performance_report(tmp_path, 50), "w8a8")

    assert result.stdout == "skipped\n"
    assert result.returncode == 0
    assert "no published result" in result.stderr
    # A plain run skips the file's tests with the same reason.
    plain = pytest_in(model_dir.parents[1], str(model_dir / "tests"), f"--performance={tmp_path / 'none.json'}")
    assert "1 skipped, 1 deselected" in plain.stdout
    assert "skipped in tests.yaml: no published result" in plain.stdout


def test_stage_runner_fails_an_enabled_stage_whose_tests_take_no_output(model_dir: Path, tmp_path: Path) -> None:
    (model_dir / "tests" / "benchmark" / "test_performance.py").write_text(
        "def test_needs_no_output() -> None:\n    assert True\n", encoding="utf-8"
    )

    result = run_model_tests("performance", model_dir, performance_report(tmp_path, 50), "w8a8")

    assert result.returncode == 1
    assert result.stdout == "failed\n"
    assert "no performance test of demo takes the performance output" in result.stderr


@pytest.mark.parametrize(
    ("stage", "output", "profile", "message"),
    [
        ("latency", "result.json", ("w8a8",), "unknown stage: latency"),
        ("performance", "missing.json", ("w8a8",), "performance output does not exist"),
        ("performance", "result.json", (), "performance tests need the build profile the report measured"),
        ("accuracy", "result.json", ("w8a8",), "tests/benchmark/test_accuracy.py is missing"),
    ],
)
def test_stage_runner_reports_no_outcome_when_it_cannot_run_the_tests(
    model_dir: Path, tmp_path: Path, stage: str, output: str, profile: tuple[str, ...], message: str
) -> None:
    performance_report(tmp_path, 150).rename(tmp_path / "result.json")

    result = run_model_tests(stage, model_dir, tmp_path / output, *profile)

    assert result.returncode == 2
    assert result.stdout == ""
    assert message in result.stderr


def test_stage_output_tests_stop_on_an_invalid_tests_file(model_dir: Path, tmp_path: Path) -> None:
    (model_dir / "tests" / "tests.yaml").write_text("performance: [\n", encoding="utf-8")

    result = pytest_in(
        model_dir.parents[1], str(model_dir / "tests"), f"--performance={performance_report(tmp_path, 150)}"
    )

    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "could not load the model's tests" in result.stderr


def test_a_test_with_its_own_fixture_of_a_stage_output_name_still_runs(model_dir: Path) -> None:
    (model_dir / "tests" / "benchmark" / "test_performance.py").write_text(
        "import pytest\n\n\n@pytest.fixture\ndef accuracy():\n    return 1\n\n\n"
        "def test_own_fixture(accuracy):\n    assert accuracy == 1\n\n\n"
        "@pytest.mark.parametrize('performance', [1, 2])\n"
        "def test_own_parameter(performance):\n    assert performance\n",
        encoding="utf-8",
    )

    result = pytest_in(model_dir.parents[1], str(model_dir / "tests"))

    assert result.returncode == 0, result.stdout
    assert "3 passed" in result.stdout
    assert "deselected" not in result.stdout


# The sample counts of a report that scored every sample, as the live ONNX accuracy check accepts.
EVERY_SAMPLE = {"evaluated_samples": 1, "available_samples": 1}


def accuracy_model_dir(directory: Path, expected: dict, reference_metrics: list[dict] | None = None) -> Path:
    """A model folder whose model.yaml evaluates ImageNet and COCO val, named imagenet-val and coco-val, and whose
    tests.yaml expects `expected` of w8a8."""
    model = {
        "architecture": "demo",
        "tasks": ["image_classification"],
        "compilation": {"format": "onnx", "source": "conversion"},
        "build_profiles": {
            "w8a8": {"components": {"model": {"parameters": {"precision": "w8a8", "calibration_samples": 20}}}}
        },
        "accuracy": {"datasets": [{"id": "imagenet", "variant": "val"}, {"id": "coco", "variant": "val"}]},
        "reference_metrics": reference_metrics or [],
    }
    (directory / "tests").mkdir(parents=True)
    (directory / "model.yaml").write_text(yaml.safe_dump(model), encoding="utf-8")
    (directory / "tests" / "tests.yaml").write_text(
        yaml.safe_dump({"accuracy": {"run_tests": True, "expected": {"w8a8": expected}}}, sort_keys=False),
        encoding="utf-8",
    )
    return directory


@pytest.mark.parametrize(
    ("datasets", "shortfalls"),
    [
        ({"imagenet-val": {"top1_accuracy": 0.80, "top5_accuracy": 0.95}, "coco-val": {"coco_map": 0.4}}, []),
        ({"imagenet-val": {"top1_accuracy": 0.7601, "top5_accuracy": 0.95}, "coco-val": {"coco_map": 0.4}}, []),
        (
            {"imagenet-val": {"top1_accuracy": 0.7599, "top5_accuracy": 0.95}, "coco-val": {"coco_map": 0.3}},
            [
                "imagenet-val: top1_accuracy 0.7599 is below 0.8 by more than 5%",
                "coco-val: coco_map 0.3 is below 0.4 by more than 5%",
            ],
        ),
        (
            {"imagenet-val": {"top1_accuracy": 0.80}, "coco-val": {"coco_map": 0.4}},
            ["imagenet-val: top5_accuracy was not measured"],
        ),
        ({"imagenet-val": {"top1_accuracy": 0.80, "top5_accuracy": 0.95}}, ["coco-val was not evaluated"]),
    ],
    ids=["equal", "within the allowed drop", "below the allowed drop", "missing metric", "missing dataset"],
)
def test_measured_shortfalls_compare_each_expected_value_on_each_dataset(
    tmp_path: Path, datasets: dict[str, dict[str, float]], shortfalls: list[str]
) -> None:
    expected = {"imagenet-val": {"top1_accuracy": 0.80, "top5_accuracy": 0.95}, "coco-val": {"coco_map": 0.4}}
    model_dir = accuracy_model_dir(tmp_path, expected)
    report = {"datasets": {name: {"metrics": metrics, **EVERY_SAMPLE} for name, metrics in datasets.items()}}

    assert measured_shortfalls(model_dir, "accuracy", "w8a8", report) == shortfalls


def test_measured_shortfalls_replay_the_live_onnx_sample_check(tmp_path: Path) -> None:
    model_dir = accuracy_model_dir(tmp_path, {"imagenet-val": {"top1_accuracy": 0.8}})
    metrics = {"metrics": {"top1_accuracy": 0.8}}
    report = {
        "datasets": {
            "imagenet-val": {**metrics, "evaluated_samples": 4999, "available_samples": 5000},
            "coco-val": {**metrics, "evaluated_samples": 5001, "available_samples": 5000},
        }
    }

    assert measured_shortfalls(model_dir, "accuracy", "w8a8", report) == [
        f"{name}: evaluated {count} of 5000 samples; its samples in model.yaml must declare a subset"
        for name, count in (("imagenet-val", 4999), ("coco-val", 5001))
    ]


def test_measured_shortfalls_need_values_expected_of_the_build_profile(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "tests.yaml").write_text(PERFORMANCE_EXPECTED, encoding="utf-8")

    assert measured_shortfalls(tmp_path, "performance", "w16a16", {"metrics": {"throughput_fps": 100.0}}) == [
        "tests.yaml expects no performance values of w16a16"
    ]


def test_measured_shortfalls_allow_performance_its_own_drop_and_rise(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    expected = PERFORMANCE_EXPECTED + "      latency_avg_ms: 2.0\n"
    (tmp_path / "tests" / "tests.yaml").write_text(expected, encoding="utf-8")

    def shortfalls(metrics: dict[str, float]) -> list[str]:
        return measured_shortfalls(tmp_path, "performance", "w8a8", {"metrics": metrics})

    assert shortfalls({"throughput_fps": 90, "latency_avg_ms": 2.19}) == []
    assert shortfalls({"throughput_fps": 89, "latency_avg_ms": 2.21}) == [
        "throughput_fps 89 is below 100 by more than 10%",
        "latency_avg_ms 2.21 is above 2 by more than 10%",
    ]


@pytest.mark.parametrize(
    ("samples", "counts", "shortfalls"),
    [
        (None, {"imagenet-val": (50000, 50000), "coco-val": (5000, 5000)}, []),
        (
            None,
            {"imagenet-val": (5000, 50000), "coco-val": (5000, 5000)},
            ["imagenet-val: evaluated 5000 of 50000 samples; its samples in model.yaml must declare a subset"],
        ),
        (5000, {"imagenet-val": (5000, 50000), "coco-val": (5000, 5000)}, []),
        (
            5000,
            {"imagenet-val": (5000, 50000), "coco-val": (1, 1)},
            ["coco-val: evaluated 1 of 1 samples; its samples in model.yaml is 5000"],
        ),
        (
            5000,
            {"imagenet-val": (5000, 50000), "coco-val": (5000, 1)},
            ["coco-val: evaluated 5000 of 1 samples; its samples in model.yaml is 5000"],
        ),
        (
            5000,
            {"imagenet-val": (50000, 50000), "coco-val": (4999, 5000)},
            [
                "imagenet-val: evaluated 50000 of 50000 samples; its samples in model.yaml is 5000",
                "coco-val: evaluated 4999 of 5000 samples; its samples in model.yaml is 5000",
            ],
        ),
    ],
    ids=[
        "every sample",
        "undeclared subset of one dataset",
        "declared subset",
        "declared subset larger than a dataset",
        "declared subset more than a dataset holds",
        "declared subset not scored",
    ],
)
def test_accuracy_sample_shortfalls_need_a_declared_subset(
    tmp_path: Path, samples: int | None, counts: dict[str, tuple[int, int]], shortfalls: list[str]
) -> None:
    model_dir = accuracy_model_dir(tmp_path, {})
    if samples is not None:
        model = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))
        for dataset in model["accuracy"]["datasets"]:
            dataset["samples"] = samples
        (model_dir / "model.yaml").write_text(yaml.safe_dump(model), encoding="utf-8")
    report = {
        "datasets": {
            name: {"evaluated_samples": evaluated, "available_samples": available}
            for name, (evaluated, available) in counts.items()
        }
    }

    assert accuracy_sample_shortfalls(model_dir, report) == shortfalls


def test_a_dataset_without_samples_is_scored_whole_beside_a_declared_subset(tmp_path: Path) -> None:
    model_dir = accuracy_model_dir(tmp_path, {})
    model = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))
    model["accuracy"]["datasets"][0]["samples"] = 500
    (model_dir / "model.yaml").write_text(yaml.safe_dump(model), encoding="utf-8")
    report = {
        "datasets": {
            "imagenet-val": {"evaluated_samples": 500, "available_samples": 50000},
            "coco-val": {"evaluated_samples": 500, "available_samples": 5000},
        }
    }

    assert accuracy_sample_shortfalls(model_dir, report) == [
        "coco-val: evaluated 500 of 5000 samples; its samples in model.yaml must declare a subset"
    ]


def test_speech_sample_check_keeps_a_smaller_dataset_whole() -> None:
    report = {
        "datasets": {
            "fleurs-en-us-test": {"evaluated_samples": 647, "available_samples": 647},
            "librispeech-val": {"evaluated_samples": 2000, "available_samples": 2939},
        }
    }

    assert accuracy_sample_shortfalls(ROOT / "models/parakeet_tdt_0_6b_v3", report) == []


def test_sample_check_leaves_window_exclusions_to_the_deployment() -> None:
    result = {"evaluated_samples": 1999, "available_samples": 2939, "details": {"longer_than_window": 1}}
    report = {"datasets": {"librispeech-val": result}}

    assert accuracy_sample_shortfalls(ROOT / "models/whisper_large_v3_turbo", report) == []


ACCURACY_MODEL = {
    "build_profiles": [{"id": "w8a8"}],
    "accuracy": {
        "datasets": {
            "imagenet": {"required_metrics": ["top1_accuracy"]},
            "coco": {"required_metrics": ["coco_map"]},
        }
    },
}
COCO = {"coco": {"coco_map": 0.4}}


@pytest.mark.parametrize(
    ("expected", "error"),
    [
        ({"w8a8": {"imagenet": {"top1_accuracy": 0.8, "top5_accuracy": 0.95}, **COCO}}, None),
        ({}, "accuracy.expected.w8a8.imagenet lacks top1_accuracy"),
        ({"w8a8": {}}, "accuracy.expected.w8a8"),
        ({"w8a8": {"imagenet": {}, **COCO}}, "accuracy.expected.w8a8.imagenet"),
        ({"w8a8": {"imagenet": {"top5_accuracy": 0.95}, **COCO}}, "w8a8.imagenet lacks top1_accuracy"),
        ({"w8a8": {"imagenet": {"top1_accuracy": 0.8}}}, "accuracy.expected.w8a8.coco lacks coco_map"),
        (
            {"w8a8": {"imagenet": {"top1_accuracy": 0.8}, "other": {"top1_accuracy": 0.8}, **COCO}},
            "accuracy.expected.w8a8 names undeclared datasets: other",
        ),
        # model.yaml leaves w16a16 out, as when it is commented out, so its expectations wait unchecked.
        ({"w8a8": {"imagenet": {"top1_accuracy": 0.8}, **COCO}, "w16a16": {"imagenet": {"top1_accuracy": 0.8}}}, None),
        (
            {"w8a8": {"imagenet": {"top1_accuracy": 0.8, "unknown_metric": 0.9}, **COCO}},
            "unknown accuracy metrics: unknown_metric",
        ),
        (
            {"w8a8": {"imagenet": {"top1_accuracy": 0.8, "throughput_fps": 9.0}, **COCO}},
            "unknown accuracy metrics: throughput_fps",
        ),
        ({"w8a8": {"imagenet": {"top1_accuracy": float("nan")}, **COCO}}, "must be a finite number"),
        ({"w8a8": {"imagenet": {"top1_accuracy": float("inf")}, **COCO}}, "must be a finite number"),
    ],
)
def test_accuracy_expectations_give_each_measured_build_profile_its_required_metrics(
    model_dir: Path, expected: dict, error: str | None
) -> None:
    tests = model_dir / "tests"
    (tests / "build").mkdir()
    (tests / "build" / "test_compile.py").write_text("", encoding="utf-8")
    (tests / "benchmark" / "test_accuracy.py").write_text("", encoding="utf-8")
    (tests / "tests.yaml").write_text(
        yaml.safe_dump({"compile": {"run_tests": True}, "accuracy": {"run_tests": True, "expected": expected}}),
        encoding="utf-8",
    )
    if error is None:
        validate_model_tests(model_dir, ACCURACY_MODEL, ROOT / "schemas" / "model-tests.schema.json")
    else:
        with pytest.raises(ValidationError, match=error):
            validate_model_tests(model_dir, ACCURACY_MODEL, ROOT / "schemas" / "model-tests.schema.json")


@pytest.mark.parametrize(
    ("task", "rate", "other_rate"),
    [("image_classification", "throughput_fps", "rtfx"), ("automatic_speech_recognition", "rtfx", "throughput_fps")],
)
def test_performance_expects_throughput_and_for_a_speech_model_rtfx(
    model_dir: Path, task: str, rate: str, other_rate: str
) -> None:
    model = {"tasks": [task], "build_profiles": [{"id": "w8a8"}], "components": [{"id": "model"}], "performance": {}}
    tests = model_dir / "tests"
    (tests / "build").mkdir()
    (tests / "build" / "test_compile.py").write_text("", encoding="utf-8")

    def expect(metric: str) -> None:
        performance = {"run_tests": True, "expected": {"w8a8": {metric: 9.5}}}
        stages = {"compile": {"run_tests": True}, "performance": performance}
        (tests / "tests.yaml").write_text(yaml.safe_dump(stages), encoding="utf-8")
        validate_model_tests(model_dir, model, ROOT / "schemas" / "model-tests.schema.json")

    expect(rate)
    with pytest.raises(ValidationError, match=f"performance.expected.w8a8 lacks {rate}"):
        expect(other_rate)


def test_accuracy_expectations_reject_a_declared_profile_that_is_not_measured(model_dir: Path) -> None:
    model = {
        **ACCURACY_MODEL,
        "build_profiles": [{"id": "w8a8"}, {"id": "w16a16"}],
        "accuracy": {**ACCURACY_MODEL["accuracy"], "build_profiles": ["w8a8"]},
    }
    tests = model_dir / "tests"
    (tests / "build").mkdir()
    (tests / "build" / "test_compile.py").write_text("", encoding="utf-8")
    (tests / "benchmark" / "test_accuracy.py").write_text("", encoding="utf-8")
    expected = {"w8a8": {"imagenet": {"top1_accuracy": 0.8}, **COCO}, "w16a16": {"imagenet": {"top1_accuracy": 0.8}}}
    (tests / "tests.yaml").write_text(
        yaml.safe_dump({"compile": {"run_tests": True}, "accuracy": {"run_tests": True, "expected": expected}}),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="names build profiles that are not benchmarked: w16a16"):
        validate_model_tests(model_dir, model, ROOT / "schemas" / "model-tests.schema.json")


def test_accuracy_expectations_may_be_skipped_explicitly(model_dir: Path) -> None:
    (model_dir / "tests" / "build").mkdir()
    (model_dir / "tests" / "build" / "test_compile.py").write_text("", encoding="utf-8")
    (model_dir / "tests" / "tests.yaml").write_text(
        "compile:\n  run_tests: true\naccuracy:\n  run_tests: false\n  skip_reason: no published measurement\n",
        encoding="utf-8",
    )

    validate_model_tests(model_dir, ACCURACY_MODEL, ROOT / "schemas" / "model-tests.schema.json")


def test_component_expectations_gate_each_result_without_combining(model_dir):
    tests = {
        "performance": {
            "run_tests": True,
            "expected": {
                "w8a16": {
                    "components": {
                        "image_encoder": {"throughput_fps": 200.0},
                        "text_encoder": {"throughput_fps": 600.0},
                    }
                }
            },
        }
    }
    (model_dir / "tests/tests.yaml").write_text(yaml.safe_dump(tests))
    report = {
        "scope": "components",
        "components": {
            "image_encoder": {"metrics": {"throughput_fps": 195.0}},
            "text_encoder": {"metrics": {"throughput_fps": 500.0}},
        },
    }
    shortfalls = measured_shortfalls(model_dir, "performance", "w8a16", report)
    assert len(shortfalls) == 1 and shortfalls[0].startswith("text_encoder: throughput_fps")
    report["components"]["text_encoder"]["metrics"]["throughput_fps"] = 600.0
    assert measured_shortfalls(model_dir, "performance", "w8a16", report) == []
    del report["components"]["image_encoder"]
    assert measured_shortfalls(model_dir, "performance", "w8a16", report) == ["image_encoder was not measured"]


def _reference(origin: str, split: str, *, accuracy_gate: bool | None = None, **metrics: float) -> dict:
    entry = {"origin": origin, "dataset": {"id": "coco", "split": split}, "metrics": metrics}
    if accuracy_gate is not None:
        entry["accuracy_gate"] = accuracy_gate
    return entry


@pytest.mark.parametrize(
    ("reference_metrics", "expected", "error"),
    [
        # 0.45 is 10% below the published 0.5 and 0.47 is 6% below it.
        (
            [_reference("published", "val", coco_map=0.5)],
            {"coco_map": 0.45},
            "coco_map 0.45 is below the reference 0.5 by more than 8%",
        ),
        ([_reference("published", "val", coco_map=0.5)], {"coco_map": 0.47}, None),
        # A score published for another split is not comparable.
        ([_reference("published", "test", coco_map=0.9)], {"coco_map": 0.45}, None),
        # A baseline takes precedence over a published score, even if the source split and archive variant differ.
        (
            [_reference("published", "val", coco_map=0.45), _reference("baseline", "test", coco_map=0.5)],
            {"coco_map": 0.45},
            "coco_map 0.45 is below the reference 0.5 by more than 8%",
        ),
        # A reference entry with accuracy_gate: false skips the 8% gate.
        ([_reference("baseline", "val", accuracy_gate=False, coco_map=0.5)], {"coco_map": 0.45}, None),
        ([_reference("published", "val", accuracy_gate=False, coco_map=0.5)], {"coco_map": 0.45}, None),
        # An ungated FP32 baseline still leaves a gated published score active.
        (
            [
                _reference("published", "val", coco_map=0.5),
                _reference("baseline", "val", accuracy_gate=False, coco_map=0.46),
            ],
            {"coco_map": 0.45},
            "coco_map 0.45 is below the reference 0.5 by more than 8%",
        ),
        # The FP32 baseline decides when the model has one, whatever its authors published.
        (
            [_reference("published", "val", coco_map=0.5), _reference("baseline", "val", coco_map=0.46)],
            {"coco_map": 0.45},
            None,
        ),
        (
            [_reference("published", "val", coco_map=0.45), _reference("baseline", "val", coco_map=0.5)],
            {"coco_map": 0.45},
            "coco_map 0.45 is below the reference 0.5 by more than 8%",
        ),
        # The first reference metric tests.yaml expects decides.
        ([_reference("published", "val", coco_map=0.5, coco_ap50=0.9)], {"coco_map": 0.47, "coco_ap50": 0.6}, None),
        # A lower-is-better metric misses its reference by rising.
        ([_reference("published", "val", epe=0.6)], {"epe": 0.7}, "epe 0.7 is above the reference 0.6 by more than 8%"),
        ([], {"coco_map": 0.1}, None),
    ],
)
def test_reference_rule_rejects_expected_accuracy_far_below_a_comparable_reference(
    model_dir: Path, reference_metrics: list[dict], expected: dict, error: str | None
) -> None:
    _check_reference_rule(model_dir, "huggingface", reference_metrics, expected, error)


@pytest.mark.parametrize(
    ("reference_metrics", "error"),
    [
        # An ONNX model ignores published scores, even without an FP32 baseline to compare with.
        ([_reference("published", "val", coco_map=0.5)], None),
        (
            [
                _reference("published", "val", coco_map=0.5),
                _reference("baseline", "val", accuracy_gate=False, coco_map=0.5),
            ],
            None,
        ),
        (
            [_reference("published", "val", coco_map=0.45), _reference("baseline", "val", coco_map=0.5)],
            "coco_map 0.45 is below the reference 0.5 by more than 8%",
        ),
    ],
)
def test_reference_rule_compares_an_onnx_model_only_with_its_baseline(
    model_dir: Path, reference_metrics: list[dict], error: str | None
) -> None:
    _check_reference_rule(model_dir, "onnx", reference_metrics, {"coco_map": 0.45}, error)


def _check_reference_rule(
    model_dir: Path, model_format: str, reference_metrics: list[dict], expected: dict, error: str | None
) -> None:
    tests = model_dir / "tests"
    (tests / "build").mkdir()
    (tests / "build" / "test_compile.py").write_text("", encoding="utf-8")
    (tests / "benchmark" / "test_accuracy.py").write_text("", encoding="utf-8")
    profiles = {"w8a8": {"coco-val": expected}, "w16a16": {"coco-val": {"coco_map": 0.5, "epe": 0.6}}}
    (tests / "tests.yaml").write_text(
        yaml.safe_dump({"compile": {"run_tests": True}, "accuracy": {"run_tests": True, "expected": profiles}}),
        encoding="utf-8",
    )
    model = {
        "components": [{"interface": {"format": model_format}}],
        "build_profiles": [{"id": "w8a8"}, {"id": "w16a16"}],
        "accuracy": {"datasets": {"coco-val": {"id": "coco", "variant": "val", "required_metrics": []}}},
        "reference_metrics": reference_metrics,
    }
    # Loading a model checks its tests.yaml without the reference rule.
    validate_model_tests(model_dir, model, ROOT / "schemas" / "model-tests.schema.json")

    if error is None:
        require_reference_accuracy(model_dir, model)
    else:
        message = f"accuracy.expected.w8a8.coco-val: {error}; comment the w8a8 profile out in model.yaml"
        with pytest.raises(ValidationError, match=re.escape(message)):
            require_reference_accuracy(model_dir, model)


@pytest.mark.parametrize(
    ("reference", "measured", "shortfalls"),
    [
        # 0.455 is within 5% of the expected 0.47 but 9% below the FP32 baseline 0.5.
        (
            _reference("baseline", "val", coco_map=0.5),
            0.455,
            ["coco-val: coco_map 0.455 is below the reference 0.5 by more than 8%"],
        ),
        # The ONNX model compares accuracy only with its baseline, never a published score.
        (_reference("published", "val", coco_map=0.5), 0.455, []),
        (_reference("published", "test", coco_map=0.5), 0.455, []),
        # A baseline is compared whatever split it names.
        (
            _reference("baseline", "test", coco_map=0.5),
            0.455,
            ["coco-val: coco_map 0.455 is below the reference 0.5 by more than 8%"],
        ),
        # accuracy_gate: false skips the 8% reference gate while keeping the 5% expected check active.
        (_reference("baseline", "val", accuracy_gate=False, coco_map=0.5), 0.455, []),
        (
            _reference("baseline", "val", accuracy_gate=False, coco_map=0.5),
            0.44,
            ["coco-val: coco_map 0.44 is below 0.47 by more than 5%"],
        ),
    ],
)
def test_measured_shortfalls_hold_measured_accuracy_to_a_comparable_reference(
    tmp_path: Path, reference: dict, measured: float, shortfalls: list[str]
) -> None:
    model_dir = accuracy_model_dir(tmp_path, {"coco-val": {"coco_map": 0.47}}, [reference])
    report = {"datasets": {"coco-val": {"metrics": {"coco_map": measured}, **EVERY_SAMPLE}}}

    assert measured_shortfalls(model_dir, "accuracy", "w8a8", report) == shortfalls


def test_whole_model_expectations_also_gate_each_component_measured_alone(model_dir):
    tests = {
        "performance": {
            "run_tests": True,
            "expected": {
                "w8a8": {
                    "throughput_fps": 30.0,
                    "components": {
                        "backbone": {"throughput_fps": 120.0},
                        "decoder": {"throughput_fps": 300.0},
                    },
                }
            },
        }
    }
    (model_dir / "tests/tests.yaml").write_text(yaml.safe_dump(tests))
    report = {
        "metrics": {"throughput_fps": 30.0},
        "components": {
            "backbone": {"metrics": {"throughput_fps": 120.0}},
            "decoder": {"metrics": {"throughput_fps": 250.0}},
        },
    }
    assert measured_shortfalls(model_dir, "performance", "w8a8", report) == [
        "decoder: throughput_fps 250 is below 300 by more than 10%"
    ]
    report["metrics"]["throughput_fps"] = 20.0
    report["components"]["decoder"] = {}
    assert measured_shortfalls(model_dir, "performance", "w8a8", report) == [
        "throughput_fps 20 is below 30 by more than 10%",
        "decoder was not measured",
    ]
    # Whole-model expectations cannot hold a report of independent components.
    assert measured_shortfalls(model_dir, "performance", "w8a8", {**report, "scope": "components"}) == [
        "tests.yaml expects whole-model values of a report of independent components"
    ]


TWO_COMPONENTS = {"build_profiles": [{"id": "w8a8"}], "components": [{"id": "backbone"}, {"id": "decoder"}]}
ALONE = {"backbone": {"throughput_fps": 120.0}, "decoder": {"throughput_fps": 300.0}}


@pytest.mark.parametrize(
    ("model", "values", "error"),
    [
        ({**TWO_COMPONENTS, "performance": {}}, {"throughput_fps": 30.0}, None),
        ({**TWO_COMPONENTS, "performance": {}}, {"throughput_fps": 30.0, "components": ALONE}, None),
        ({**TWO_COMPONENTS, "performance": {}}, {"components": ALONE},
         r"performance.expected.w8a8 lacks throughput_fps"),
        ({**TWO_COMPONENTS, "performance": {}}, {"throughput_fps": 30.0, "components": {"backbone": ALONE["backbone"]}},
         r"performance.expected.w8a8.components must name \['backbone', 'decoder'\]"),
        ({**TWO_COMPONENTS, "performance": {}},
         {"throughput_fps": 30.0, "components": {**ALONE, "decoder": {"latency_avg_ms": 3.0}}},
         "performance.expected.w8a8.components.decoder: .throughput_fps. is a required property"),
        ({"build_profiles": [{"id": "w8a8"}], "components": [{"id": "model"}], "performance": {}},
         {"throughput_fps": 30.0, "components": {"model": {"throughput_fps": 30.0}}},
         "components needs a model of several components"),
        ({"build_profiles": [{"id": "w8a8"}], "components": [{"id": "model"}], "performance": {"scope": "components"}},
         {"components": {"model": {"throughput_fps": 30.0}}}, None),
        ({**TWO_COMPONENTS, "performance": {"scope": "components"}}, {"components": ALONE}, None),
        ({**TWO_COMPONENTS, "performance": {"scope": "components"}}, {"throughput_fps": 30.0, "components": ALONE},
         "expects independent components only under components"),
    ],
)  # fmt: skip
def test_performance_expectations_follow_the_models_scope(model_dir, model, values, error):
    model = {"tasks": ["object_detection"], **model}
    tests = model_dir / "tests"
    (tests / "build").mkdir()
    (tests / "build" / "test_compile.py").write_text("", encoding="utf-8")
    (tests / "tests.yaml").write_text(
        yaml.safe_dump(
            {
                "compile": {"run_tests": True},
                "performance": {"run_tests": True, "expected": {"w8a8": values}},
            }
        ),
        encoding="utf-8",
    )
    schema = ROOT / "schemas" / "model-tests.schema.json"
    if error is None:
        validate_model_tests(model_dir, model, schema)
    else:
        with pytest.raises(ValidationError, match=error):
            validate_model_tests(model_dir, model, schema)
