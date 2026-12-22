#!/usr/bin/env python3
"""Check ONNX profiles against the current catalog, including reused measurements.

Usage:
  scripts/check_onnx_regressions.py [--all-onnx] [--branch BRANCH] [--sha SHA] [--api-url URL] [--repository PATH]

Without --all-onnx, reads the planned (model_id, profile_id) pairs from REGRESSION_PROFILES.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from model_registry import model_tests, stage_plan
from model_registry.benchmark_declarations import benchmarked_profiles, resolve_accuracy_requirements
from model_registry.errors import ModelRegistryError, ValidationError
from model_registry.fingerprints import BENCHMARK_RUN_TYPES
from model_registry.model import load_model
from model_registry.registry_http import read_registry_json_authenticated

DEFAULT_PUBLIC_READ_API_URL = "https://models-registry.neat.sima.ai"


def active_onnx_profiles(root: Path) -> list[tuple[str, str]]:
    """Return every active automatic Modalix ONNX (model_id, profile_id) pair in the repository."""
    profiles: list[tuple[str, str]] = []
    for definition in sorted((root / "models").glob("*/model.yaml")):
        model = load_model(definition.parent)
        if model.get("build-on-demand", False):
            continue
        if model["components"][0]["interface"]["format"] != "onnx":
            continue
        for profile in model["build_profiles"]:
            if profile.get("target") == "modalix":
                profiles.append((definition.parent.name, profile["id"]))
    return sorted(profiles)


def published_test(read, api, stage, fingerprint):
    """The registry can complete a run even when its model test failed or was skipped."""
    run = stage_plan.resolve_stage_run(read, api, BENCHMARK_RUN_TYPES[stage], fingerprint)
    if not run or run["status"] != "completed" or run["run_fingerprint"] != fingerprint:
        raise ValidationError("no completed measurement for this fingerprint")
    results = read(f"{api}/v1/runs/{run['id']}/test-results")["test_results"]
    tests = [item for item in results if item["suite"] == stage and item["name"] == "model"]
    if len(tests) != 1 or tests[0].get("summary", {}).get("stage") != stage:
        raise ValidationError("missing or ambiguous model report")
    return tests[0]


def replay_tests(root, directory, stage, profile, report):
    """A previous failure or skip needs a passing test, including the model's nonnumeric checks."""
    with TemporaryDirectory() as work:
        path = Path(work) / "model-report.json"
        path.write_text(json.dumps(report))
        env = {**os.environ, "REGISTRY_PYTHON": os.environ.get("REGISTRY_PYTHON") or sys.executable}
        result = subprocess.run(
            ["bash", str(root / "scripts/run_model_tests.sh"), stage, str(directory), str(path), profile],
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        return result.returncode == 0 and result.stdout.strip() == "passed"


def check_profiles(root, scope, catalog, read, api):
    """Replay the numerical checks. Keep the original test verdict visible in the log."""
    root = Path(root)
    profiles = stage_plan.catalog_profiles(catalog)
    pending = stage_plan.pending_fingerprints(catalog)
    failures = []
    warnings = []
    for model_id, profile in scope:
        directory = root / "models" / model_id
        model = load_model(directory)
        resolve_accuracy_requirements(model, root, directory)
        tests = model_tests.load_model_tests(directory)
        build = profiles.get((model_id, profile), {})
        ready = (model_id, profile) not in pending and bool(build.get("packages"))
        for stage in model_tests.required_stages(model):
            benchmark = stage in BENCHMARK_RUN_TYPES
            if benchmark and profile not in benchmarked_profiles(model, stage):
                continue
            label = f"{model_id}/{profile} {stage}"
            disabled = model_tests.skip_reason(tests, stage)
            if disabled:
                failures.append(f"{label} disabled: {disabled}")
            if stage == "compile" and not ready:
                failures.append(f"{label} pending or missing package")
            if not benchmark:
                continue
            expected = tests[stage].get("expected", {}).get(profile)
            if not expected:
                reason = tests[stage].get("pending", {}).get(profile)
                failures.append(f"{label} missing expectations" + (f": {reason}" if reason else ""))
            if not ready:
                continue
            fingerprint = build.get("benchmark_fingerprints", {}).get(stage)
            if not fingerprint:
                failures.append(f"{label} missing benchmark fingerprint")
                continue
            try:
                test = published_test(read, api, stage, fingerprint)
                report = test["summary"]
                print(f"{label} recorded test: {test['status']}")
                if stage == "accuracy":
                    issues = model_tests.baseline_shortfalls(model, report)
                    hard_exceedances = model_tests.baseline_exceedances(
                        model, report, allowed_gain=model_tests.ACCURACY_ALLOWED_BASELINE_GAIN
                    )
                    issues.extend(hard_exceedances)
                    soft_exceedances = [
                        item
                        for item in model_tests.baseline_exceedances(model, report, allowed_gain=0.0)
                        if item not in hard_exceedances
                    ]
                    warnings.extend(f"{label} {item}" for item in soft_exceedances)
                    issues.extend(model_tests.accuracy_regressions(model, expected or {}, report))
                elif expected:
                    issues = model_tests.measured_shortfalls(directory, stage, profile, report)
                else:
                    continue
                failures.extend(f"{label} {issue}" for issue in issues)
                if expected and not disabled and not issues and test["status"] != "passed":
                    if not replay_tests(root, directory, stage, profile, report):
                        failures.append(f"{label} saved report failed the current model tests")
            except (ModelRegistryError, KeyError) as error:
                failures.append(f"{label} unverified: {error}")
    return failures, warnings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_api = (
        os.environ.get("REGISTRY_READ_API_URL") or os.environ.get("REGISTRY_API_URL") or DEFAULT_PUBLIC_READ_API_URL
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd(), help="Path to the models repository checkout.")
    parser.add_argument(
        "--all-onnx",
        action="store_true",
        help="Check every active automatic Modalix ONNX profile instead of reading REGRESSION_PROFILES.",
    )
    parser.add_argument("--branch", default=os.environ.get("GITHUB_REF_NAME"), help="Catalog branch to inspect.")
    parser.add_argument("--sha", default=os.environ.get("GITHUB_SHA"), help="Expected catalog_revision commit SHA.")
    parser.add_argument("--api-url", default=default_api, help="Public registry read API URL.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = args.repository.expanduser().resolve()
    scope = active_onnx_profiles(root) if args.all_onnx else json.loads(os.environ["REGRESSION_PROFILES"])
    if not scope:
        return
    if not args.branch or not args.sha:
        raise SystemExit("Both --branch (or GITHUB_REF_NAME) and --sha (or GITHUB_SHA) are required.")
    api = args.api_url.rstrip("/")
    read = read_registry_json_authenticated
    _, catalog = stage_plan.read_current_catalog(read, api, args.branch)
    if not catalog or catalog.get("catalog_revision") != args.sha.lower():
        raise SystemExit(
            f"The published {args.branch} catalog is at "
            f"{catalog.get('catalog_revision') if catalog else None}, not {args.sha}."
        )
    failures, warnings = check_profiles(root, scope, catalog, read, api)
    lines = [
        (
            f"ONNX profiles checked: {len(scope)}. "
            f"Regression issues: {len(failures)}. "
            f"Baseline exceedance notes: {len(warnings)}."
        ),
        *(f"- {failure}" for failure in failures),
    ]
    if warnings:
        lines.append("")
        lines.append("Baseline exceedance notes (within allowed gain):")
        lines.extend(f"- {warning}" for warning in warnings)
    summary_text = "\n".join(lines)
    print(summary_text)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary_path).open("a", encoding="utf-8") as summary:
            print(summary_text, file=summary)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
