from __future__ import annotations

import ast
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from model_registry.cli import ENVIRONMENT_VARIABLE_LIMIT
from model_registry.matrix_batches import MATRIX_BATCH_SIZE
from model_registry.orchestrator_outputs import authorization_outputs, plan_outputs

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "vulcan-model-orchestrator.yml"
BUILD_WORKFLOW = WORKFLOWS / "vulcan-model-compile.yml"
COMPILE_BATCH_WORKFLOW = WORKFLOWS / "vulcan-model-compile-batch.yml"
BENCHMARK_BATCH_WORKFLOW = WORKFLOWS / "vulcan-model-benchmark-batch.yml"
BENCHMARK_WORKFLOW = WORKFLOWS / "vulcan-model-benchmarking.yml"
# The scripts the orchestrator's plan, authorize-runner-classes, and report-partial-publication jobs run.
PLAN_SCRIPT = ROOT / "scripts" / "plan_stages.sh"
AUTHORIZE_SCRIPT = ROOT / "scripts" / "authorize_compile_runners.sh"
REPORT_SCRIPT = ROOT / "scripts" / "report_unpublished_builds.sh"


def load(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def step(job: dict, name: str) -> dict:
    return next(item for item in job["steps"] if item.get("name") == name)


def step_index(job: dict, name: str) -> int:
    return next(index for index, item in enumerate(job["steps"]) if item.get("name") == name)


def evaluate(condition: str, values: dict[str, object]) -> object:
    """Evaluate a GitHub Actions expression after substituting every context reference it uses."""
    expression = " ".join(condition.splitlines())
    for name in sorted(values, key=len, reverse=True):
        expression = expression.replace(name, repr(values[name]))
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression)
    return eval(expression, {"__builtins__": {}, "fromJSON": json.loads, "format": str.format}, {})


LOCAL_BENCHMARK_WORKFLOW = "./.github/workflows/vulcan-model-benchmarking.yml"
PERMISSION_LEVELS = {"none": 0, "read": 1, "write": 2}
BUILD_NAME = "${{ matrix.model_id }}/${{ matrix.compile_invocation_id }} (${{ matrix.build_profile_id }})"
# The name of each outer job that expands batches: its position, and the first and last model it holds.
BATCH_RANGE = "${{ matrix.batch }}/${{ matrix.of }} (${{ matrix.first }} … ${{ matrix.last }})"
# What a job that needs both resolvers passes the benchmark workflow.
RESOLVED_JSON = {
    "vulcan_config": "${{ toJSON(needs.resolve-vulcan-config.outputs) }}",
    "devkit_runner": "${{ toJSON(needs.resolve-benchmark-runner.outputs) }}",
}


def excess_permissions(caller: dict, called: Path) -> list[str]:
    """Return each permission a called workflow's jobs request above what its caller job grants."""
    granted = caller["permissions"]
    return [
        f"{scope}: {level}"
        for scope, level in requested_permissions(called).items()
        if PERMISSION_LEVELS[level] > PERMISSION_LEVELS[granted.get(scope, "none")]
    ]


# Each orchestrator job that expands batches: the wrapper it calls per batch, the workflow the wrapper calls per
# build, and the inputs the wrapper takes from the build's matrix entry.
BENCHMARK_PER_BUILD = {
    "model_id": "${{ matrix.model_id }}",
    "build_profile_id": "${{ matrix.build_profile_id }}",
    "compile_invocation_id": "${{ matrix.compile_invocation_id }}",
    "stages": "${{ join(matrix.stages, ',') }}",
}
BATCH_WRAPPERS = {
    "compile": (COMPILE_BATCH_WORKFLOW, BUILD_WORKFLOW, {"entry": "${{ toJSON(matrix) }}"}),
    "benchmark": (BENCHMARK_BATCH_WORKFLOW, BENCHMARK_WORKFLOW, BENCHMARK_PER_BUILD),
    "benchmark-without-compiles": (BENCHMARK_BATCH_WORKFLOW, BENCHMARK_WORKFLOW, BENCHMARK_PER_BUILD),
}


def without_description(declaration: dict) -> dict:
    return {key: value for key, value in declaration.items() if key != "description"}


def local_workflow(path: Path) -> str:
    return f"./.github/workflows/{path.name}"


def requested_permissions(called: Path) -> dict[str, str]:
    """Return the highest level of each permission any job of a called workflow requests."""
    workflow = load(called)
    requested: dict[str, str] = {}
    for job in workflow["jobs"].values():
        for scope, level in job.get("permissions", workflow.get("permissions", {})).items():
            if PERMISSION_LEVELS[level] > PERMISSION_LEVELS[requested.get(scope, "none")]:
                requested[scope] = level
    return requested


# Triggers, inputs and concurrency


def test_every_push_runs_so_every_branch_revision_gets_a_catalog() -> None:
    on = load(WORKFLOW)["on"]

    # A push that changes no compile input still publishes its catalog; its fingerprints select no work.
    assert "push" in on and not on["push"]


# A push has no inputs, so it always runs in the repository's VULCAN_ENV.
ENVIRONMENT = "${{ inputs.environment != 'default' && inputs.environment || vars.VULCAN_ENV }}"


@pytest.mark.parametrize(
    ("choice", "expected"),
    [("", "production"), ("default", "production"), ("staging", "staging"), ("production", "production")],
)
def test_only_a_dispatch_choice_overrides_vulcan_env(choice, expected) -> None:
    environment = load(WORKFLOW)["on"]["workflow_dispatch"]["inputs"]["environment"]
    assert environment["default"] == "default"
    assert environment["options"] == ["default", "staging", "production"]
    values = {"inputs.environment": choice, "vars.VULCAN_ENV": "production"}
    assert evaluate(ENVIRONMENT[3:-3], values) == expected


def test_dispatch_inputs() -> None:
    inputs = load(WORKFLOW)["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"environment", "models", "profiles", "components", "base_branch", "force_rebuild_all"}
    assert inputs["force_rebuild_all"]["type"] == "boolean"


@pytest.mark.parametrize("environment", ["staging", "production", "", "invalid"])
def test_environment_selection_and_runner_mapping(tmp_path, environment) -> None:
    workflow = load(WORKFLOW)
    resolve = step(workflow["jobs"]["select"], "Resolve Vulcan environment")
    assert resolve["env"]["REQUESTED_ENVIRONMENT"] == ENVIRONMENT
    assert ENVIRONMENT in workflow["run-name"]
    assert ENVIRONMENT in workflow["concurrency"]["group"]
    output = tmp_path / "outputs"
    result = subprocess.run(
        ["bash", "-c", resolve["run"]],
        env={**os.environ, "REQUESTED_ENVIRONMENT": environment, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    if environment not in {"staging", "production"}:
        assert result.returncode != 0
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        runner = "vulcan-stg" if environment == "staging" else "vulcan-production"
        assert output.read_text().splitlines() == [
            f"vulcan_environment={environment}",
            f"runner_environment={runner}",
        ]


@pytest.mark.parametrize(
    ("event", "ref", "cancels"),
    [
        ("push", "refs/heads/feat/new-model", True),
        # A merge waits for the running run of develop or main instead of cancelling its compiles.
        ("push", "refs/heads/develop", False),
        ("push", "refs/heads/main", False),
        ("workflow_dispatch", "refs/heads/feat/new-model", False),
        ("workflow_dispatch", "refs/heads/develop", False),
    ],
)
def test_feature_pushes_supersede_runs_while_develop_main_and_dispatches_run_to_completion(
    event: str, ref: str, cancels: bool
) -> None:
    concurrency = load(WORKFLOW)["concurrency"]

    assert (
        evaluate(
            concurrency["cancel-in-progress"].strip()[3:-3],
            {
                "github.event_name": event,
                "github.ref": ref,
            },
        )
        is cancels
    )
    # Only dispatches get a per-run group, so they never cancel or replace one another.
    assert "github.event_name == 'workflow_dispatch' && format('-{0}', github.run_id)" in concurrency["group"]
    assert "github.ref" in concurrency["group"]
    assert "vars.VULCAN_ENV" in concurrency["group"]
    # GitHub keeps one waiting run per group; a longer queue would compile revisions a newer push replaces.
    assert "queue" not in concurrency


# Job graph and pull-request isolation


def test_compile_workflow_has_independent_build_stages() -> None:
    jobs = load(WORKFLOW)["jobs"]

    assert set(jobs) == {
        "select",
        "portal",
        "resolve-vulcan-config",
        "resolve-benchmark-runner",
        "publish-model-browser",
        "resolve-staging-browser-config",
        "plan",
        "authorize-runner-classes",
        "initialize-catalog",
        "compile",
        "publish-catalog",
        "publish-candidates",
        "benchmark",
        "benchmark-without-compiles",
        "check-regressions",
        "publish-selection",
        "production-portal",
        "publish-production-model-browser",
        "report-partial-publication",
    }


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize("event", ["push", "workflow_dispatch"])
@pytest.mark.parametrize("branch, allowed", [("develop", True), ("main", True), ("feature/example", False)])
def test_frontend_staging_publication_is_independent_of_model_environment(environment, event, branch, allowed):
    jobs = load(WORKFLOW)["jobs"]
    values = {
        "github.ref": f"refs/heads/{branch}",
        "github.event_name": event,
        "vars.VULCAN_ENV": environment,
        "needs.select.outputs.vulcan_environment": environment,
    }
    for name in ("resolve-staging-browser-config", "publish-model-browser"):
        assert evaluate(jobs[name]["if"], values) is allowed


def test_json_catalog_and_package_publication_are_retired() -> None:
    workflow = load(WORKFLOW)
    obsolete_jobs = {"package", "publish", "publish-latest-index", "promote-latest", "cleanup-github-artifacts"}
    assert obsolete_jobs.isdisjoint(workflow["jobs"])
    text = WORKFLOW.read_text(encoding="utf-8")
    for obsolete in ("latest.json", "latest.tag", "metadata.json", "models-dist", "previous-model-index"):
        assert obsolete not in text
    assert "vulcan-publish-artifacts" not in text
    assert "vulcan-update-latest-artifacts" not in text


def test_compilation_no_longer_evaluates_accuracy_or_layers_an_exporter() -> None:
    for path in (WORKFLOW, BUILD_WORKFLOW):
        text = path.read_text(encoding="utf-8")
        assert "model_registry evaluate" not in text
        assert "accuracy_samples" not in text
        assert "ACCURACY_SAMPLES" not in text
        assert "python_packages" not in text


def test_workflow_never_schedules_pull_requests_on_vulcan() -> None:
    workflow = load(WORKFLOW)
    jobs = workflow["jobs"]

    # Pull requests run Target Branch Checks; pull-request code never starts this workflow.
    assert set(workflow["on"]) == {"push", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    for name, job in jobs.items():
        if "uses" not in job:
            assert job["runs-on"] == "ubuntu-latest", name

    # The self-hosted compiler is reachable only through the build job, and only as a workflow call.
    build_workflow = load(BUILD_WORKFLOW)
    assert list(build_workflow["on"]) == ["workflow_call"]
    assert jobs["compile"]["uses"] == local_workflow(COMPILE_BATCH_WORKFLOW)
    self_hosted = [
        name
        for name, job in build_workflow["jobs"].items()
        if isinstance(job.get("runs-on"), list) and "self-hosted" in job["runs-on"]
    ]
    assert self_hosted == ["compile"]
    # The DevKits are reachable only through the benchmark workflow, which a pull request never starts.
    assert [name for name, job in jobs.items() if job.get("uses") == LOCAL_BENCHMARK_WORKFLOW] == []
    assert [name for name, job in jobs.items() if job.get("uses") == local_workflow(BENCHMARK_BATCH_WORKFLOW)] == [
        "benchmark",
        "benchmark-without-compiles",
    ]


@pytest.mark.parametrize("event", ["push", "workflow_dispatch"])
def test_trusted_events_reach_the_build(event) -> None:
    condition = load(WORKFLOW)["jobs"]["compile"]["if"]
    values = {
        "!cancelled()": True,
        "github.event_name": event,
        "needs.select.outputs.publishable": "true",
        "needs.resolve-vulcan-config.result": "success",
        "needs.resolve-benchmark-runner.result": "success",
        "needs.authorize-runner-classes.result": "success",
        "needs.initialize-catalog.result": "success",
    }
    assert evaluate(condition, values) is True


@pytest.mark.parametrize(
    ("runner_result", "expected"),
    [
        ("success", True),
        ("failure", False),
        ("skipped", False),
        ("cancelled", False),
    ],
)
def test_builds_wait_for_the_shared_benchmark_runner(runner_result, expected) -> None:
    jobs = load(WORKFLOW)["jobs"]
    values = {
        "!cancelled()": True,
        "needs.select.outputs.publishable": "true",
        "needs.resolve-vulcan-config.result": "success",
        "needs.resolve-benchmark-runner.result": runner_result,
        "needs.authorize-runner-classes.result": "success",
        "needs.initialize-catalog.result": "success",
    }

    assert evaluate(jobs["compile"]["if"], values) is expected


# Selection and planning


def test_catalog_taxonomy_is_validated_before_compiler_selection() -> None:
    select = load(WORKFLOW)["jobs"]["select"]
    validation = step_index(select, "Validate every model and the taxonomy")
    compiler = next(index for index, item in enumerate(select["steps"]) if item.get("id") == "compiler")

    assert select["steps"][validation]["run"] == "model-registry validate-models --repository ."
    ruff = step_index(select, "Check Python formatting and lint on feature branches")
    assert ruff < validation < compiler


def test_model_compiler_is_resolved_before_requesting_a_runner() -> None:
    jobs = load(WORKFLOW)["jobs"]
    select = jobs["select"]
    compiler = next(item for item in select["steps"] if item.get("id") == "compiler")

    assert "model-registry resolve-compiler --repository ." in compiler["run"]
    assert select["outputs"]["model_compiler_version"] == "${{ steps.compiler.outputs.version }}"
    assert select["outputs"]["model_compiler_label"] == "${{ steps.compiler.outputs.label }}"
    assert select["outputs"]["model_compiler_identity"] == "${{ steps.compiler.outputs.identity }}"
    plan = step(jobs["plan"], "Compare fingerprints with published runs")
    assert plan["env"]["COMPILER_IDENTITY"] == "${{ needs.select.outputs.model_compiler_identity }}"
    build = jobs["compile"]["with"]
    assert build["model_compiler_version"] == "${{ needs.select.outputs.model_compiler_version }}"
    assert build["model_compiler_label"] == "${{ needs.select.outputs.model_compiler_label }}"

    compile_job = load(BUILD_WORKFLOW)["jobs"]["compile"]
    assert compile_job["env"]["EXPECTED_COMPILER_VERSION"] == "${{ inputs.model_compiler_version }}"
    assert "${{ inputs.model_compiler_label }}" in compile_job["runs-on"]
    verify = step(compile_job, "Verify the pinned Model Compiler environment")
    assert "/etc/vulcan/model-compiler-artifact.json" in verify["run"]
    assert step_index(compile_job, "Verify the pinned Model Compiler environment") < step_index(
        compile_job, "Compile the invocation with its model's compile script"
    )


def test_targeted_profile_or_component_dispatch_skips_catalog_updates() -> None:
    select = load(WORKFLOW)["jobs"]["select"]
    scope = next(item for item in select["steps"] if item.get("id") == "scope")

    assert select["outputs"]["publishable"] == "${{ steps.scope.outputs.publishable }}"
    assert scope["env"] == {
        "REQUESTED_PROFILES": "${{ inputs.profiles }}",
        "REQUESTED_COMPONENTS": "${{ inputs.components }}",
    }
    assert "publishable=false" in scope["run"]


@pytest.mark.parametrize(
    ("manual", "models", "profiles", "expected"),
    [
        (False, "resnet_50", "modalix_bf16", False),
        (True, "", "", False),
        (True, "resnet_50", "", True),
        (True, "resnet_50", "modalix_bf16", True),
    ],
)
def test_only_explicit_manual_model_selection_enables_on_demand_builds(
    manual: bool,
    models: str,
    profiles: str,
    expected: bool,
    tmp_path: Path,
) -> None:
    arguments = tmp_path / "plan-stages-arguments"
    # Records the arguments of plan-stages and plans nothing.
    recording_cli = f"""#!/usr/bin/env bash
if [[ "$1" == plan-stages ]]; then printf "%s\\n" "$@" > "{arguments}"; echo '{{}}'; fi
"""
    env = {
        "REGISTRY_READ_API_URL": "https://registry.invalid",
        "MANUAL_BUILD": str(manual).lower(),
        "REQUESTED_MODELS": models,
        "REQUESTED_PROFILES": profiles,
        "REQUESTED_COMPONENTS": "",
        "FORCE_REBUILD_ALL": "true",
        "COMPILER_IDENTITY": "compiler",
        "BASE_BRANCHES": "develop",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_REF_NAME": "feature",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }

    result = run_script(
        PLAN_SCRIPT, [str(tmp_path / "compile-matrix.json")], tmp_path, env, {"model-registry": recording_cli}
    )

    assert result.returncode == 0, result.stderr
    recorded = arguments.read_text(encoding="utf-8").splitlines()
    assert ("--include-on-demand" in recorded) is expected
    assert "--force-rebuild-all" in recorded


def test_branches_reuse_builds_from_the_resolved_base_branch_catalogs() -> None:
    jobs = load(WORKFLOW)["jobs"]
    base = next(item for item in jobs["select"]["steps"] if item.get("id") == "base")

    assert "model-registry resolve-base" in base["run"]
    assert '.base_branches | join(",")' in base["run"]
    assert base["env"]["PREFERRED_BRANCH"] == "${{ inputs.base_branch }}"
    plan = step(jobs["plan"], "Compare fingerprints with published runs")
    assert plan["env"]["BASE_BRANCHES"] == "${{ needs.select.outputs.base_branches }}"
    assert '--base-branches "$BASE_BRANCHES"' in PLAN_SCRIPT.read_text(encoding="utf-8")
    assert jobs["compile"]["with"]["base_branches"] == "${{ needs.select.outputs.base_branches }}"


def test_portal_checks_gate_browser_publication_independently_of_model_processing() -> None:
    jobs = load(WORKFLOW)["jobs"]

    def ancestors(job_id: str) -> set[str]:
        dependencies = jobs[job_id].get("needs", [])
        if isinstance(dependencies, str):
            dependencies = [dependencies]
        return set(dependencies).union(*(ancestors(dependency) for dependency in dependencies))

    assert jobs["portal"]["uses"] == "./.github/workflows/developer-docs.yml"
    assert "portal" in ancestors("publish-model-browser")
    assert "production-portal" in ancestors("publish-production-model-browser")
    for job_id in (
        "plan",
        "authorize-runner-classes",
        "initialize-catalog",
        "compile",
        "publish-candidates",
        "publish-catalog",
        "benchmark",
        "benchmark-without-compiles",
        "publish-selection",
        "report-partial-publication",
    ):
        assert {"portal", "production-portal"}.isdisjoint(ancestors(job_id)), job_id
    # Model validation and registry configuration must still succeed before planning.
    assert "if" not in jobs["plan"]
    assert load(WORKFLOWS / "target-branch-checks.yml")["jobs"]["portal"]["uses"] == (
        "./.github/workflows/developer-docs.yml"
    )


def test_plan_compares_fingerprints_with_the_environment_registry() -> None:
    plan_job = load(WORKFLOW)["jobs"]["plan"]
    plan = step(plan_job, "Compare fingerprints with published runs")

    assert plan_job["needs"] == ["select", "resolve-vulcan-config"]
    assert plan_job["environment"] == "${{ needs.select.outputs.vulcan_environment }}"
    assert plan_job["permissions"] == {"contents": "read", "id-token": "write"}
    credentials = step(plan_job, "Configure registry planning credentials")
    assert "if" not in credentials
    assert plan["env"]["VULCAN_ARTIFACT_REGISTRY_API_URL"] == "${{ vars.VULCAN_ARTIFACT_REGISTRY_API_URL }}"
    assert plan["env"]["REGISTRY_READ_API_URL"] == (
        "${{ vars.VULCAN_ARTIFACT_REGISTRY_PUBLIC_READ_URL || vars.VULCAN_ARTIFACT_REGISTRY_API_URL }}"
    )
    assert plan["run"] == 'scripts/plan_stages.sh "$RUNNER_TEMP/compile-matrix.json"'
    script = PLAN_SCRIPT.read_text(encoding="utf-8")
    assert "model-registry plan-stages" in script
    assert '--read-api-url "$REGISTRY_READ_API_URL"' in script
    assert "--offline" not in script
    for name in ("REQUESTED_MODELS", "REQUESTED_PROFILES", "REQUESTED_COMPONENTS", "FORCE_REBUILD_ALL"):
        assert name in plan["env"]
    assert "--force-rebuild-all" in script
    assert plan_job["outputs"] == {
        "conversion_sources": "${{ steps.plan.outputs.conversion_sources }}",
        "regression_profiles": "${{ steps.plan.outputs.regression_profiles }}",
        "compile_count": "${{ steps.plan.outputs.compile_count }}",
        "compile_matrix_artifact": "${{ steps.plan.outputs.compile_matrix_artifact }}",
        "benchmark_count": "${{ steps.plan.outputs.benchmark_count }}",
        "benchmark_batches": "${{ steps.plan.outputs.benchmark_batches }}",
        "candidate_count": "${{ steps.plan.outputs.candidate_count }}",
        "candidate_matrix": "${{ steps.plan.outputs.candidate_matrix }}",
    }


def test_reused_builds_are_benchmarked_on_modalix_only_with_the_fields_a_benchmark_call_reads() -> None:
    build = {"model_id": "a", "build_profile_id": "w8a8", "compile_invocation_id": "w8a8", "stages": ["accuracy"]}
    document = {
        "compile": {"include": []},
        "benchmark": {
            "include": [
                {**build, "target": "modalix", "compile_fingerprint": "f" * 64, "model_dir": "models/a"},
                {**build, "model_id": "b", "target": "davinci"},
            ]
        },
    }

    _, outputs, _ = plan_outputs({**document, "conversion_sources": {}})

    [batch] = json.loads(outputs["benchmark_batches"])["include"]
    assert batch["builds"] == {"include": [build]}
    assert set(build) == set(BENCHMARK_PER_BUILD)


# Runner authorization and catalog initialization


def test_runner_classes_are_authorized_before_builds_are_queued() -> None:
    jobs = load(WORKFLOW)["jobs"]
    admission = jobs["authorize-runner-classes"]
    build = jobs["compile"]

    assert admission["needs"] == ["select", "plan", "resolve-vulcan-config"]
    assert "needs.plan.outputs.compile_count != '0'" in admission["if"]
    assert admission["permissions"]["id-token"] == "write"
    authorization = next(item for item in admission["steps"] if item.get("id") == "authorization")
    assert authorization["run"] == 'scripts/authorize_compile_runners.sh "$RUNNER_TEMP/compile-matrix.json"'
    script = AUTHORIZE_SCRIPT.read_text(encoding="utf-8")
    assert "model-registry authorize-runner-matrix" in script
    assert '--matrix "$matrix_file"' in script
    assert authorization["env"]["VULCAN_CONFIG_S3_URI"] == "${{ needs.resolve-vulcan-config.outputs.config_s3_uri }}"

    assert build["needs"] == [
        "select",
        "plan",
        "resolve-vulcan-config",
        "resolve-benchmark-runner",
        "authorize-runner-classes",
        "initialize-catalog",
    ]
    assert build["strategy"]["matrix"] == "${{ fromJSON(needs.authorize-runner-classes.outputs.compile_batches) }}"
    assert build["with"]["vulcan_environment"] == "${{ needs.select.outputs.vulcan_environment }}"
    assert build["with"]["publishable"] == "${{ needs.select.outputs.publishable == 'true' }}"
    assert build["secrets"] == "inherit"
    assert set(build["with"]) == set(load(COMPILE_BATCH_WORKFLOW)["on"]["workflow_call"]["inputs"])
    assert {name: build["with"][name] for name in RESOLVED_JSON} == RESOLVED_JSON


def test_catalog_marks_authorized_builds_pending_before_they_run() -> None:
    initialize = load(WORKFLOW)["jobs"]["initialize-catalog"]
    publish = step(initialize, "Publish the pending invocation plan")

    assert initialize["needs"] == ["select", "plan", "resolve-vulcan-config", "authorize-runner-classes"]
    assert "needs.select.outputs.publishable == 'true'" in initialize["if"]
    assert "needs.authorize-runner-classes.result == 'success'" in initialize["if"]
    assert "model-registry publish-catalog" in publish["run"]
    assert '--selected-matrix "$matrix_file"' in publish["run"]
    assert publish["env"]["FORCE_REBUILD_ALL"] == "${{ inputs.force_rebuild_all }}"
    assert "force_args+=(--force-rebuild-all)" in publish["run"]
    assert '"${force_args[@]}"' in publish["run"]
    assert '--base-branches "$BASE_BRANCHES"' in publish["run"]


# The compile matrix between jobs

# A job output that holds a whole matrix, which is named for it: "matrix", or "batches" when split into batches, and
# the batch a wrapper workflow receives.
WHOLE_MATRIX = re.compile(r"outputs\.\w*(?:matrix|batches)\b|inputs\.builds\b")
MATRIX_DOWNLOAD = "Download the compile matrix"
# Each job that reads the compile matrix, and the step that reads it.
MATRIX_READERS = {
    "authorize-runner-classes": "Authorize the selected runner requests",
    "initialize-catalog": "Publish the pending invocation plan",
}
APPROVALS_WITHOUT_GRANTS = {
    "model_runner_approvals_schema_version": 2,
    "model_runner_approvals_revision": "a" * 64,
    "model_runner_approvals": [],
}


OVERSIZED_INVOCATIONS = 256


def oversized_compile_matrix() -> dict:
    """GitHub's limit of jobs in one strategy, each with four components, so its JSON outgrows one variable."""
    include = []
    for index in range(OVERSIZED_INVOCATIONS):
        invocation_id = f"w8a8_part_{index:03d}"
        component_ids = [f"part_{index:03d}_{name}" for name in ("backbone", "encoder", "decoder", "head")]
        include.append(
            {
                "model_dir": "models/generated_model",
                "model_id": "generated_model",
                "build_profile_id": "w8a8",
                "compile_invocation_id": invocation_id,
                "component_id": component_ids[0],
                "component_ids": component_ids,
                "requested_runner_class": "default",
                "requested_runner_market": "spot",
                "target": "modalix",
                "stages": ["performance", "accuracy"],
                "runner_script": "scripts/run_model_compilation.sh",
                "build_on_demand": False,
                "compile_fingerprint": f"{index:064x}",
            }
        )
    return {"include": include}


def write_compact(path: Path, document: object) -> Path:
    """Write JSON the way `jq -c` does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    return path


def runner_path(expression: str, runner_temp: Path) -> Path:
    return Path(expression.replace("${{ runner.temp }}", str(runner_temp)))


def run_step(item: dict, tmp_path: Path, env: dict[str, str], commands: dict[str, str]) -> subprocess.CompletedProcess:
    """Run a step's script as the runner does, with each of ``commands`` as an executable on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, script in commands.items():
        command = bin_dir / name
        command.write_text(script, encoding="utf-8")
        command.chmod(0o755)
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", item["run"]],
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", **env},
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def run_script(
    script: Path, arguments: list[str], tmp_path: Path, env: dict[str, str], commands: dict[str, str]
) -> subprocess.CompletedProcess:
    """Run a script from the repository root, with each of ``commands`` as an executable on PATH."""
    return run_step(
        {"run": " ".join([str(script.relative_to(ROOT)), *map(shlex.quote, arguments)])}, tmp_path, env, commands
    )


def test_no_step_receives_a_whole_matrix_through_env_or_inputs() -> None:
    values = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job_id, job in load(path)["jobs"].items():
            for item in [job, *job.get("steps", [])]:
                for name, value in {**item.get("env", {}), **item.get("with", {})}.items():
                    values.append((path.name, job_id, name, value))

    assert [value for value in values if WHOLE_MATRIX.search(value[3])] == []


# GitHub expands one strategy into at most 256 jobs, so a matrix a run decides expands the batches of split_matrix,
# and a wrapper workflow expands one batch. A matrix listed here holds too few entries to need that.
BOUNDED_MATRICES = {
    # One entry per on-demand build that LLiMa does not compile: only LLiMa models build on demand, only a dispatch
    # naming models and profiles selects one, and #1572 deletes the job with the rest of the candidate code.
    ("vulcan-model-orchestrator.yml", "publish-candidates"),
}
BATCHED_MATRIX = re.compile(r"\$\{\{ fromJSON\((?:needs\.[\w-]+\.outputs\.\w+_batches|inputs\.builds)\) \}\}")


def test_every_matrix_a_run_decides_expands_batches() -> None:
    dynamic = {
        (path.name, job_id): job["strategy"]["matrix"]
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for job_id, job in load(path)["jobs"].items()
        if "fromJSON(" in str(job.get("strategy", {}).get("matrix", ""))
    }

    assert BOUNDED_MATRICES <= set(dynamic)
    unbatched = {
        key: matrix
        for key, matrix in dynamic.items()
        if key not in BOUNDED_MATRICES and not (isinstance(matrix, str) and BATCHED_MATRIX.fullmatch(matrix))
    }
    assert unbatched == {}
    # Every job that expands batches, and every wrapper, is in BATCH_WRAPPERS, whose contract test then checks it.
    assert {key for key, matrix in dynamic.items() if "_batches)" in matrix} == {
        (WORKFLOW.name, job_id) for job_id in BATCH_WRAPPERS
    }
    assert {name for (name, _), matrix in dynamic.items() if "inputs.builds" in matrix} == {
        wrapper.name for wrapper, _, _ in BATCH_WRAPPERS.values()
    }


def test_jobs_that_read_the_compile_matrix_download_the_artifact_the_plan_named() -> None:
    jobs = load(WORKFLOW)["jobs"]

    downloads = {job_id: step(jobs[job_id], MATRIX_DOWNLOAD) for job_id in MATRIX_READERS}

    for job_id, reader in MATRIX_READERS.items():
        assert downloads[job_id]["with"]["name"] == "${{ needs.plan.outputs.compile_matrix_artifact }}"
        assert "plan" in jobs[job_id]["needs"]
        assert step_index(jobs[job_id], MATRIX_DOWNLOAD) < step_index(jobs[job_id], reader)


# Runs the real plan-stages CLI with plan_stages stubbed to return the JSON in $PLAN.
PLANNING_CLI = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
from model_registry import cli

plan = json.loads(Path(os.environ["PLAN"]).read_text(encoding="utf-8"))
cli.plan_stages = lambda *args, **kwargs: plan
sys.exit(cli.main(sys.argv[1:]))
"""


def run_plan(tmp_path: Path, document: dict) -> tuple[subprocess.CompletedProcess, Path, dict[str, str]]:
    """Run the plan step on ``document`` as plan-stages' output; return the result, RUNNER_TEMP, and the outputs."""
    plan = step(load(WORKFLOW)["jobs"]["plan"], "Compare fingerprints with published runs")
    plan_file = write_compact(tmp_path / "plan.json", document)
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    outputs = tmp_path / "outputs"
    env = {
        **{name: "" for name in plan["env"]},
        "REGISTRY_READ_API_URL": "https://read.example.invalid",
        "MANUAL_BUILD": "false",
        "PLAN": str(plan_file),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(outputs),
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "GITHUB_REF_NAME": "develop",
    }
    result = run_step(plan, tmp_path, env, {"model-registry": PLANNING_CLI})
    lines = outputs.read_text(encoding="utf-8").splitlines() if outputs.exists() else []
    return result, runner_temp, dict(line.split("=", 1) for line in lines)


def benchmark_entries(count: int) -> list[dict]:
    return [
        {
            "model_dir": f"models/model_{index:03d}",
            "model_id": f"model_{index:03d}",
            "build_profile_id": "w8a8",
            "compile_invocation_id": "w8a8",
            "target": "modalix",
            "stages": ["performance", "accuracy"],
            "compile_fingerprint": f"{index:064x}",
        }
        for index in range(count)
    ]


def test_plan_writes_the_compile_matrix_to_the_artifact_of_its_attempt(tmp_path: Path) -> None:
    job = load(WORKFLOW)["jobs"]["plan"]
    matrix = oversized_compile_matrix()

    result, runner_temp, outputs = run_plan(
        tmp_path,
        {
            "conversion_sources": {},
            "compile": matrix,
            "benchmark": {"include": []},
        },
    )

    assert result.returncode == 0, result.stderr
    uploaded = runner_path(
        step(job, "Retain the compile matrix for authorization and the catalog")["with"]["path"], runner_temp
    )
    assert uploaded.stat().st_size > ENVIRONMENT_VARIABLE_LIMIT
    assert json.loads(uploaded.read_text(encoding="utf-8")) == matrix
    assert outputs["compile_matrix_artifact"] == "compile-matrix-2"
    assert outputs["compile_count"] == str(OVERSIZED_INVOCATIONS)
    assert "compile_matrix" not in outputs
    assert outputs["benchmark_batches"] == '{"include":[]}'
    assert outputs["benchmark_count"] == "0"


def test_plan_outputs_the_reused_builds_benchmarks_in_batches(tmp_path: Path) -> None:
    entries = benchmark_entries(2 * MATRIX_BATCH_SIZE + 1)
    conversions = {"model_000": {"sha256": "a" * 64}}
    regressions = [["model_000", "w8a8"]]

    result, _, outputs = run_plan(
        tmp_path,
        {
            "conversion_sources": conversions,
            "regression_profiles": regressions,
            "compile": {"include": []},
            "benchmark": {"include": entries},
        },
    )

    assert result.returncode == 0, result.stderr
    batches = json.loads(outputs["benchmark_batches"])["include"]
    assert [len(batch["builds"]["include"]) for batch in batches] == [MATRIX_BATCH_SIZE, MATRIX_BATCH_SIZE, 1]
    assert [entry for batch in batches for entry in batch["builds"]["include"]] == [
        {name: entry[name] for name in BENCHMARK_PER_BUILD} for entry in entries
    ]
    assert outputs["benchmark_count"] == str(len(entries))
    assert json.loads(outputs["conversion_sources"]) == conversions
    assert json.loads(outputs["regression_profiles"]) == regressions
    assert outputs["candidate_matrix"] == '{"include":[]}'


def test_authorization_reads_an_oversized_compile_matrix_from_its_file(tmp_path: Path) -> None:
    job = load(WORKFLOW)["jobs"]["authorize-runner-classes"]
    runner_temp = tmp_path / "runner"
    matrix = oversized_compile_matrix()
    matrix_file = write_compact(
        runner_path(step(job, MATRIX_DOWNLOAD)["with"]["path"], runner_temp) / "compile-matrix.json", matrix
    )
    assert matrix_file.stat().st_size > ENVIRONMENT_VARIABLE_LIMIT
    spec = write_compact(tmp_path / "vulcan-environment.json", APPROVALS_WITHOUT_GRANTS)
    outputs = tmp_path / "outputs"
    env = {
        "VULCAN_CONFIG_S3_URI": "s3://config/vulcan-environment.json",
        "SPEC": str(spec),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(outputs),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "GITHUB_REPOSITORY": "sima-neat/models",
    }
    commands = {
        # aws s3 cp <uri> <file>
        "aws": '#!/usr/bin/env bash\ncp "$SPEC" "$4"\n',
        "model-registry": f'#!/usr/bin/env bash\nexec "{sys.executable}" -m model_registry "$@"\n',
    }

    result = run_step(step(job, "Authorize the selected runner requests"), tmp_path, env, commands)

    assert result.returncode == 0, result.stderr
    lines = dict(line.split("=", 1) for line in outputs.read_text(encoding="utf-8").splitlines())
    assert set(lines) == {"compile_batches", "has_on_demand"}
    batches = json.loads(lines["compile_batches"])["include"]
    assert [len(batch["builds"]["include"]) for batch in batches] == [
        MATRIX_BATCH_SIZE,
        OVERSIZED_INVOCATIONS - MATRIX_BATCH_SIZE,
    ]
    authorized = [entry for batch in batches for entry in batch["builds"]["include"]]
    assert [{key: entry[key] for key in matrix["include"][0]} for entry in authorized] == matrix["include"]
    assert {entry["runner_class"] for entry in authorized} == {"default"}
    assert lines["has_on_demand"] == "false"
    assert "Authorized 256 compile invocation(s) in 2 batch(es)" in (tmp_path / "summary").read_text()


def test_catalog_initialization_passes_the_downloaded_compile_matrix_file(tmp_path: Path) -> None:
    job = load(WORKFLOW)["jobs"]["initialize-catalog"]
    publish = step(job, "Publish the pending invocation plan")
    runner_temp = tmp_path / "runner"
    matrix_file = write_compact(
        runner_path(step(job, MATRIX_DOWNLOAD)["with"]["path"], runner_temp) / "compile-matrix.json",
        oversized_compile_matrix(),
    )
    recorded = tmp_path / "selected-matrix.json"
    env = {
        **{name: "placeholder" for name in publish["env"]},
        "FORCE_REBUILD_ALL": "false",
        "RECORDED": str(recorded),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_REF_NAME": "develop",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "sima-neat/models",
        "GITHUB_RUN_ID": "1",
        "GITHUB_SHA": "a" * 40,
    }
    # Copies the file publish-catalog gets as --selected-matrix.
    recording_cli = """#!/usr/bin/env bash
while (( $# )); do
  if [[ "$1" == --selected-matrix ]]; then cp "$2" "$RECORDED"; fi
  shift
done
"""

    result = run_step(publish, tmp_path, env, {"model-registry": recording_cli})

    assert result.returncode == 0, result.stderr
    assert recorded.read_bytes() == matrix_file.read_bytes()
    assert recorded.stat().st_size > ENVIRONMENT_VARIABLE_LIMIT


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ([{"build_on_demand": False}, {}], "false"),
        ([{}, {"build_on_demand": True}], "true"),
    ],
)
def test_authorization_says_whether_the_run_builds_an_on_demand_model(entries, expected) -> None:
    outputs, _ = authorization_outputs({"include": [{"model_id": "a", **entry} for entry in entries]})

    assert outputs["has_on_demand"] == expected


@pytest.mark.parametrize(
    ("branch", "on_demand", "publishable", "expected"),
    [
        ("feature/llima-models", True, "false", True),
        ("feature/llima-models", False, "false", False),
        ("develop", True, "false", False),
        ("main", True, "false", False),
        ("master", True, "false", False),
        ("develop", False, "true", True),
    ],
)
def test_targeted_candidates_publish_feature_requirements_before_compiling(branch, on_demand, publishable, expected):
    condition = load(WORKFLOW)["jobs"]["initialize-catalog"]["if"]
    assert (
        evaluate(
            condition,
            {
                "!cancelled()": True,
                "github.ref": f"refs/heads/{branch}",
                "needs.select.outputs.publishable": publishable,
                "needs.resolve-vulcan-config.result": "success",
                "needs.authorize-runner-classes.result": "success",
                "needs.authorize-runner-classes.outputs.has_on_demand": "true" if on_demand else "false",
            },
        )
        is expected
    )


def test_native_candidates_are_not_published_again_by_the_multi_invocation_job():
    native = {
        "model_id": "qwen",
        "build_profile_id": "w4a16",
        "build_on_demand": True,
        "runner_script": "scripts/run_llima_compilation.sh",
    }
    generic = {
        "model_id": "vision",
        "build_profile_id": "w8a8",
        "build_on_demand": True,
        "runner_script": "scripts/run_model_compilation.sh",
    }
    entries = [{**generic, "compile_invocation_id": name} for name in ("encoder", "decoder")]
    compile_matrix = {"include": [native, *entries, {**generic, "build_on_demand": False}]}
    _, outputs, _ = plan_outputs({"conversion_sources": {}, "compile": compile_matrix, "benchmark": {"include": []}})

    assert json.loads(outputs["candidate_matrix"]) == {
        "include": [{"model_id": "vision", "build_profile_id": "w8a8", "invocations": ["encoder", "decoder"]}]
    }
    assert outputs["candidate_count"] == "1"


@pytest.mark.parametrize(
    ("publishable", "initialize_result", "expected"),
    [
        ("false", "skipped", True),
        ("false", "success", True),
        ("false", "failure", False),
        ("false", "cancelled", False),
        ("true", "success", True),
        ("true", "skipped", False),
        ("true", "failure", False),
    ],
)
def test_build_allows_only_intentional_catalog_initialization_skips(
    publishable,
    initialize_result,
    expected,
) -> None:
    condition = load(WORKFLOW)["jobs"]["compile"]["if"]
    values = {
        "!cancelled()": True,
        "github.event_name": "push",
        "needs.select.outputs.publishable": publishable,
        "needs.resolve-vulcan-config.result": "success",
        "needs.resolve-benchmark-runner.result": "success",
        "needs.authorize-runner-classes.result": "success",
        "needs.initialize-catalog.result": initialize_result,
    }
    assert evaluate(condition, values) is expected


# Catalog snapshot, reused-build stages and failure report


@pytest.mark.parametrize(
    ("cancelled", "publishable", "compile_count", "initialize_result", "expected"),
    [
        # The snapshot publishes whether or not individual builds failed; build is not in the condition.
        (False, "true", "2", "success", True),
        (False, "true", "0", "skipped", True),
        (False, "true", "2", "skipped", False),
        (False, "false", "2", "skipped", False),
        (True, "true", "2", "success", False),
    ],
)
def test_catalog_snapshot_publishes_even_when_builds_fail(
    cancelled,
    publishable,
    compile_count,
    initialize_result,
    expected,
) -> None:
    job = load(WORKFLOW)["jobs"]["publish-catalog"]
    values = {
        "!cancelled()": not cancelled,
        "github.event_name": "push",
        "needs.select.outputs.publishable": publishable,
        "needs.resolve-vulcan-config.result": "success",
        "needs.plan.result": "success",
        "needs.plan.outputs.compile_count": compile_count,
        "needs.initialize-catalog.result": initialize_result,
    }

    assert "compile" in job["needs"]
    assert "needs.compile.result" not in job["if"]
    assert evaluate(job["if"], values) is expected


@pytest.mark.parametrize(
    "branch,catalog_result,expected",
    [
        ("main", "success", True),
        ("develop", "success", False),
        ("main", "failure", False),
    ],
)
def test_main_publishes_its_selection_after_the_catalog_and_benchmarks(branch, catalog_result, expected) -> None:
    job = load(WORKFLOW)["jobs"]["publish-selection"]
    publish = step(job, "Publish the selection and the platform default")
    values = {
        "!cancelled()": True,
        "github.ref_name": branch,
        "needs.publish-catalog.result": catalog_result,
        "needs.check-regressions.result": "success",
    }

    assert {"publish-catalog", "benchmark", "benchmark-without-compiles"} <= set(job["needs"])
    assert evaluate(job["if"], values) is expected
    assert not evaluate(job["if"], {**values, "needs.check-regressions.result": "failure"})
    assert job["permissions"]["id-token"] == "write"
    assert "model-registry publish-selection" in publish["run"]
    assert '--git-sha "$GITHUB_SHA"' in publish["run"]


@pytest.mark.parametrize(
    ("plan_result", "catalog_result", "expected"),
    [
        ("success", "success", True),
        ("failure", "success", False),
        ("success", "skipped", False),
        ("success", "failure", False),
    ],
)
def test_check_regressions_runs_after_catalog_and_requires_public_read_url(
    plan_result: str, catalog_result: str, expected: bool
) -> None:
    job = load(WORKFLOW)["jobs"]["check-regressions"]
    check = step(job, "Check new and reused measurements")
    values = {
        "!cancelled()": True,
        "needs.plan.result": plan_result,
        "needs.publish-catalog.result": catalog_result,
    }

    assert set(job["needs"]) == {"select", "plan", "publish-catalog", "benchmark", "benchmark-without-compiles"}
    assert job["permissions"] == {"contents": "read"}
    assert evaluate(job["if"], values) is expected
    assert check["env"] == {
        "REGISTRY_READ_API_URL": "${{ vars.VULCAN_ARTIFACT_REGISTRY_PUBLIC_READ_URL }}",
        "REGRESSION_PROFILES": "${{ needs.plan.outputs.regression_profiles }}",
    }
    assert "scripts/check_onnx_regressions.py" in check["run"]
    assert "REGISTRY_READ_API_URL:?VULCAN_ARTIFACT_REGISTRY_PUBLIC_READ_URL is required" in check["run"]


@pytest.mark.parametrize(
    "event, branch, environment, expected",
    [
        ("push", "main", "production", True),
        ("push", "main", "staging", False),
        ("push", "develop", "production", False),
        ("workflow_dispatch", "main", "production", False),
    ],
)
def test_production_browser_builds_only_for_a_push_to_main_in_production(event, branch, environment, expected) -> None:
    jobs = load(WORKFLOW)["jobs"]
    values = {
        "github.event_name": event,
        "github.ref": f"refs/heads/{branch}",
        "needs.select.outputs.vulcan_environment": environment,
    }

    assert evaluate(jobs["production-portal"]["if"], values) is expected


@pytest.mark.parametrize(
    "attempt, portal, selection, expected",
    [
        (1, "success", "success", True),
        (1, "success", "failure", False),
        (1, "success", "skipped", False),
        (1, "failure", "success", False),
        (1, "skipped", "success", False),
        (2, "success", "success", False),
    ],
)
def test_production_browser_publishes_only_on_the_first_attempt(attempt, portal, selection, expected) -> None:
    job = load(WORKFLOW)["jobs"]["publish-production-model-browser"]
    values = {
        "!cancelled()": True,
        "github.run_attempt": attempt,
        "needs.production-portal.result": portal,
        "needs.publish-selection.result": selection,
    }

    # It reads resolve-vulcan-config's outputs, which are production's because production-portal ran.
    assert set(job["needs"]) == {"production-portal", "resolve-vulcan-config", "publish-selection"}
    # Without it, a release run whose compiles and benchmarks are skipped would skip the deploy.
    assert job["if"].startswith("!cancelled()")
    assert evaluate(job["if"], values) is expected


def test_catalog_snapshot_carries_this_revision_without_build_outputs() -> None:
    job = load(WORKFLOW)["jobs"]["publish-catalog"]
    publish = step(job, "Publish and promote the catalog snapshot")

    assert job["permissions"]["id-token"] == "write"
    assert "model-registry publish-catalog" in publish["run"]
    assert '--git-sha "$GITHUB_SHA"' in publish["run"]
    assert '--base-branches "$BASE_BRANCHES"' in publish["run"]
    assert '--read-api-url "$REGISTRY_READ_API_URL"' in publish["run"]
    # Each build published its own outputs; the snapshot neither downloads nor republishes them.
    assert "--compiled-dir" not in publish["run"]
    assert "--package-dir" not in publish["run"]
    assert "--selected-matrix" not in publish["run"]
    assert all(not item.get("uses", "").startswith("actions/download-artifact") for item in job["steps"])


@pytest.mark.parametrize(
    ("event", "environment", "publishable", "catalog_result", "runner_result", "benchmark_count", "expected"),
    [
        ("push", "staging", "true", "success", "success", "1", True),
        ("workflow_dispatch", "staging", "true", "success", "success", "3", True),
        ("push", "production", "true", "success", "success", "1", True),
        # A feature branch publishes a pending catalog for on-demand candidates only.
        ("push", "staging", "false", "success", "success", "1", False),
        ("push", "staging", "true", "failure", "success", "1", False),
        ("push", "staging", "true", "skipped", "success", "1", False),
        ("push", "staging", "true", "success", "failure", "1", False),
        ("push", "staging", "true", "success", "success", "0", False),
    ],
)
def test_reused_builds_start_benchmarks_once_the_pending_catalog_publishes(
    event,
    environment,
    publishable,
    catalog_result,
    runner_result,
    benchmark_count,
    expected,
) -> None:
    job = load(WORKFLOW)["jobs"]["benchmark"]
    values = {
        "!cancelled()": True,
        "github.event_name": event,
        "needs.initialize-catalog.result": catalog_result,
        "needs.resolve-benchmark-runner.result": runner_result,
        "needs.select.outputs.publishable": publishable,
        "needs.select.outputs.vulcan_environment": environment,
        "needs.plan.outputs.benchmark_count": benchmark_count,
    }

    # The pending catalog already links reused builds, so their benchmarks do not wait for compiles.
    assert job["needs"] == ["select", "plan", "resolve-vulcan-config", "resolve-benchmark-runner", "initialize-catalog"]
    # Without a status function GitHub adds success(), which also requires the
    # indirectly needed jobs and skips reused builds when one of them is skipped.
    assert job["if"].startswith("!cancelled() &&")
    assert evaluate(job["if"], values) is expected


@pytest.mark.parametrize(
    ("environment", "compile_count", "catalog_result", "runner_result", "benchmark_count", "expected"),
    [
        ("staging", "0", "success", "success", "1", True),
        # With compiles, the benchmark job already started them after the pending catalog.
        ("staging", "2", "success", "success", "1", False),
        ("production", "0", "success", "success", "1", True),
        ("staging", "0", "failure", "success", "1", False),
        ("staging", "0", "skipped", "success", "1", False),
        ("staging", "0", "success", "failure", "1", False),
        ("staging", "0", "success", "success", "0", False),
    ],
)
def test_reused_builds_start_benchmarks_after_the_snapshot_when_nothing_compiles(
    environment,
    compile_count,
    catalog_result,
    runner_result,
    benchmark_count,
    expected,
) -> None:
    job = load(WORKFLOW)["jobs"]["benchmark-without-compiles"]
    values = {
        "!cancelled()": True,
        "needs.plan.outputs.compile_count": compile_count,
        "needs.publish-catalog.result": catalog_result,
        "needs.resolve-benchmark-runner.result": runner_result,
        "needs.select.outputs.vulcan_environment": environment,
        "needs.plan.outputs.benchmark_count": benchmark_count,
    }

    assert job["needs"] == ["select", "plan", "resolve-vulcan-config", "resolve-benchmark-runner", "publish-catalog"]
    assert job["if"].startswith("!cancelled() &&")
    assert evaluate(job["if"], values) is expected


@pytest.mark.parametrize("job_id", ["benchmark", "benchmark-without-compiles"])
def test_reused_builds_are_benchmarked_one_call_per_build(job_id) -> None:
    job = load(WORKFLOW)["jobs"][job_id]

    # GitHub prefixes each benchmark job with the batch's name, and the wrapper adds the build's.
    assert job["name"] == f"Benchmark {BATCH_RANGE}"
    assert "runs-on" not in job
    assert job["permissions"] == {"actions": "write", "contents": "read", "id-token": "write"}
    # One build's failed benchmark does not cancel the others.
    assert job["strategy"] == {"fail-fast": "false", "matrix": "${{ fromJSON(needs.plan.outputs.benchmark_batches) }}"}
    assert job["secrets"] == "inherit"
    assert job["with"] == {
        "builds": "${{ toJSON(matrix.builds) }}",
        "environment": "${{ needs.select.outputs.vulcan_environment }}",
        # Each benchmark stages its build from the registry at this catalog revision.
        "source_sha": "${{ github.sha }}",
        "source_branch": "${{ github.ref_name }}",
        **RESOLVED_JSON,
    }


def test_the_run_resolves_one_devkit_runner_for_every_benchmark() -> None:
    jobs, dispatch = load(WORKFLOW)["jobs"], load(BENCHMARK_WORKFLOW)["jobs"]
    resolver, manual = jobs["resolve-benchmark-runner"], dispatch["resolve-benchmark-runner"]

    assert resolver["uses"] == manual["uses"]
    assert jobs["resolve-vulcan-config"]["uses"] == dispatch["resolve-vulcan-config"]["uses"]
    assert "if" not in resolver
    # An orchestrator run and a manual dispatch benchmark a build on the same DevKits.
    assert json.loads(resolver["with"]["runner-labels"]) == json.loads(manual["with"]["runner-labels"])


def test_compile_workflow_benchmark_call_passes_declared_inputs_and_permissions() -> None:
    job = load(BUILD_WORKFLOW)["jobs"]["benchmark"]
    inputs = load(BENCHMARK_WORKFLOW)["on"]["workflow_call"]["inputs"]

    assert job["uses"] == LOCAL_BENCHMARK_WORKFLOW
    assert {name: job["with"][name] for name in RESOLVED_JSON} == {
        name: f"${{{{ inputs.{name} }}}}" for name in RESOLVED_JSON
    }
    assert set(job["with"]) <= set(inputs)
    assert {name for name, value in inputs.items() if value["required"] == "true"} <= set(job["with"])
    assert excess_permissions(job, BENCHMARK_WORKFLOW) == []


@pytest.mark.parametrize("caller", BATCH_WRAPPERS)
def test_each_batch_wrapper_passes_every_input_permission_and_secret_to_one_call_per_build(caller) -> None:
    wrapper_path, target_path, per_build = BATCH_WRAPPERS[caller]
    outer, wrapper, target = load(WORKFLOW)["jobs"][caller], load(wrapper_path), load(target_path)
    [job] = wrapper["jobs"].values()
    wrapper_inputs = wrapper["on"]["workflow_call"]["inputs"]
    target_inputs = target["on"]["workflow_call"]["inputs"]
    passed = set(target_inputs) - set(per_build)

    assert list(wrapper["on"]) == ["workflow_call"]
    assert outer["uses"] == local_workflow(wrapper_path)
    assert job["uses"] == local_workflow(target_path)
    assert outer["name"].endswith(BATCH_RANGE)
    assert job["name"] == BUILD_NAME
    assert outer["with"]["builds"] == "${{ toJSON(matrix.builds) }}"
    assert job["strategy"]["matrix"] == "${{ fromJSON(inputs.builds) }}"
    # One failed build stops neither its own batch nor the others.
    assert outer["strategy"]["fail-fast"] == job["strategy"]["fail-fast"] == "false"
    # Every input of the called workflow reaches it: declared with its type, requirement, and default, and passed
    # through unchanged, including the resolver outputs from the orchestrator.
    assert set(RESOLVED_JSON) <= passed
    assert {name: outer["with"][name] for name in RESOLVED_JSON} == RESOLVED_JSON
    assert set(job["with"]) == set(target_inputs)
    assert {name: job["with"][name] for name in per_build} == per_build
    assert set(wrapper_inputs) == passed | {"builds"}
    assert {name: without_description(wrapper_inputs[name]) for name in passed} == {
        name: without_description(target_inputs[name]) for name in passed
    }
    assert {name: job["with"][name] for name in passed} == {name: f"${{{{ inputs.{name} }}}}" for name in passed}
    assert set(outer["with"]) <= set(wrapper_inputs)
    assert {name for name, value in wrapper_inputs.items() if value["required"] == "true"} <= set(outer["with"])
    # A called job gets at most what its caller grants, and a missing grant fails the whole run at startup.
    assert outer["permissions"] == job["permissions"] == requested_permissions(target_path)
    needs_secrets = any(item.get("secrets") == "inherit" for item in target["jobs"].values())
    assert (outer.get("secrets") == "inherit") == (job.get("secrets") == "inherit") == needs_secrets
    # A concurrency group would cancel waiting batches. Each build publishes on its own, so nothing is output.
    assert "concurrency" not in wrapper and "concurrency" not in job
    assert "outputs" not in wrapper["on"]["workflow_call"] and "outputs" not in job


def test_failed_builds_are_reported_after_the_snapshot(tmp_path: Path) -> None:
    workflow = load(WORKFLOW)
    jobs = workflow["jobs"]
    report = jobs["report-partial-publication"]
    script = REPORT_SCRIPT.read_text(encoding="utf-8")

    assert report["needs"] == ["plan", "compile", "publish-catalog"]
    assert step(report, "List the builds that did not publish")["run"] == (
        'scripts/report_unpublished_builds.sh "$BUILD_COUNT"'
    )
    assert step_index(report, "Check out the trusted revision") < step_index(
        report, "List the builds that did not publish"
    )
    # 100 jobs per page answers HTTP 502 on a full catalog rebuild.
    assert "jobs?per_page=50&filter=latest" in script
    assert "for attempt in 1 2 3" in script
    assert report["if"].startswith("always() &&")
    assert report["permissions"] == {"actions": "read", "contents": "read"}
    # GitHub names a called job "<caller job name> / <called job name>": the batch, then the build.
    assert jobs["compile"]["name"] == f"Compile {BATCH_RANGE}"
    # A build's own jobs are the build workflow's Compile and Publish; its benchmark is a nested call.
    assert [job["name"] for job in load(BUILD_WORKFLOW)["jobs"].values()] == ["Compile", "Publish", "Benchmark"]
    benchmark_names = [job["name"] for job in load(BENCHMARK_WORKFLOW)["jobs"].values()]
    assert benchmark_names == [
        "Resolve Vulcan config",
        "Resolve the benchmark DevKit runner",
        "Queue promoted profiles missing results (excluding text generation)",
        "Stage benchmark input",
        "Benchmark on DevKit",
        "Publish benchmarks to Vulcan",
        "Check model tests and clean up",
    ]

    def job(name: str, conclusion: str) -> dict:
        return {"name": name, "conclusion": conclusion, "html_url": f"https://example.test/{name}"}

    pages = [
        {
            "jobs": [
                job("a/b (p) / Compile", "failure"),
                job("a/b (p) / Publish", "skipped"),
                job("e/f (p) / Publish", "cancelled"),
                job("g/h (p) / Publish", "success"),
                job("i/j (p) / Publish", "failure"),
                job("Publish the catalog at this revision", "failure"),
                # Failed builds in two batches of one run.
                job("Compile 1/2 (a … m) / k/l (p) / Compile", "failure"),
                job("Compile 1/2 (a … m) / k/l (p) / Publish", "skipped"),
                job("Compile 2/2 (n … z) / x/y (p) / Publish", "cancelled"),
                job("Compile 2/2 (n … z) / w/v (p) / Publish", "success"),
                *(job(f"Compile 2/2 (n … z) / w/v (p) / Benchmark / {name}", "failure") for name in benchmark_names),
            ]
        },
        {
            "jobs": [
                # A published build's failed benchmark reports itself; the build's catalog entry is not pending.
                *(job(f"a/b (p) / Benchmark / {name}", "failure") for name in benchmark_names),
                # A reused build's benchmark runs in a batch of the orchestrator's benchmark job.
                *(job(f"Benchmark 1/1 (c … d) / c/d (p) / {name}", "failure") for name in benchmark_names),
            ]
        },
    ]
    # The listing holds two Compile jobs, so a run that selected two builds started them all.
    result, summary = run_report(tmp_path, pages, selected=2)

    assert result.returncode == 1
    listed = [
        line.split("](")[0].removeprefix("- [")
        for line in summary.read_text(encoding="utf-8").splitlines()
        if line.startswith("- [")
    ]
    assert listed == [
        "a/b (p) / Compile",
        "e/f (p) / Publish",
        "i/j (p) / Publish",
        "Compile 1/2 (a … m) / k/l (p) / Compile",
        "Compile 2/2 (n … z) / x/y (p) / Publish",
    ]
    assert "::error::5 model build job(s) did not publish." in result.stdout
    assert "never started" not in result.stdout


def run_report(tmp_path: Path, pages: list[dict], selected: int) -> tuple[subprocess.CompletedProcess, Path]:
    """Run the report step on a run whose job listing is ``pages`` and whose compile job starts ``selected`` builds."""
    if shutil.which("jq") is None:
        pytest.skip("jq is not installed")
    report = step(load(WORKFLOW)["jobs"]["report-partial-publication"], "List the builds that did not publish")
    pages_file = tmp_path / "pages.json"
    pages_file.write_text(json.dumps(pages), encoding="utf-8")
    summary = tmp_path / "summary"
    env = {
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "1",
        "PAGES": str(pages_file),
        "BUILD_COUNT": str(selected),
    }
    return run_step(report, tmp_path, env, {"gh": LATEST_ATTEMPT_GH}), summary


# Answers only a request for the jobs of the run's latest attempt.
LATEST_ATTEMPT_GH = """#!/usr/bin/env bash
case "$*" in
  *"/jobs?per_page=50&filter=latest"*) cat "$PAGES" ;;
  *) echo "unexpected request: $*" >&2; exit 1 ;;
esac
"""


def published(started: int, *, run_attempt: int = 1) -> list[dict]:
    """The job listing of a run whose first ``started`` builds started and published."""
    names = [
        f"Compile 1/1 (m0 … m9) / m{index}/w8a8 (w8a8) / {name}"
        for index in range(started)
        for name in ("Compile", "Publish")
    ]
    return [
        {
            "jobs": [
                {
                    "name": name,
                    "conclusion": "success",
                    "run_attempt": run_attempt,
                    "html_url": "https://example.test",
                }
                for name in names
            ]
        }
    ]


@pytest.mark.parametrize(
    "run_attempt",
    [
        pytest.param(1, id="first-run"),
        # Re-run failed jobs copies each job it does not rerun into the new attempt, so the latest attempt lists
        # every build once with its latest outcome and omits earlier attempt failures.
        pytest.param(2, id="rerun-failed-jobs"),
    ],
)
def test_the_report_passes_when_every_selected_build_published(tmp_path: Path, run_attempt: int) -> None:
    result, summary = run_report(tmp_path, published(3, run_attempt=run_attempt), selected=3)

    assert result.returncode == 0, result.stderr
    assert summary.read_text(encoding="utf-8") == "All selected model builds published.\n"


def test_the_report_fails_when_a_selected_build_never_started(tmp_path: Path) -> None:
    # A compile batch that fails before its builds start lists no job, so only the count of builds shows it.
    result, _ = run_report(tmp_path, published(2), selected=3)

    assert result.returncode == 1
    assert "::error::1 build(s) never started; see the run's annotations." in result.stdout


def test_the_report_fails_when_a_compile_job_is_skipped(tmp_path: Path) -> None:
    pages = [
        {
            "jobs": [
                {
                    "name": "Compile 1/1 (m0 … m0) / m0/w8a8 (w8a8) / Compile",
                    "conclusion": "skipped",
                    "run_attempt": 1,
                    "html_url": "https://example.test",
                }
            ]
        }
    ]

    result, _ = run_report(tmp_path, pages, selected=1)

    assert result.returncode == 1
    assert "::error::1 model build job(s) did not publish." in result.stdout


@pytest.mark.parametrize(
    ("compile_result", "expected"),
    [("success", True), ("failure", True), ("cancelled", True), ("skipped", False)],
)
def test_the_report_runs_only_when_compile_was_not_skipped(compile_result: str, expected: bool) -> None:
    condition = load(WORKFLOW)["jobs"]["report-partial-publication"]["if"]
    assert (
        evaluate(
            condition,
            {
                "always()": True,
                "needs.plan.result": "success",
                "needs.plan.outputs.compile_count": "3",
                "needs.compile.result": compile_result,
            },
        )
        is expected
    )


# Reusable build workflow: compile on the self-hosted compiler


def test_compile_job_requests_authorized_runner_labels() -> None:
    runs_on = load(BUILD_WORKFLOW)["jobs"]["compile"]["runs-on"]

    assert {"self-hosted", "model-compiler", "${{ inputs.runner_environment }}"} <= set(runs_on)
    assert "${{ fromJSON(inputs.entry).runner_class }}" in runs_on
    assert "model-id-${{ fromJSON(inputs.entry).model_id }}" in runs_on
    assert "build-profile-id-${{ fromJSON(inputs.entry).build_profile_id }}" in runs_on
    assert "component-id-${{ fromJSON(inputs.entry).component_id }}" in runs_on
    assert all(not label.startswith("variant-id-") for label in runs_on)


def test_self_hosted_compile_holds_no_publication_credentials() -> None:
    compile_job = load(BUILD_WORKFLOW)["jobs"]["compile"]
    text = yaml.safe_dump(compile_job)

    assert compile_job["permissions"] == {"contents": "read", "id-token": "write"}
    credentials = step(compile_job, "Configure read-only conversion registry credentials")
    assert credentials["if"] == "${{ inputs.conversion_sources != '{}' }}"
    assert credentials["with"]["output-env-credentials"] == "false"
    assert credentials["with"]["output-credentials"] == "true"
    compile_env = step(compile_job, "Compile the invocation with its model's compile script")["env"]
    assert set(compile_env) == {
        "MODEL_REGISTRY_READ_AWS_ACCESS_KEY_ID",
        "MODEL_REGISTRY_READ_AWS_SECRET_ACCESS_KEY",
        "MODEL_REGISTRY_READ_AWS_SESSION_TOKEN",
    }
    policy = json.loads(credentials["with"]["inline-session-policy"])
    assert policy["Statement"] == [
        {
            "Effect": "Allow",
            "Action": "execute-api:Invoke",
            "Resource": "arn:aws:execute-api:${{ inputs.aws_region }}:*:*/*/GET/v1/runs/*/artifacts/onnx",
        }
    ]
    assert compile_job["env"]["MODEL_REGISTRY_IAM_READ_API_URL"] == ("${{ vars.VULCAN_ARTIFACT_REGISTRY_API_URL }}")
    assert "${{ secrets." not in text
    for item in compile_job["steps"]:
        run = item.get("run", "")
        assert "model-registry publish" not in run
        assert "model_registry publish" not in run
        assert "gh workflow run" not in run


def test_conversion_fetch_steps_receive_isolated_reader_credentials() -> None:
    compile_job = load(BUILD_WORKFLOW)["jobs"]["compile"]
    for name, reader in (
        ("Compile the invocation with its model's compile script", "conversion-reader"),
        ("Verify every MPK and record its provenance", "conversion-verification-reader"),
    ):
        expected = {
            "MODEL_REGISTRY_READ_AWS_ACCESS_KEY_ID": "${{ steps." + reader + ".outputs.aws-access-key-id }}",
            "MODEL_REGISTRY_READ_AWS_SECRET_ACCESS_KEY": "${{ steps." + reader + ".outputs.aws-secret-access-key }}",
            "MODEL_REGISTRY_READ_AWS_SESSION_TOKEN": "${{ steps." + reader + ".outputs.aws-session-token }}",
        }
        assert step(compile_job, name).get("env", {}) == expected
    # Dataset downloads must keep the runner's default AWS credential chain.
    upload = step(compile_job, "Upload compiler output privately")
    assert upload["env"]["AWS_SESSION_TOKEN"] == "${{ steps.transfer.outputs.aws-session-token }}"
    for env in [compile_job["env"], *(item.get("env", {}) for item in compile_job["steps"] if item != upload)]:
        assert not {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"} & env.keys()


def test_verification_refreshes_the_restricted_reader_after_compilation() -> None:
    job = load(BUILD_WORKFLOW)["jobs"]["compile"]
    initial = step(job, "Configure read-only conversion registry credentials")
    refresh_name = "Refresh read-only conversion registry credentials for verification"
    refresh = step(job, refresh_name)

    # A six-hour compilation must not leave verification using the original one-hour session.
    assert job["timeout-minutes"] == "360"
    assert refresh["id"] == "conversion-verification-reader"
    assert refresh["if"] == initial["if"]
    assert refresh["uses"] == initial["uses"]
    assert {key: value for key, value in refresh["with"].items() if key != "role-session-name"} == {
        key: value for key, value in initial["with"].items() if key != "role-session-name"
    }
    assert refresh["with"]["role-session-name"] == "models-conversion-verifier-${{ github.run_id }}"
    compilation_index = step_index(job, "Compile the invocation with its model's compile script")
    assert step_index(job, refresh_name) == compilation_index + 1
    assert step_index(job, "Verify every MPK and record its provenance") == step_index(job, refresh_name) + 1


def test_compile_script_runs_in_activated_model_compiler_shell() -> None:
    compile_job = load(BUILD_WORKFLOW)["jobs"]["compile"]
    script = step(compile_job, "Compile the invocation with its model's compile script")["run"]

    assert "bash --noprofile --norc" in script
    assert "source /etc/profile.d/vulcan-model-compiler.sh" in script
    assert "type activate-model-compiler" in script
    assert "command -v mla-masm" in script
    assert compile_job["env"]["COMPILE_RUNNER"] == (
        "${{ fromJSON(inputs.entry).runner_script || 'scripts/run_model_compilation.sh' }}"
    )
    assert script.index("activate-model-compiler") < script.index('"$COMPILE_RUNNER"')
    assert '"$COMPILE_RUNNER" "$MODEL_DIR" "$BUILD_PROFILE_ID" "$COMPILE_INVOCATION_ID" "$ARTIFACT_ROOT"' in script
    order = [
        step_index(compile_job, name)
        for name in (
            "Check out the trusted revision",
            "Verify the pinned Model Compiler environment",
            "Install dataset-registry from the main branch artifact",
            "Install shared registry tooling outside the read-only compiler image",
            "Install pytest for the model's compile tests",
            "Compile the invocation with its model's compile script",
            "Verify every MPK and record its provenance",
            "Test the build with its model's compile tests",
            "Upload compiler output privately",
        )
    ]
    assert order == sorted(order)


def test_compile_tests_check_the_build_before_its_publication() -> None:
    workflow = load(BUILD_WORKFLOW)
    compile_job = workflow["jobs"]["compile"]
    script = step(compile_job, "Test the build with its model's compile tests")["run"]

    assert step_index(compile_job, "Test the build with its model's compile tests") < step_index(
        compile_job, "Upload compiler output privately"
    )
    assert not any(item.get("uses", "").startswith("actions/upload-artifact") for item in compile_job["steps"])
    assert "if" not in step(compile_job, "Upload compiler output privately")
    assert workflow["jobs"]["publish"]["needs"] == "compile"
    # pytest is installed before compiling, and only the test step puts it on PYTHONPATH.
    install = step(compile_job, "Install pytest for the model's compile tests")["run"]
    assert '--target "$RUNNER_TEMP/model-test-tools"' in install
    assert "GITHUB_ENV" not in install
    assert "pip install" not in script
    assert 'PYTHONPATH="$RUNNER_TEMP/model-test-tools' in script
    assert 'scripts/run_model_tests.sh compile "$MODEL_DIR" "$PROFILE_OUTPUT_DIR"' in script


def test_sima_cli_install_retries_only_transient_package_manager_lock_failures() -> None:
    script = step(load(BUILD_WORKFLOW)["jobs"]["compile"], "Install dataset-registry from the main branch artifact")[
        "run"
    ]

    assert "for attempt in 1 2 3" in script
    assert "Unable to acquire the dpkg frontend lock" in script
    assert "Could not get lock .*(apt|dpkg)" in script
    assert "attempt == 3" in script
    assert "non-retryable error" in script
    assert 'sleep "$delay"' in script


def test_compile_worker_installs_main_dataset_registry_artifact() -> None:
    install = step(load(BUILD_WORKFLOW)["jobs"]["compile"], "Install dataset-registry from the main branch artifact")

    assert install["env"]["DATASET_REGISTRY_ENVIRONMENT"] == "${{ inputs.vulcan_environment }}"
    assert "dataset/dataset-registry@main:latest" in install["run"]
    assert "--download-only" in install["run"]
    assert "sima_neat_dataset_registry-*.whl" in install["run"]
    assert '--target "$dataset_tools"' in install["run"]
    assert '"$MODEL_COMPILER_PYTHON" -m dataset_registry --version' in install["run"]


def test_registry_tool_install_does_not_replace_compiler_dependencies() -> None:
    script = step(
        load(BUILD_WORKFLOW)["jobs"]["compile"], "Install shared registry tooling outside the read-only compiler image"
    )["run"]

    assert "--no-deps" in script
    assert "--target" in script
    assert "import certifi, jsonschema, yaml" in script


def test_every_component_mpk_records_runner_and_input_provenance() -> None:
    compile_job = load(BUILD_WORKFLOW)["jobs"]["compile"]
    verify = step(compile_job, "Verify every MPK and record its provenance")["run"]

    assert compile_job["env"]["COMPONENT_IDS"] == "${{ join(fromJSON(inputs.entry).component_ids, ',') }}"
    assert compile_job["env"]["RUNNER_CLASS"] == "${{ fromJSON(inputs.entry).runner_class }}"
    assert compile_job["env"]["RUNNER_APPROVAL_SPEC_REVISION"] == (
        "${{ fromJSON(inputs.entry).runner_approval_spec_revision }}"
    )
    assert 'for component in "${components[@]}"' in verify
    assert compile_job["env"]["RUNNER_APPROVAL_ID"] == "${{ fromJSON(inputs.entry).runner_approval_id }}"
    assert 'verify-artifact "$PROFILE_OUTPUT_DIR/$component"' in verify
    for option in (
        "--write-manifest",
        "--source-sha256",
        "--calibration-sha256",
        "--compile-fingerprint",
        "--requested-runner-class",
        "--runner-class",
        "--runner-approval-id",
        "--runner-approval-spec-revision",
    ):
        assert option in verify


# Reusable build workflow: publication and retained outputs


@pytest.mark.parametrize("runner_script", ["scripts/run_model_compilation.sh", "scripts/run_llima_compilation.sh"])
@pytest.mark.parametrize("runner_environment", ["vulcan-stg", "vulcan-production"])
def test_build_publication_runner_and_steps(runner_script: str, runner_environment: str) -> None:
    jobs = load(BUILD_WORKFLOW)["jobs"]
    compile_job, publish = jobs["compile"], jobs["publish"]
    upload = step(compile_job, "Upload compiler output privately")
    download = step(publish, "Download this compiler output")

    assert publish["needs"] == "compile"
    assert publish["if"] == (
        "${{ !fromJSON(inputs.entry).build_on_demand || "
        "fromJSON(inputs.entry).runner_script == 'scripts/run_llima_compilation.sh' }}"
    )
    runner = evaluate(
        publish["runs-on"].removeprefix("${{").removesuffix("}}"),
        {
            "fromJSON(inputs.entry).runner_script": runner_script,
            "inputs.runner_environment": runner_environment,
        },
    )
    assert runner == (
        ["self-hosted", "linux", "arm64", runner_environment, "ubuntu", "default"]
        if runner_script == "scripts/run_llima_compilation.sh"
        else "ubuntu-latest"
    )
    assert publish["permissions"] == {"actions": "write", "contents": "read", "id-token": "write"}
    assert publish["outputs"] == {"package_count": "${{ steps.packages.outputs.count }}"}
    assert "compiler_transfer upload" in upload["run"]
    assert "compiler_transfer download" in download["run"]
    assert "if" not in download
    assert "continue-on-error" not in download
    verify = step(publish, "Verify the complete component set")["run"]
    assert "validate-compile-outputs" in verify
    assert "compile-result.json" in verify
    credentials = step(publish, "Configure artifact-registry publisher credentials")
    assert credentials["with"]["role-to-assume"] == (
        "${{ github.ref == 'refs/heads/develop' && vars.VULCAN_ARTIFACT_REGISTRY_DEVELOP_PUBLISHER_ROLE_ARN "
        "|| vars.VULCAN_ARTIFACT_REGISTRY_PUBLISHER_ROLE_ARN }}"
    )
    assert "model-registry publish" in step(publish, "Publish the complete component set")["run"]
    order = [
        step_index(publish, name)
        for name in (
            "Configure artifact-registry publisher credentials",
            "Download this compiler output",
            "Verify the complete component set",
            "Publish the complete component set",
            "Assemble the packages this build completes",
            "Publish the finalized packages",
            "Publish this build in the catalog",
        )
    ]
    assert order == sorted(order)


def test_no_model_file_reaches_the_benchmark_through_an_actions_artifact() -> None:
    workflow = load(BUILD_WORKFLOW)
    publish = workflow["jobs"]["publish"]
    uploads = [item for item in publish["steps"] if item.get("uses", "").startswith("actions/upload-artifact")]

    # The benchmark stages the build from the registry catalog this job publishes, so the job retains only the
    # candidate receipts an on-demand rerun resumes from.
    assert [item["name"] for item in uploads] == ["Retain candidate publication receipts"]
    assert all('"_compiled/$receipt"' not in item.get("run", "") for item in publish["steps"])
    assert "compiled-model-" not in BUILD_WORKFLOW.read_text(encoding="utf-8")
    assert "source_run_id" not in workflow["jobs"]["benchmark"]["with"]


@pytest.mark.parametrize(
    ("publishable", "on_demand", "packages", "environment", "target", "stages", "expected"),
    [
        (True, False, "1", "staging", "modalix", "performanceaccuracy", True),
        (True, False, "1", "staging", "modalix", "accuracy", True),
        (True, False, "1", "staging", "modalix", "", False),
        (True, False, "1", "production", "modalix", "performance", True),
        (True, False, "1", "staging", "davinci", "performance", False),
        # A benchmark runs under the profile's published package.
        (False, False, "1", "staging", "modalix", "performance", False),
        (True, True, "1", "staging", "modalix", "performance", False),
        (True, False, "0", "staging", "modalix", "performance", False),
    ],
)
def test_new_builds_start_only_their_applicable_benchmarks(
    publishable, on_demand, packages, environment, target, stages, expected
) -> None:
    benchmark = load(BUILD_WORKFLOW)["jobs"]["benchmark"]
    values = {
        "inputs.publishable": publishable,
        "fromJSON(inputs.entry).build_on_demand": on_demand,
        "needs.publish.outputs.package_count": packages,
        "inputs.vulcan_environment": environment,
        "fromJSON(inputs.entry).target": target,
        "join(fromJSON(inputs.entry).stages, '')": stages,
    }

    assert evaluate(benchmark["if"], values) is expected


def test_new_build_benchmarks_its_own_compile_output() -> None:
    workflow = load(BUILD_WORKFLOW)
    benchmark = workflow["jobs"]["benchmark"]

    # It starts once this build publishes, while other builds may still compile.
    assert benchmark["needs"] == "publish"
    assert benchmark["name"] == "Benchmark"
    assert benchmark["uses"] == LOCAL_BENCHMARK_WORKFLOW
    assert "runs-on" not in benchmark
    assert benchmark["permissions"] == {"actions": "write", "contents": "read", "id-token": "write"}
    assert benchmark["secrets"] == "inherit"
    assert benchmark["with"] == {
        "environment": "${{ inputs.vulcan_environment }}",
        # The benchmark stages this build from the catalog the publish job wrote at this revision.
        "source_sha": "${{ github.sha }}",
        "source_branch": "${{ github.ref_name }}",
        "model_id": "${{ fromJSON(inputs.entry).model_id }}",
        "build_profile_id": "${{ fromJSON(inputs.entry).build_profile_id }}",
        "compile_invocation_id": "${{ fromJSON(inputs.entry).compile_invocation_id }}",
        "stages": "${{ join(fromJSON(inputs.entry).stages, ',') }}",
        "vulcan_config": "${{ inputs.vulcan_config }}",
        "devkit_runner": "${{ inputs.devkit_runner }}",
    }
    inputs = workflow["on"]["workflow_call"]["inputs"]
    for name in ("vulcan_config", "devkit_runner"):
        assert (inputs[name]["required"], inputs[name]["type"]) == ("true", "string")


def test_native_candidates_finalize_and_select_in_the_existing_publish_job() -> None:
    publish = load(BUILD_WORKFLOW)["jobs"]["publish"]
    assemble = step(publish, "Assemble the packages this build completes")
    packages = step(publish, "Publish the finalized packages")
    catalog = step(publish, "Publish this build in the catalog")

    finalize = step(publish, "Publish and finalize the complete candidate")
    select = step(publish, "Publish this candidate in the feature-branch catalog")
    assert finalize["if"] == "fromJSON(inputs.entry).build_on_demand"
    assert "model-registry publish-candidate --repository . --dist-dir _compiled" in finalize["run"]
    assert "model-registry publish-branch-deployment --candidate _candidate/candidate.json" in select["run"]
    assert step_index(publish, finalize["name"]) < step_index(publish, select["name"])
    assert "inputs.publishable" not in select["if"]
    for branch in ("develop", "main", "master"):
        assert f"github.ref != 'refs/heads/{branch}'" in select["if"]
    assert step(publish, "Publish the complete component set")["if"] == "${{ !fromJSON(inputs.entry).build_on_demand }}"
    assert assemble["if"] == "inputs.publishable && !fromJSON(inputs.entry).build_on_demand"
    assert "--all" in assemble["run"]
    assert packages["if"] == (
        "inputs.publishable && !fromJSON(inputs.entry).build_on_demand && steps.packages.outputs.count != '0'"
    )
    assert "model-registry publish-package" in packages["run"]
    assert catalog["if"] == "inputs.publishable && !fromJSON(inputs.entry).build_on_demand"
    assert "--compiled-dir _compiled" in catalog["run"]
    assert '--base-branches "$BASE_BRANCHES"' in catalog["run"]


def test_candidates_join_every_invocation_and_never_promote_catalog() -> None:
    job = load(WORKFLOW)["jobs"]["publish-candidates"]
    assert "compile" in job["needs"]
    for result, cancelled, expected in (
        ("success", False, True),
        ("failure", False, True),
        ("skipped", False, False),
        ("cancelled", False, False),
        ("failure", True, False),
    ):
        assert (
            evaluate(
                job["if"],
                {
                    "cancelled()": cancelled,
                    "needs.plan.outputs.candidate_count": "2",
                    "needs.compile.result": result,
                },
            )
            is expected
        )
    assert job["runs-on"] == "ubuntu-latest"
    assert job["environment"] == "${{ needs.select.outputs.vulcan_environment }}"
    steps = job["steps"]
    collect = step(job, "Collect compiler invocations privately")
    assert "compiler_transfer collect" in collect["run"]
    assert "if" not in collect
    assert collect["env"]["INVOCATIONS"] == "${{ toJSON(matrix.invocations) }}"
    assert "compiler-output-" not in yaml.safe_dump(steps)
    text = "\n".join(item.get("run", "") for item in steps)
    assert "model-registry publish-candidate" in text
    assert "model-registry publish-branch-deployment" in text
    assert "publish-catalog" not in text
    assert "--summary" in text


def test_concurrent_builds_retry_catalog_snapshot_conflicts() -> None:
    catalog = step(load(BUILD_WORKFLOW)["jobs"]["publish"], "Publish this build in the catalog")["run"]

    # publish-catalog retries the conflict in process; the shell loop only gives it a second run.
    assert "for attempt in 1 2; do" in catalog
    assert "grep -q 'catalog_snapshot_conflict'" in catalog
    assert "(( attempt == 2 ))" in catalog
    assert "ceiling=$(( 2 ** attempt > 30 ? 30 : 2 ** attempt ))" in catalog
    assert 'sleep "$(( 1 + RANDOM % ceiling ))"' in catalog


# Scripts the workflows invoke


def test_directly_invoked_scripts_exist_and_are_executable() -> None:
    texts = "\n".join(path.read_text(encoding="utf-8") for path in WORKFLOWS.glob("*.yml"))
    scripts = sorted(set(re.findall(r"(?<![\w/])scripts/[\w.-]+\.sh", texts)))

    assert "scripts/run_model_compilation.sh" in scripts
    for script in scripts:
        path = ROOT / script
        assert path.is_file(), script
        assert os.access(path, os.X_OK), f"{script} is not executable"


FAKE_REGISTRY_PYTHON = """#!/usr/bin/env bash
if [[ "$1" == "-m" && "$2" == "model_registry" ]]; then
  case "$3" in
    matrix) echo '{"include": [{"compile_invocation_id": "model", "component_ids": ["model"]}]}' ;;
    fetch) printf '%s\\n' "$FETCH_JSON" ;;
    fetch-calibration | fetch-fidelity-dataset) echo '{"path": "/datasets/coco"}' ;;
  esac
  exit 0
fi
exec python3 "$@"
"""

# Like the RF-DETR and YOLO recipes, refuse an output directory that already exists.
STRICT_RECIPE = """import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, required=True)
args, _ = parser.parse_known_args()
if args.output_dir.exists():
    raise FileExistsError(f"output directory already exists: {args.output_dir}")
args.output_dir.mkdir(parents=True)
(args.output_dir / "compile-outputs.json").write_text("{}")
"""


def test_compile_runner_leaves_the_output_directory_to_the_recipe(tmp_path: Path) -> None:
    model_dir = tmp_path / "repository" / "models" / "alpha"
    (model_dir / "scripts").mkdir(parents=True)
    (model_dir / "scripts" / "compile.py").write_text(STRICT_RECIPE, encoding="utf-8")
    python = tmp_path / "python"
    python.write_text(FAKE_REGISTRY_PYTHON, encoding="utf-8")
    python.chmod(0o755)
    output_root = tmp_path / "output"
    stale = output_root / "alpha" / "fixture" / "stale.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")

    subprocess.run(
        [ROOT / "scripts" / "run_model_compilation.sh", model_dir, "fixture", "model", output_root],
        check=True,
        env={
            **os.environ,
            "MODEL_COMPILER_PYTHON": str(python),
            "MODEL_REGISTRY_CACHE_DIR": str(tmp_path / "cache"),
            "FETCH_JSON": json.dumps({"path": "/sources/model.onnx", "paths": ["/sources/model.onnx"]}),
        },
    )

    assert sorted(path.name for path in stale.parent.iterdir()) == ["compile-outputs.json", "compile-timing.json"]


@pytest.mark.parametrize("helpers_match", [True, False])
def test_compile_runner_keeps_the_earlier_build_when_the_recipe_cannot_import(
    tmp_path: Path, helpers_match: bool
) -> None:
    model_dir = tmp_path / "repository" / "models" / "alpha"
    (model_dir / "scripts").mkdir(parents=True)
    recipe = "from model_utils.compile import compiler_log_level\n" + STRICT_RECIPE
    (model_dir / "scripts" / "compile.py").write_text(recipe, encoding="utf-8")
    # The installed helpers, outdated when they lack model_utils.compile.
    installed = tmp_path / "site" / "model_utils"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text('"""Shared helpers."""\n', encoding="utf-8")
    if helpers_match:
        (installed / "compile.py").write_text("def compiler_log_level():\n    return 20\n", encoding="utf-8")
    python = tmp_path / "python"
    python.write_text(FAKE_REGISTRY_PYTHON, encoding="utf-8")
    python.chmod(0o755)
    output_root = tmp_path / "output"
    earlier = output_root / "alpha" / "fixture" / "earlier.json"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("{}", encoding="utf-8")

    result = subprocess.run(
        [ROOT / "scripts" / "run_model_compilation.sh", model_dir, "fixture", "model", output_root],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(installed.parent),
            "MODEL_COMPILER_PYTHON": str(python),
            "MODEL_REGISTRY_CACHE_DIR": str(tmp_path / "cache"),
            "FETCH_JSON": json.dumps({"path": "/sources/model.onnx", "paths": ["/sources/model.onnx"]}),
        },
    )

    built = sorted(path.name for path in earlier.parent.glob("*"))
    if helpers_match:
        assert result.returncode == 0, result.stderr
        assert built == ["compile-outputs.json", "compile-timing.json"]
    else:
        assert result.returncode != 0
        assert "model_utils.compile" in result.stderr
        assert built == ["earlier.json"]


# Records the --model files it receives, like a recipe reading several conversion outputs.
RECORDING_RECIPE = """import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", action="append")
parser.add_argument("--output-dir", type=Path, required=True)
args, _ = parser.parse_known_args()
args.output_dir.mkdir(parents=True)
(args.output_dir / "compile-outputs.json").write_text(json.dumps(args.model))
"""


@pytest.mark.parametrize("names", [["model.onnx"], ["backbone.onnx", "decoder.onnx"]])
def test_compile_runner_passes_one_model_per_fetched_path(tmp_path: Path, names: list[str]) -> None:
    model_dir = tmp_path / "repository" / "models" / "alpha"
    (model_dir / "scripts").mkdir(parents=True)
    (model_dir / "scripts" / "compile.py").write_text(RECORDING_RECIPE, encoding="utf-8")
    python = tmp_path / "python"
    cache = tmp_path / "cache, with spaces\nand a newline"
    paths = [str(cache / name) for name in names]
    python.write_text(FAKE_REGISTRY_PYTHON, encoding="utf-8")
    python.chmod(0o755)
    output_root = tmp_path / "output"

    subprocess.run(
        [ROOT / "scripts" / "run_model_compilation.sh", model_dir, "fixture", "model", output_root],
        check=True,
        env={
            **os.environ,
            "MODEL_COMPILER_PYTHON": str(python),
            "MODEL_REGISTRY_CACHE_DIR": str(cache),
            "FETCH_JSON": json.dumps({"path": paths[0], "paths": paths}),
        },
    )

    received = json.loads((output_root / "alpha" / "fixture" / "compile-outputs.json").read_text(encoding="utf-8"))
    assert received == paths


def test_resnet_recipe_is_python_and_uses_the_standard_cli_contract() -> None:
    recipe = ast.parse((ROOT / "models" / "resnet_50" / "scripts" / "compile.py").read_text(encoding="utf-8"))
    imported = {
        (node.module, alias.name)
        for node in ast.walk(recipe)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    # The recipe's command line is the shared parser's.
    parser = ast.parse((ROOT / "tools" / "model_utils" / "compile.py").read_text(encoding="utf-8"))
    option_strings = {
        value.value
        for node in ast.walk(parser)
        if isinstance(node, ast.Call)
        for value in node.args
        if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.startswith("--")
    }
    assert ("model_utils.compile", "parse_arguments") in imported
    assert {"--model", "--output-dir", "--build-profile", "--dataset"} <= option_strings
    assert "--accuracy-samples" not in option_strings
    assert "--accuracy-workers" not in option_strings


def test_compile_dataset_mirror_uses_the_selected_environment_config() -> None:
    caller = load(WORKFLOW)["jobs"]["compile"]
    build = load(BUILD_WORKFLOW)
    assert caller["with"]["dataset_bucket"] == "${{ needs.resolve-vulcan-config.outputs.dataset_bucket }}"
    assert build["on"]["workflow_call"]["inputs"]["dataset_bucket"]["required"] == "true"
    assert build["jobs"]["compile"]["env"]["SIMA_DATASET_S3_URI"] == "s3://${{ inputs.dataset_bucket }}"


def test_on_demand_planner_does_not_restrict_the_selected_environment() -> None:
    plan = PLAN_SCRIPT.read_text(encoding="utf-8")
    assert '"$VULCAN_ENVIRONMENT" != "staging"' not in plan
    assert "enabled only in staging" not in plan
    assert "--include-on-demand" in plan


@pytest.mark.parametrize(
    "environment,public_url",
    [
        ("production", ""),
        ("production", "https://public.example.test"),
        ("staging", "https://public.example.test"),
    ],
)
def test_mpk_candidate_selects_its_branch_with_private_or_public_registry_reads(
    tmp_path,
    monkeypatch,
    environment,
    public_url,
):
    from model_registry import fetch, registry
    from model_registry.candidates import publish_branch_deployment

    private_url = "https://private.example.test"
    values = {
        "vars.VULCAN_ARTIFACT_REGISTRY_API_URL": private_url,
        "vars.VULCAN_ARTIFACT_REGISTRY_PUBLIC_READ_URL": public_url,
        "needs.select.outputs.vulcan_environment": environment,
    }
    job_env = load(WORKFLOW)["jobs"]["publish-candidates"]["env"]
    read_url = evaluate(job_env["REGISTRY_READ_API_URL"][3:-3], values)
    iam_url = evaluate(job_env["MODEL_REGISTRY_IAM_READ_API_URL"][3:-3], values)
    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", iam_url)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    reads, writes = [], []
    catalog = {"catalog": {"canonical_sha256": "b" * 64, "document": {"models": []}}}

    def signed(client, method, path, body, key):
        assert method == "GET" and body is None
        reads.append(("signed", client.api_url + path))
        return catalog

    def unsigned(request, timeout):
        reads.append(("public", request.full_url))
        return io.BytesIO(json.dumps(catalog).encode())

    monkeypatch.setattr(registry.SigV4RegistryClient, "_curl_request", signed)
    monkeypatch.setattr(fetch, "urlopen", unsigned)
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(
            {
                "deployment_id": "11111111-1111-4111-8111-111111111111",
                "manifest_digest": "a" * 64,
                "git_ref": "refs/heads/feature/mpk-model",
                "state": "finalized",
            }
        )
    )

    def write(method, path, body, key):
        assert method == "POST" and path.endswith("/branch-deployments")
        assert body["expected_snapshot"] == "b" * 64
        assert body["git_ref"] == "refs/heads/feature/mpk-model"
        writes.append(body)
        return {"selection": {"deployment_id": body["deployment_id"]}, "result_snapshot": "c" * 64}

    result = publish_branch_deployment(
        candidate,
        api_url=private_url,
        read_api_url=read_url,
        aws_region="us-west-2",
        request=write,
    )
    assert len(reads) == len(writes) == 1
    assert reads[0][0] == ("signed" if environment == "production" and not public_url else "public")
    assert reads[0][1].startswith((public_url or private_url) + "/v1/")
    assert result["selection"]["deployment_id"] == json.loads(candidate.read_text())["deployment_id"]
    assert json.loads((tmp_path / "branch-publication.json").read_text()) == result
