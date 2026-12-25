import subprocess
from pathlib import Path

import pytest
import yaml
from model_registry import registry
from model_registry.errors import ValidationError
from model_registry.registry import publish_catalog, remote_branch_head, require_catalog_head

CURRENT = "c" * 40
OLDER = "a" * 40


def test_head_check_refuses_an_older_develop_revision() -> None:
    with pytest.raises(ValidationError, match=f"develop is now at {CURRENT}"):
        require_catalog_head("develop", OLDER, lambda branch: CURRENT)
    require_catalog_head("develop", CURRENT.upper(), lambda branch: CURRENT)


def test_head_check_only_guards_develop() -> None:
    def unreachable(branch):
        raise AssertionError(f"read the {branch} head")

    for branch in ("main", "feature/x", "develop-old"):
        require_catalog_head(branch, OLDER, unreachable)


def test_remote_head_reads_the_branch_from_github(monkeypatch) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=f"{CURRENT.upper()}\trefs/heads/develop\n", stderr="")

    monkeypatch.setattr(registry.subprocess, "run", run)
    assert remote_branch_head("develop") == CURRENT
    assert calls == [["git", "ls-remote", "--exit-code", "https://github.com/sima-neat/models", "refs/heads/develop"]]


@pytest.mark.parametrize(
    "outcome",
    [
        subprocess.CalledProcessError(2, "git"),
        subprocess.TimeoutExpired("git", 60),
        OSError("git not found"),
        "",
        "not-a-sha\trefs/heads/develop\n",
    ],
)
def test_remote_head_fails_closed(monkeypatch, outcome) -> None:
    def run(command, **kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        return subprocess.CompletedProcess(command, 0, stdout=outcome, stderr="")

    monkeypatch.setattr(registry.subprocess, "run", run)
    with pytest.raises(ValidationError):
        remote_branch_head("develop")


def _publish(monkeypatch, catalog_revision, git_sha, **options):
    monkeypatch.setattr(registry, "load_models", lambda root: {})
    monkeypatch.setattr(registry, "_head_matrix", lambda *args: [])
    target = {"catalog_revision": catalog_revision, "canonical_sha256": "0" * 64, "document": {"models": []}}
    monkeypatch.setattr(registry, "read_catalog_sources", lambda *args: (target, [target["document"]]))

    def request(*args):
        raise AssertionError("posted a snapshot")

    return publish_catalog(
        repository=".",
        api_url="https://registry.example.invalid",
        read_api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        branch="develop",
        git_sha=git_sha,
        request=request,
        read_request=lambda url: {},
        branch_head=lambda branch: CURRENT,
        **options,
    )


def test_a_delayed_develop_run_cannot_initialize_over_the_current_catalog(monkeypatch) -> None:
    # The current catalog holds a license correction made in CURRENT; a re-run of OLDER would undo it.
    with pytest.raises(ValidationError, match="refusing to initialize the develop catalog"):
        _publish(monkeypatch, CURRENT, OLDER)


def test_a_delayed_develop_run_uploads_no_documentation(monkeypatch) -> None:
    current = {"catalog_revision": CURRENT}
    monkeypatch.setattr(registry, "read_current_catalog", lambda *args: (current, {"models": []}))

    def upload(**kwargs):
        raise AssertionError("uploaded documentation")

    monkeypatch.setattr(registry, "publish_model_documentation", upload)
    with pytest.raises(ValidationError, match="refusing to initialize the develop catalog"):
        _publish(monkeypatch, CURRENT, OLDER, bucket="artifacts", environment="staging")


def test_the_head_run_still_initializes(monkeypatch) -> None:
    # It gets past the head check and reaches the snapshot it would post.
    with pytest.raises(AssertionError, match="posted a snapshot"):
        _publish(monkeypatch, OLDER, CURRENT)


DEVELOP_ROLE = (
    "${{ github.ref == 'refs/heads/develop' && vars.VULCAN_ARTIFACT_REGISTRY_DEVELOP_PUBLISHER_ROLE_ARN "
    "|| vars.VULCAN_ARTIFACT_REGISTRY_PUBLISHER_ROLE_ARN }}"
)


@pytest.mark.parametrize(
    "workflow",
    [
        "vulcan-model-orchestrator.yml",
        "vulcan-model-compile.yml",
    ],
)
def test_catalog_writers_assume_the_develop_publisher_role(workflow) -> None:
    # These workflows run publish-catalog. Only the develop role may update the develop catalog once Vulcan
    # enforces restricted downloads. Until the variable is set, the expression falls back to the shared role.
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / workflow
    roles = [
        step["with"]["role-to-assume"]
        for job in yaml.safe_load(path.read_text())["jobs"].values()
        for step in job.get("steps", [])
        if "PUBLISHER_ROLE_ARN" in str(step.get("with", {}).get("role-to-assume", ""))
    ]
    assert roles and set(roles) == {DEVELOP_ROLE}


def test_the_promotion_report_assumes_the_develop_publisher_role() -> None:
    # The report job refreshes benchmark references with a catalog snapshot write; the other jobs
    # call only the promotion API, which accepts any publisher role of the repository.
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "model-promotion.yml"
    jobs = yaml.safe_load(path.read_text())["jobs"]
    roles = {
        name: step["with"]["role-to-assume"]
        for name, job in jobs.items()
        for step in job.get("steps", [])
        if "configure-aws-credentials" in step.get("uses", "")
    }
    assert roles["report"] == DEVELOP_ROLE
    assert roles["prepare"] == roles["request"] == "${{ vars.VULCAN_ARTIFACT_REGISTRY_PUBLISHER_ROLE_ARN }}"
    assert roles["approve"] == "${{ vars.VULCAN_ARTIFACT_REGISTRY_PROMOTION_ROLE_ARN }}"


@pytest.mark.parametrize("workflow", ["vulcan-model-benchmarking.yml", "vulcan-model-convert.yml"])
def test_workflows_that_write_no_catalog_keep_the_shared_role(workflow) -> None:
    # The benchmarking workflow is also hashed into every benchmark fingerprint.
    text = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / workflow).read_text()
    assert "publish-catalog" not in text and "DEVELOP_PUBLISHER_ROLE" not in text
