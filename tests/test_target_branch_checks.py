from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "target-branch-checks.yml"
MAX_FILE_BYTES = 2 * 1024 * 1024
# Test fixtures that must be committed although .gitignore excludes them or they exceed MAX_FILE_BYTES.
ALLOWED_FILES: frozenset[str] = frozenset()


def load(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def committed_file_problems(root: Path, allowed: frozenset[str] = ALLOWED_FILES) -> list[str]:
    def tracked(*options: str) -> list[str]:
        output = subprocess.run(["git", "ls-files", "-z", *options], cwd=root, check=True, capture_output=True).stdout
        return [path for path in output.decode().split("\0") if path and path not in allowed]

    problems = [
        f"{path}: excluded by .gitignore"
        for path in tracked("--cached", "--ignored", "--exclude-per-directory=.gitignore")
    ]
    sizes = {path: (root / path).stat().st_size for path in tracked() if (root / path).is_file()}
    return problems + [
        f"{path}: {size} bytes, over {MAX_FILE_BYTES}" for path, size in sizes.items() if size > MAX_FILE_BYTES
    ]


def test_pull_requests_run_only_the_unprivileged_checks() -> None:
    workflow = load(WORKFLOW)

    assert set(workflow["on"]) == {"pull_request"}
    assert workflow["permissions"] == {"contents": "read"}
    assert "${{ secrets." not in WORKFLOW.read_text(encoding="utf-8")
    assert all("secrets" not in job for job in workflow["jobs"].values())
    assert workflow["concurrency"]["cancel-in-progress"] == "true"
    assert {name: job["uses"] for name, job in workflow["jobs"].items()} == {
        "package": "./.github/workflows/model-registry-package.yml",
        "portal": "./.github/workflows/developer-docs.yml",
        "main-merge": "./.github/workflows/main-merge-check.yml",
    }
    assert {name: job["if"] for name, job in workflow["jobs"].items() if "if" in job} == {
        "main-merge": "github.base_ref == 'main'",
    }


def test_only_target_branch_checks_runs_for_pull_requests() -> None:
    triggered = {
        path.name for path in WORKFLOWS.glob("*.yml") if {"pull_request", "pull_request_target"} & set(load(path)["on"])
    }

    assert triggered == {"target-branch-checks.yml", "pr-sanitization.yml"}


def test_checked_workflows_run_only_on_hosted_runners() -> None:
    for name in ("model-registry-package.yml", "developer-docs.yml", "main-merge-check.yml"):
        jobs = load(WORKFLOWS / name)["jobs"]
        assert all(job["runs-on"] == "ubuntu-latest" for job in jobs.values()), name


def test_pull_requests_lint_and_check_python_formatting() -> None:
    steps = load(WORKFLOWS / "model-registry-package.yml")["jobs"]["build"]["steps"]
    runs = [step.get("run") for step in steps]
    install = runs.index("python -m pip install -e '.[dev]'")
    formatting = runs.index('python scripts/check_python_format.py "$BASE_SHA"')

    assert runs.index("python -m ruff check .") > install
    assert formatting > install
    assert steps[formatting]["if"] == "github.event_name == 'pull_request'"
    assert steps[formatting]["env"] == {
        "BASE_SHA": "${{ github.event.pull_request.base.sha }}",
        "RUFF_OUTPUT_FORMAT": "github",
    }


def test_python_formatting_checks_and_fixes_only_changed_files(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, ROOT / "scripts/check_python_format.py", *args]
        return subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)

    git("init", "-q", "-b", "base")
    git("config", "user.name", "Models Test")
    git("config", "user.email", "models-test@example.invalid")
    for name in ("untouched.py", "edited.py", "old.py", "deleted.py"):
        (tmp_path / name).write_text("value=1\n")
    git("add", ".")
    git("commit", "-qm", "base")
    git("switch", "-qc", "feature")

    (tmp_path / "deleted.py").unlink()
    (tmp_path / "link.py").symlink_to("untouched.py")
    (tmp_path / "guide.md").write_text("```python\nvalue=1\n```\n")
    (tmp_path / ".gitignore").write_text("build/\n!models/*/tests/build/\n")
    generated = tmp_path / "build/generated.py"
    generated.parent.mkdir()
    generated.write_text("value=1\n")
    git("add", "--force", "build/generated.py")
    copied = tmp_path / "skills/sima-compile-model/scripts/quantize_compile.py"
    copied.parent.mkdir(parents=True)
    copied.write_text("value=1\n")
    git("add", ".")

    assert run("base").returncode == 0
    assert run("missing-base").returncode != 0

    git("mv", "old.py", "@renamed file.py")
    git("commit", "-qm", "rename")
    new_test = "models/example/tests/build/test_compile.py"
    (tmp_path / new_test).parent.mkdir(parents=True)
    (tmp_path / new_test).write_text("value=1\n")
    git("add", new_test)
    (tmp_path / "edited.py").write_text("value=1\nother = 2\n")

    check = run("base")
    assert check.returncode == 1
    assert "--fix" in check.stdout + check.stderr
    for name in ("edited.py", new_test, "@renamed file.py"):
        assert name in check.stdout + check.stderr
        assert (tmp_path / name).read_text().startswith("value=1\n")

    assert run("base", "--fix").returncode == 0
    assert run("base").returncode == 0
    assert (tmp_path / "edited.py").read_text() == "value = 1\nother = 2\n"
    for path in (tmp_path / "untouched.py", copied, generated):
        assert path.read_text() == "value=1\n"


def test_no_committed_file_is_ignored_or_over_the_size_limit() -> None:
    problems = committed_file_problems(ROOT)

    assert not problems, "remove these files or add test fixtures to ALLOWED_FILES:\n" + "\n".join(problems)


def test_committed_file_check_rejects_forced_binaries_and_large_files(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("*.onnx\n")
    (tmp_path / "model.onnx").write_bytes(b"onnx")
    (tmp_path / "fixture.onnx").write_bytes(b"onnx")
    (tmp_path / "large.bin").write_bytes(bytes(MAX_FILE_BYTES + 1))
    (tmp_path / "limit.bin").write_bytes(bytes(MAX_FILE_BYTES))
    subprocess.run(["git", "-C", str(tmp_path), "add", "--force", "."], check=True)

    assert committed_file_problems(tmp_path, frozenset({"fixture.onnx"})) == [
        "model.onnx: excluded by .gitignore",
        f"large.bin: {MAX_FILE_BYTES + 1} bytes, over {MAX_FILE_BYTES}",
    ]


def test_main_merge_check_reads_the_merge_result_and_its_head_without_secrets() -> None:
    text = (WORKFLOWS / "main-merge-check.yml").read_text(encoding="utf-8")
    workflow = load(WORKFLOWS / "main-merge-check.yml")
    steps = workflow["jobs"]["check"]["steps"]

    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets" not in text and "environment:" not in text
    # Depth 2 fetches both parents of the merge result, and the second one is the pull request head.
    assert steps[0]["with"] == {"fetch-depth": "2"}
    assert steps[2]["run"] == "python -m pip install -e '.[tests]'"
    assert steps[3]["env"] == {"HEAD_SHA": "${{ github.event.pull_request.head.sha }}"}
    assert steps[3]["run"] == 'scripts/check_main_merge.sh "$HEAD_SHA"'
    assert steps[4]["env"] == {"HEAD_SHA": "${{ github.event.pull_request.head.sha }}"}
    assert steps[4]["run"] == 'python scripts/check_onnx_regressions.py --all-onnx --branch develop --sha "$HEAD_SHA"'
