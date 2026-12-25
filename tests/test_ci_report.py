from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import yaml
from model_registry.errors import ModelRegistryError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_ci_report as report_gen  # noqa: E402

ORCHESTRATOR = ROOT / ".github" / "workflows" / "vulcan-model-orchestrator.yml"
COMPILE_WORKFLOW = ROOT / ".github" / "workflows" / "vulcan-model-compile.yml"
PUBLISH_ACTION = "sima-neat/.github/actions/publish-test-report@8034633e2326a8c12bb98e8282cfae41547c266d"

# Patterns that would load external JS, CSS, images, or remote data inside NeatOps' isolated viewer.
EXTERNAL_ASSET_PATTERNS = (
    re.compile(r"<script[^>]+src=", re.IGNORECASE),
    re.compile(r"<link[^>]+href=", re.IGNORECASE),
    re.compile(r"<img[^>]+src=['\"]https?://", re.IGNORECASE),
    re.compile(r"@import\s+url\(", re.IGNORECASE),
    re.compile(r"\bfetch\s*\(", re.IGNORECASE),
)


def assert_no_external_assets(html_text: str) -> None:
    for pattern in EXTERNAL_ASSET_PATTERNS:
        assert not pattern.search(html_text), f"HTML must not reference external assets: {pattern.pattern}"


def _sample_catalog() -> dict:
    return {
        "catalog": {
            "catalog_revision": "a" * 40,
            "document": {
                "models": [
                    {
                        "id": "resnet_50",
                        "builds": [
                            {
                                "build_profile_id": "w8a8",
                                "component_id": "model",
                                "run_id": "11111111-1111-1111-1111-111111111111",
                                "compile_fingerprint": "fp_compile_fresh",
                            }
                        ],
                        "packages": [{"build_profile_id": "w8a8", "run_id": "pkg-1"}],
                        "benchmark_fingerprints": {
                            "w8a8": {
                                "performance": "fp_perf_fresh",
                                "accuracy": "fp_acc_fresh",
                            }
                        },
                    },
                    {
                        "id": "yolov8n",
                        "builds": [
                            {
                                "build_profile_id": "w8a8",
                                "component_id": "model",
                                "run_id": "22222222-2222-2222-2222-222222222222",
                                "compile_fingerprint": "fp_compile_reused",
                            }
                        ],
                        "packages": [{"build_profile_id": "w8a8", "run_id": "pkg-2"}],
                        "benchmark_fingerprints": {
                            "w8a8": {
                                "performance": "fp_perf_reused",
                                "accuracy": "fp_acc_reused",
                            }
                        },
                    },
                ],
                "pending_builds": [
                    {
                        "model_id": "broken_model",
                        "build_profile_id": "w8a8",
                        "component_ids": ["model"],
                        "compile_fingerprint": "fp_compile_failed",
                    }
                ],
            },
        }
    }


def _fake_registry(api_url: str, current_run_url: str):
    resolved_runs = {
        ("model_compile", "fp_compile_fresh"): {
            "id": "11111111-1111-1111-1111-111111111111",
            "status": "completed",
            "ci_run_url": current_run_url,
            "commit_sha": "a" * 40,
            "git_ref": "refs/heads/feat/test",
        },
        ("model_performance", "fp_perf_fresh"): {
            "id": "33333333-3333-3333-3333-333333333333",
            "status": "completed",
            "ci_run_url": current_run_url,
            "commit_sha": "a" * 40,
            "git_ref": "refs/heads/feat/test",
        },
        ("model_compile", "fp_compile_reused"): {
            "id": "22222222-2222-2222-2222-222222222222",
            "status": "completed",
            "ci_run_url": "https://github.com/sima-neat/models/actions/runs/9001",
            "commit_sha": "b" * 40,
            "git_ref": "refs/heads/develop",
        },
        ("model_performance", "fp_perf_reused"): {
            "id": "44444444-4444-4444-4444-444444444444",
            "status": "completed",
            "ci_run_url": "https://github.com/sima-neat/models/actions/runs/9002",
            "commit_sha": "b" * 40,
            "git_ref": "refs/heads/develop",
        },
        ("model_accuracy", "fp_acc_reused"): {
            "id": "55555555-5555-5555-5555-555555555555",
            "status": "completed",
            "ci_run_url": "https://github.com/sima-neat/models/actions/runs/9003",
            "commit_sha": "b" * 40,
            "git_ref": "refs/heads/develop",
        },
    }

    def read_json(url: str) -> dict:
        if "/catalogs/current?" in url:
            return _sample_catalog()
        if "/resolve?" in url:
            query = url.split("?", 1)[1]
            params = dict(item.split("=", 1) for item in query.split("&"))
            run = resolved_runs.get((params["run_type"], params["fingerprint"]))
            if not run:
                raise ModelRegistryError("HTTP 404 fingerprint_not_found")
            return {"run": run}
        raise AssertionError(f"unexpected URL: {url}")

    def read_text(url: str) -> str | None:
        if url == f"{api_url}/v1/runs/33333333-3333-3333-3333-333333333333/artifacts/performance-log/content":
            return "Fresh passing performance log from registry\nFPS: 123.4\n"
        return None

    return read_json, read_text


def test_report_combines_fresh_logs_and_reused_catalog_entries(tmp_path: Path) -> None:
    api_url = "https://registry.example.test"
    run_url = "https://github.com/sima-neat/models/actions/runs/4242"

    artifacts = tmp_path / "artifacts"
    # Fresh passing compile log
    (artifacts / "compile-log-resnet_50-w8a8-w8a8").mkdir(parents=True)
    (artifacts / "compile-log-resnet_50-w8a8-w8a8" / "compile.log").write_text(
        "Compiled resnet_50 cleanly <ok>\n", encoding="utf-8"
    )
    # Fresh failed accuracy log (crashed before publish)
    (artifacts / "accuracy-resnet_50-w8a8-w8a8").mkdir(parents=True)
    (artifacts / "accuracy-resnet_50-w8a8-w8a8" / "accuracy.log").write_text(
        "RuntimeError: DevKit accuracy timed out\n", encoding="utf-8"
    )
    # Fresh failed compile log
    (artifacts / "compile-log-broken_model-w8a8-w8a8").mkdir(parents=True)
    (artifacts / "compile-log-broken_model-w8a8-w8a8" / "compile.log").write_text(
        "ERROR: unsupported operator FooOp\n", encoding="utf-8"
    )

    jobs_json = tmp_path / "jobs.json"
    jobs_json.write_text(
        json.dumps(
            [
                {
                    "jobs": [
                        {
                            "name": "Compile 1/1 (b … r) / broken_model/w8a8 (w8a8) / Compile",
                            "conclusion": "failure",
                            "html_url": "https://github.com/sima-neat/models/actions/runs/4242/job/101",
                        },
                        {
                            "name": "Compile 1/1 (b … r) / resnet_50/w8a8 (w8a8) / Compile",
                            "conclusion": "success",
                            "html_url": "https://github.com/sima-neat/models/actions/runs/4242/job/102",
                        },
                    ]
                }
            ]
        ),
        encoding="utf-8",
    )

    read_json, read_text = _fake_registry(api_url, run_url)
    reports, notes = report_gen.build_report_data(
        branch="feat/test",
        run_id="4242",
        run_url=run_url,
        api_url=api_url,
        artifacts_dir=artifacts,
        jobs_json=jobs_json,
        read_json=read_json,
        read_text=read_text,
    )
    html_output = report_gen.render_report(
        branch="feat/test",
        sha="a" * 40,
        run_id="4242",
        run_url=run_url,
        reports=reports,
        notes=notes,
    )

    assert len(html_output.encode("utf-8")) < report_gen.MAX_REPORT_BYTES
    assert_no_external_assets(html_output)
    assert notes == []

    # Fresh logs (compile pass/fail, accuracy fail, and passing performance fetched from registry) are inlined.
    assert "Compiled resnet_50 cleanly &lt;ok&gt;" in html_output
    assert "RuntimeError: DevKit accuracy timed out" in html_output
    assert "ERROR: unsupported operator FooOp" in html_output
    assert "Fresh passing performance log from registry" in html_output

    # Reused model shows producing run_id, ci_run_url, and registry performance-log / accuracy-log references.
    assert "yolov8n" in html_output
    assert "22222222-222" in html_output
    assert "https://github.com/sima-neat/models/actions/runs/9001" in html_output
    assert f"{api_url}/v1/runs/44444444-4444-4444-4444-444444444444/artifacts/performance-log/content" in html_output
    assert f"{api_url}/v1/runs/55555555-5555-5555-5555-555555555555/artifacts/accuracy-log/content" in html_output


def test_report_enforces_4mib_ceiling_and_preserves_log_tails(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    for index in range(6):
        folder = artifacts / f"compile-log-model_{index}-w8a8-w8a8"
        folder.mkdir(parents=True)
        # ~1 MiB per log -> ~6 MiB raw, well above the 4 MiB report limit.
        body = f"HEADER_{index}\n" + ("x" * 100 + "\n") * 10_000 + f"FINAL_ERROR_TAIL_{index}\n"
        (folder / "compile.log").write_text(body, encoding="utf-8")

    reports, notes = report_gen.build_report_data(
        branch="feat/large",
        run_id="99",
        run_url="https://github.com/sima-neat/models/actions/runs/99",
        api_url=None,
        artifacts_dir=artifacts,
        jobs_json=None,
    )
    html_output = report_gen.render_report(
        branch="feat/large",
        sha="c" * 40,
        run_id="99",
        run_url="https://github.com/sima-neat/models/actions/runs/99",
        reports=reports,
        notes=notes,
        max_bytes=report_gen.DEFAULT_MAX_BYTES,
    )

    encoded = html_output.encode("utf-8")
    assert len(encoded) <= report_gen.DEFAULT_MAX_BYTES
    assert len(encoded) < report_gen.MAX_REPORT_BYTES
    assert_no_external_assets(html_output)
    assert "truncated" in html_output
    for index in range(6):
        assert f"HEADER_{index}" in html_output
        assert f"FINAL_ERROR_TAIL_{index}" in html_output


def test_report_handles_missing_catalog_gracefully(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    (artifacts / "performance-alpha-w8a8-w8a8").mkdir(parents=True)
    (artifacts / "performance-alpha-w8a8-w8a8" / "performance.log").write_text("clock check failed\n", encoding="utf-8")

    def missing_catalog(_url: str) -> dict:
        raise ModelRegistryError("HTTP 404 catalog_not_found")

    reports, notes = report_gen.build_report_data(
        branch="feat/new-branch",
        run_id="55",
        run_url="https://github.com/sima-neat/models/actions/runs/55",
        api_url="https://registry.example.test",
        artifacts_dir=artifacts,
        jobs_json=None,
        read_json=missing_catalog,
    )
    html_output = report_gen.render_report(
        branch="feat/new-branch",
        sha="d" * 40,
        run_id="55",
        run_url="https://github.com/sima-neat/models/actions/runs/55",
        reports=reports,
        notes=notes,
    )

    assert "clock check failed" in html_output
    assert any("No published catalog" in note for note in notes)
    assert_no_external_assets(html_output)


def test_orchestrator_publish_ci_report_job_contract() -> None:
    workflow = yaml.load(ORCHESTRATOR.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["publish-ci-report"]

    assert job["runs-on"] == "ubuntu-latest"
    assert job["if"].startswith("always()")
    assert job["permissions"] == {"actions": "read", "contents": "read", "id-token": "write"}

    publish_step = next(item for item in job["steps"] if item.get("name") == "Publish CI log report to NeatOps")
    assert publish_step["if"] == "vars.NEATOPS_REPORT_ROLE_ARN != ''"
    assert publish_step["uses"] == PUBLISH_ACTION
    assert publish_step["with"] == {
        "directory": "${{ runner.temp }}/ci-report/index.html",
        "role-to-assume": "${{ vars.NEATOPS_REPORT_ROLE_ARN }}",
        "aws-region": "${{ vars.NEATOPS_REPORT_REGION }}",
        "bucket": "${{ vars.NEATOPS_REPORT_BUCKET }}",
        "prefix": "test-reports",
        "report-base-url": "${{ vars.NEATOPS_REPORT_BASE_URL }}",
    }

    # Public-repo disclosure safety: no hardcoded AWS account IDs or internal role ARNs.
    text = ORCHESTRATOR.read_text(encoding="utf-8") + COMPILE_WORKFLOW.read_text(encoding="utf-8")
    assert not re.search(r"arn:aws:iam::\d{12}:role/", text)
    assert "neatops" not in text.lower() or "vars.NEATOPS_REPORT_" in text


def test_cli_writes_html_report(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    (artifacts / "compile-log-demo_model-w8a8-w8a8").mkdir(parents=True)
    (artifacts / "compile-log-demo_model-w8a8-w8a8" / "compile.log").write_text("demo log\n", encoding="utf-8")
    output = tmp_path / "out" / "index.html"

    report_gen.main(
        [
            "--output",
            str(output),
            "--branch",
            "feat/demo",
            "--sha",
            "e" * 40,
            "--run-id",
            "77",
            "--run-url",
            "https://github.com/sima-neat/models/actions/runs/77",
            "--artifacts-dir",
            str(artifacts),
        ]
    )

    assert output.is_file()
    content = output.read_text(encoding="utf-8")
    assert "demo_model" in content
    assert "demo log" in content
    assert output.stat().st_size < report_gen.MAX_REPORT_BYTES
    assert_no_external_assets(content)


def test_max_bytes_validation() -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        report_gen.render_report(
            branch="b",
            sha="a" * 40,
            run_id="1",
            run_url="",
            reports=[],
            notes=[],
            max_bytes=report_gen.MAX_REPORT_BYTES + 1,
        )


def test_latest_attempt_wins_for_rerun_compile_logs(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    (artifacts / "compile-log-demo_model-w8a8-w8a8-1").mkdir(parents=True)
    (artifacts / "compile-log-demo_model-w8a8-w8a8-1" / "compile.log").write_text(
        "attempt 1 failed\n", encoding="utf-8"
    )
    (artifacts / "compile-log-demo_model-w8a8-w8a8-2").mkdir(parents=True)
    (artifacts / "compile-log-demo_model-w8a8-w8a8-2" / "compile.log").write_text(
        "attempt 2 passed\n", encoding="utf-8"
    )

    collected = report_gen.collect_local_artifacts(artifacts)
    assert collected[("demo_model", "w8a8", "compile")]["invocations"] == [("w8a8", "attempt 2 passed\n")]


def test_performance_only_profile_does_not_fabricate_accuracy_stage(tmp_path: Path) -> None:
    api_url = "https://registry.example.test"
    run_url = "https://github.com/sima-neat/models/actions/runs/8080"
    catalog = {
        "catalog": {
            "catalog_revision": "a" * 40,
            "document": {
                "models": [
                    {
                        "id": "perf_only",
                        "builds": [
                            {
                                "build_profile_id": "w16a16",
                                "component_id": "model",
                                "run_id": "11111111-1111-1111-1111-111111111111",
                                "compile_fingerprint": "fp_c",
                            }
                        ],
                        "packages": [{"build_profile_id": "w16a16", "run_id": "pkg-1"}],
                        "benchmark_fingerprints": {"w16a16": {"performance": "fp_p"}},
                    }
                ]
            },
        }
    }
    jobs_json = tmp_path / "jobs.json"
    jobs_json.write_text(
        json.dumps(
            [
                {
                    "jobs": [
                        {
                            "name": "Benchmark 1/1 (p … p) / perf_only/w16a16 (w16a16) / Benchmark on DevKit",
                            "conclusion": "failure",
                            "html_url": f"{run_url}/job/55",
                        }
                    ]
                }
            ]
        ),
        encoding="utf-8",
    )

    def read_json(url: str) -> dict:
        if "/catalogs/current?" in url:
            return catalog
        raise ModelRegistryError("HTTP 404 fingerprint_not_found")

    reports, _ = report_gen.build_report_data(
        branch="feat/test",
        run_id="8080",
        run_url=run_url,
        api_url=api_url,
        artifacts_dir=None,
        jobs_json=jobs_json,
        read_json=read_json,
        read_text=lambda _url: None,
    )
    assert len(reports) == 1
    assert "performance" in reports[0].stages
    assert "accuracy" not in reports[0].stages
