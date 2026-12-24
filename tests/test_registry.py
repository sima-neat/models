from __future__ import annotations

import base64
import hashlib
import json
import re
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

import boto3
import pytest
from botocore.exceptions import ClientError
from model_registry.compile_matrix import build_matrix
from model_registry.dependencies import catalog_inputs, resolve_model_compiler
from model_registry.errors import FetchError, ValidationError
from model_registry.fetch import REGISTRY_DOWNLOAD_ATTEMPTS, BuildFile, download_build, download_build_file
from model_registry.fingerprints import benchmark_fingerprint, compile_fingerprint
from model_registry.model import load_model, load_models
from model_registry.package import assemble_package
from model_registry.registry import (
    LICENSES_RELATIVE_PATH,
    RegistryPublicationError,
    S3ArtifactStore,
    S3Object,
    SigV4RegistryClient,
    _catalog_models,
    _compile_timing,
    _component_source_media_type,
    _package_media_type,
    build_catalog_snapshot,
    canonical_sha256,
    publish_catalog,
    publish_compilations,
    publish_model_documentation,
    publish_packages,
    stage_catalog_build,
)

from tests.fake_catalog_registry import FakeCatalogRegistry

ROOT = Path(__file__).resolve().parents[1]
COMPILER = resolve_model_compiler(ROOT)
COMPILER_VERSION = COMPILER["version"]
COMPILER_IDENTITY = COMPILER["identity"]


class FakeStore:
    def __init__(self) -> None:
        self.objects: list[tuple[Path, str, str, str]] = []

    def ensure_native_sha256(
        self,
        path: Path,
        key: str,
        sha256: str,
        *,
        media_type: str = "application/gzip",
    ) -> S3Object:
        self.objects.append((path, key, sha256, media_type))
        return S3Object(key=key, version_id="version-1", sha256=sha256, size_bytes=path.stat().st_size)


def test_publish_model_documentation_creates_finalized_versioned_runs() -> None:
    calls: list[tuple[str, str, dict | None, str]] = []
    store = FakeStore()
    next_run = 0

    def request(method: str, path: str, body: dict | None, key: str) -> dict:
        nonlocal next_run
        calls.append((method, path, body, key))
        if method == "POST" and path == "/v1/runs":
            next_run += 1
            return {"run_id": f"00000000-0000-4000-8000-{next_run:012d}"}
        return {"stored": True}

    receipts = publish_model_documentation(
        repository=ROOT,
        api_url="https://writer.example.invalid",
        aws_region="us-west-2",
        bucket="model-artifacts",
        kms_key_id="alias/models",
        environment="staging",
        branch="feat/model cards",
        git_sha="a" * 40,
        github_run_url="https://github.example.invalid/actions/runs/123",
        request=request,
        artifact_store=store,
    )

    models = load_models(ROOT)
    assert set(receipts) == set(models)
    assert len(store.objects) == len(receipts) * 2
    assert len(calls) == len(receipts) * 5
    for model_id, receipt in receipts.items():
        assert receipt["format"] == "markdown"
        assert receipt["artifact_name"] == "readme"
        assert receipt["source_path"] == f"models/{model_id}/README.md"
        assert receipt["source_commit"] == "a" * 40
        assert receipt["hero"]["artifact_name"] == "hero"
        assert receipt["hero"]["media_type"] == "image/png"
        assert receipt["hero"]["source_path"] == f"models/{model_id}/hero.png"
        assert 50 <= len(receipt["overview_markdown"].split()) <= 120
    assert all("feat%2Fmodel%20cards" in key for _, key, _, _ in store.objects)
    artifact_calls = [call for call in calls if call[0:2] != ("POST", "/v1/runs") and "/artifacts/" in call[1]]
    parameter_calls = [call for call in calls if call[0] == "PUT" and call[1].endswith("/parameters")]
    assert all(
        call[2]["parameters"]["overview_markdown"] in {receipt["overview_markdown"] for receipt in receipts.values()}
        for call in parameter_calls
    )
    assert all(call[2]["parameters"]["hero"]["markdown_path"] == "hero.png" for call in parameter_calls)
    assert {call[2]["artifact_type"] for call in artifact_calls} == {"model-readme", "model-readme-hero"}
    assert {call[2]["media_type"] for call in artifact_calls} == {"text/markdown; charset=utf-8", "image/png"}
    assert all(call[2]["retention_class"] == "branch" for call in artifact_calls)


def test_publish_model_documentation_keys_bind_create_request_identity() -> None:
    def create_keys(environment: str, github_run_url: str) -> list[str]:
        calls: list[tuple[str, str, dict | None, str]] = []

        def request(method: str, path: str, body: dict | None, key: str) -> dict:
            calls.append((method, path, body, key))
            return {"run_id": "00000000-0000-4000-8000-000000000001"} if path == "/v1/runs" else {"ok": True}

        publish_model_documentation(
            repository=ROOT,
            api_url="https://writer.example.invalid",
            aws_region="us-west-2",
            bucket="model-artifacts",
            kms_key_id=None,
            environment=environment,
            branch="develop",
            git_sha="a" * 40,
            github_run_url=github_run_url,
            request=request,
            artifact_store=FakeStore(),
        )
        return [key for method, path, _, key in calls if method == "POST" and path == "/v1/runs"]

    first = create_keys("staging", "https://github.example.invalid/actions/runs/123")
    assert first == create_keys("staging", "https://github.example.invalid/actions/runs/123")
    assert first != create_keys("staging", "https://github.example.invalid/actions/runs/456")
    assert first != create_keys("production", "https://github.example.invalid/actions/runs/123")


def test_documentation_reuse_preserves_publication_provenance_and_uploads_only_changed_files(monkeypatch, tmp_path):
    from model_registry.documentation import load_model_documentation

    model_id = "resnet_50"
    documentation = load_model_documentation(ROOT / "models" / model_id, "ResNet-50", repository=ROOT)
    monkeypatch.setattr(
        "model_registry.registry.load_models",
        lambda _: {
            model_id: {"display_name": "ResNet-50", "components": [{"interface": {"format": "onnx"}}]},
        },
    )
    monkeypatch.setattr("model_registry.registry.load_model_documentation", lambda *args, **kwargs: documentation)
    calls = []
    sdk_clients = []
    read_urls = []

    def request(method, path, body, key):
        calls.append((method, path, body, key))
        return {"run_id": "run-" + body["commit_sha"][0]} if path == "/v1/runs" else {}

    def publish(commit, previous=None, **options):
        return publish_model_documentation(
            repository=ROOT,
            api_url="https://writer.example.invalid",
            aws_region="us-west-2",
            bucket="model-artifacts",
            kms_key_id="alias/models",
            environment="staging",
            branch="feat/cards",
            git_sha=commit * 40,
            previous_receipts=previous,
            request=request,
            **options,
        )

    first = publish("a", artifact_store=FakeStore())
    calls.clear()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: pytest.fail("unchanged files opened S3"))
    second = publish("b", first)
    third = publish("c", second)
    assert calls == []
    assert second[model_id] == {
        **first[model_id],
        "source_commit": "b" * 40,
        "publication_commit": "a" * 40,
    }
    assert third[model_id] == {**second[model_id], "source_commit": "c" * 40}

    hero = third[model_id]["hero"]
    legacy_key = f"models/feat%2Fcards/{'a' * 40}/documentation/{model_id}/hero.png"
    objects = {
        legacy_key: {
            "VersionId": "original-hero-version",
            "ChecksumSHA256": base64.b64encode(bytes.fromhex(hero["artifact_sha256"])).decode(),
            "ContentLength": hero["size_bytes"],
        },
    }
    uploads = []

    class S3:
        def head_object(self, *, Bucket, Key, ChecksumMode, VersionId=None):
            assert Bucket == "model-artifacts" and ChecksumMode == "ENABLED"
            if Key not in objects:
                raise ClientError({"ResponseMetadata": {"HTTPStatusCode": 403}}, "HeadObject")
            record = objects[Key]
            assert VersionId is None or record["VersionId"] == VersionId
            return record

        def put_object(self, *, Body, **kwargs):
            payload = Body.read()
            assert kwargs["Bucket"] == "model-artifacts"
            assert kwargs["IfNoneMatch"] == "*"
            assert kwargs["ServerSideEncryption"] == "aws:kms" and kwargs["SSEKMSKeyId"] == "alias/models"
            assert kwargs["ChecksumSHA256"] == base64.b64encode(hashlib.sha256(payload).digest()).decode()
            key = kwargs["Key"]
            assert key not in objects
            uploads.append(key)
            objects[key] = {
                "VersionId": f"new-{len(uploads)}",
                "ChecksumSHA256": kwargs["ChecksumSHA256"],
                "ContentLength": len(payload),
            }
            return {"VersionId": objects[key]["VersionId"]}

    def client(service, *, region_name):
        assert service == "s3" and region_name == "us-west-2"
        sdk_clients.append(S3())
        return sdk_clients[-1]

    def read(url):
        read_urls.append(url)
        return {
            "artifact": {
                "s3_bucket": "model-artifacts",
                "s3_key": legacy_key,
                "s3_version_id": "original-hero-version",
                "sha256": hero["artifact_sha256"],
                "size_bytes": hero["size_bytes"],
            }
        }

    monkeypatch.setattr(boto3, "client", client)
    readme = tmp_path / "README.md"
    readme.write_bytes(documentation["path"].read_bytes() + b"\nChanged text.\n")
    documentation["path"] = readme
    documentation["readme_sha256"] = hashlib.sha256(readme.read_bytes()).hexdigest()

    fourth = publish("d", third, read_api_url="https://reader.example.invalid", read_request=read)
    assert len(sdk_clients) == 1
    assert uploads == [f"models/feat%2Fcards/documentation/{model_id}/{documentation['readme_sha256']}/README.md"]
    assert read_urls == ["https://reader.example.invalid/v1/runs/run-a/artifacts/hero"]
    assert len(calls) == 5 and calls[0][2]["commit_sha"] == "d" * 40
    hero_registration = next(body for _, path, body, _ in calls if path.endswith("/artifacts/hero"))
    assert hero_registration["s3_key"] == legacy_key
    assert hero_registration["s3_version_id"] == "original-hero-version"
    assert hero_registration["metadata"]["source_commit"] == "d" * 40
    assert fourth[model_id]["run_id"] == "run-d"
    assert "publication_commit" not in fourth[model_id]
    assert third[model_id]["run_id"] == "run-a"


def test_documentation_s3_concurrent_upload_reuses_only_verified_winner(tmp_path):
    path = tmp_path / "README.md"
    path.write_bytes(b"immutable documentation")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    checksum = base64.b64encode(bytes.fromhex(digest)).decode()
    head = {"VersionId": "winning-version", "ContentLength": path.stat().st_size, "ChecksumSHA256": checksum}
    error = ClientError({"ResponseMetadata": {"HTTPStatusCode": 412}}, "PutObject")
    client = Mock()
    client.put_object.side_effect = error
    store = S3ArtifactStore("model-artifacts", s3_client=client)

    client.head_object.side_effect = [{}, head, head]
    stored = store.ensure_native_sha256(path, "documentation/key", digest)
    assert stored.version_id == "winning-version"
    assert client.head_object.call_args.kwargs["VersionId"] == "winning-version"

    client.head_object.side_effect = [{}, head | {"ChecksumSHA256": "unexpected"}]
    with pytest.raises(RegistryPublicationError, match="Could not publish immutable"):
        store.ensure_native_sha256(path, "documentation/key", digest)


COMPILE_TIMING = {
    "scope": "compile_recipe",
    "started_at": "2026-08-13T00:00:00+00:00",
    "finished_at": "2026-08-13T01:29:52+00:00",
}


def _packaged_result(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    output = dist / "resnet_50" / "w16a16" / "model"
    output.mkdir(parents=True)
    payload = tmp_path / "payload.elf"
    metadata = tmp_path / "fixture_mpk.json"
    payload.write_bytes(b"elf")
    metadata.write_text("{}\n", encoding="utf-8")
    archive = output / "resnet_50_w16a16_mpk.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(payload, arcname="payload.elf")
        stream.add(metadata, arcname="fixture_mpk.json")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    result = {
        "archive": archive.name,
        "built_at": "2026-08-13T00:00:00Z",
        "sha256": digest,
        "size_bytes": archive.stat().st_size,
        "status": "success",
        "provenance": {
            "model_id": "resnet_50",
            "build_profile_id": "w16a16",
            "component_id": "model",
            "target": "modalix",
            "compiler_version": COMPILER_VERSION,
            "compiler_label": COMPILER["label"],
            "source_sha256": "de5d34d98e29c8f436264685f0b0e6a83b0d023516e40df0f96e02d5dd8e4c50",
            "git_sha": "a" * 40,
            "environment": "staging",
            "compile_fingerprint": compile_fingerprint(ROOT, "resnet_50", "w16a16", "w16a16", COMPILER_IDENTITY),
        },
    }
    (output / "compile-result.json").write_text(json.dumps(result), encoding="utf-8")
    (output.parent / "compile-outputs.json").write_text(
        json.dumps(
            {
                "model_id": "resnet_50",
                "build_profile_id": "w16a16",
                "compile_invocation_id": "w16a16",
                "outputs": [
                    {
                        "component_id": "model",
                        "mpk_path": f"model/{archive.name}",
                        "mpk_sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (output.parent / "compile-timing.json").write_text(json.dumps(COMPILE_TIMING), encoding="utf-8")
    # resnet_50 declares numerical fidelity, so its package publication requires the profile's report.
    _add_fidelity_result(dist)
    return dist


def _add_fidelity_result(dist: Path) -> Path:
    config = load_model(ROOT / "models" / "resnet_50")["numerical_fidelity"]
    path = dist / "resnet_50" / "w16a16" / "fidelity.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": "resnet_50",
                "build_profile_id": "w16a16",
                "status": config["status"],
                "dataset": {key: config["dataset"][key] for key in ("id", "variant", "sha256")},
                "selection": config["selection"],
                "samples": config["selection"]["samples"],
                "metrics": [
                    {
                        "name": "logits",
                        "cosine_similarity": 0.999,
                        "normalized_rmse": 0.01,
                        "mean_absolute_error": 0.02,
                        "max_absolute_error": 0.1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_canonical_sha256_is_stable() -> None:
    assert canonical_sha256({"b": 2, "a": 1}) == canonical_sha256({"a": 1, "b": 2})


def _assembled_package(tmp_path: Path, *, runtime_files: bool = False) -> tuple[Path, dict]:
    compiled = _packaged_result(tmp_path)
    if runtime_files:
        profile = compiled / "resnet_50/w16a16"
        tokenizer = profile / "model/tokenizer.json"
        tokenizer.write_text('{"version":"1.0"}')
        path = profile / "compile-outputs.json"
        manifest = json.loads(path.read_text())
        manifest["runtime_files"] = [
            {
                "path": "model/tokenizer.json",
                "sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
            }
        ]
        path.write_text(json.dumps(manifest))
    component_dir = compiled / "resnet_50/w16a16/model"
    (component_dir / "registry-publication.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "run_id": "component-run",
                        "model_id": "resnet_50",
                        "build_profile_id": "w16a16",
                        "component_id": "model",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    packages = tmp_path / "packages"
    assembled = assemble_package(
        repository=ROOT,
        compiled_dir=compiled,
        output_dir=packages,
        model_id="resnet_50",
        build_profile_id="w16a16",
        package_id="default",
    )
    return packages, assembled


def _publish_packages(packages: Path, request, store: FakeStore, environment: str = "staging") -> dict:
    return publish_packages(
        repository=ROOT,
        package_dir=packages,
        api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        bucket="artifacts",
        kms_key_id=None,
        environment=environment,
        branch="feature/models",
        git_sha="a" * 40,
        github_run_id="1234",
        github_run_attempt="1",
        github_run_url="https://example.invalid/run",
        request=request,
        artifact_store=store,
    )


def test_publish_full_package_creates_a_package_run_and_uploads_the_zip(tmp_path: Path) -> None:
    packages, assembled = _assembled_package(tmp_path)
    calls: list[tuple[str, str, dict | None, str]] = []

    def request(method: str, path: str, body: dict | None, key: str) -> dict:
        calls.append((method, path, body, key))
        return {"run_id": "package-run"} if path == "/v1/runs" else {"ok": True}

    store = FakeStore()
    result = _publish_packages(packages, request, store)

    assert result["count"] == 1
    assert result["packages"][0]["run_id"] == "package-run"
    assert result["packages"][0]["artifact_sha256"] == assembled["sha256"]
    assert [path for _, path, _, _ in calls] == [
        "/v1/runs",
        "/v1/runs/package-run/inputs/component-model",
        "/v1/runs/package-run/parameters",
        "/v1/runs/package-run/artifacts/package",
        "/v1/runs/package-run/artifacts/numerical-fidelity",
        "/v1/runs/package-run/test-results/correctness/numerical-fidelity",
        "/v1/runs/package-run/measurements/batch",
        "/v1/runs/package-run/finalize",
    ]
    assert calls[0][2]["run_type"] == "model_package"
    assert calls[3][2]["artifact_type"] == "model-package"
    assert store.objects[0][0].name == assembled["archive"]
    assert store.objects[0][3] == "application/zip"
    assert calls[3][2]["media_type"] == "application/zip"


def test_publish_package_attaches_the_profile_numerical_fidelity(tmp_path: Path) -> None:
    packages, _ = _assembled_package(tmp_path)
    calls: list[tuple[str, str, dict | None, str]] = []

    def request(method: str, path: str, body: dict | None, key: str) -> dict:
        calls.append((method, path, body, key))
        if path == "/v1/runs":
            return {"run_id": "package-run"}
        if path.endswith("/artifacts/numerical-fidelity"):
            return {"artifact_id": "00000000-0000-4000-8000-000000000002"}
        return {"ok": True}

    store = FakeStore()
    _publish_packages(packages, request, store)

    bodies = {path: body for _, path, body, _ in calls}
    artifact = bodies["/v1/runs/package-run/artifacts/numerical-fidelity"]
    assert artifact["metadata"] == {"model_id": "resnet_50", "build_profile_id": "w16a16", "samples": 5}
    test_result = bodies["/v1/runs/package-run/test-results/correctness/numerical-fidelity"]
    assert test_result["report_artifact_id"] == "00000000-0000-4000-8000-000000000002"
    measurements = bodies["/v1/runs/package-run/measurements/batch"]["measurements"]
    assert {measurement["name"] for measurement in measurements} == {
        "model.fidelity.cosine_similarity",
        "model.fidelity.normalized_rmse",
        "model.fidelity.mean_absolute_error",
        "model.fidelity.max_absolute_error",
    }
    assert all(
        measurement["dimensions"]
        == {
            "model_id": "resnet_50",
            "build_profile_id": "w16a16",
            "output": "logits",
        }
        for measurement in measurements
    )
    maximum = next(
        measurement for measurement in measurements if measurement["name"] == "model.fidelity.max_absolute_error"
    )
    assert maximum["aggregation"] == "max"
    assert store.objects[1][0] == packages / "resnet_50/w16a16/packages/default/fidelity.json"
    assert store.objects[1][3] == "application/json"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("extra field", "Additional properties"),
        ("other output", "metrics must cover exactly"),
        ("other build profile", "build_profile_id must be 'w16a16'"),
        ("missing", "the package requires fidelity.json"),
    ],
)
def test_publish_package_rejects_fidelity_that_does_not_match_the_declaration(
    tmp_path: Path, change: str, message: str
) -> None:
    packages, _ = _assembled_package(tmp_path)
    fidelity_path = packages / "resnet_50/w16a16/packages/default/fidelity.json"
    fidelity = json.loads(fidelity_path.read_text(encoding="utf-8"))
    if change == "extra field":
        fidelity["unexpected"] = True
    elif change == "other output":
        fidelity["metrics"][0]["name"] = "scores"
    elif change == "other build profile":
        fidelity["build_profile_id"] = "w8a8"
    fidelity_path.write_text(json.dumps(fidelity), encoding="utf-8")
    if change == "missing":
        fidelity_path.unlink()

    calls = []

    def request(method, path, *args):
        calls.append((method, path))
        return {"run_id": "package-run"}

    with pytest.raises(ValidationError, match=message):
        _publish_packages(packages, request, FakeStore())
    assert calls == []


def _add_mla_stage_simulation(packages: Path, status: str = "ok") -> Path:
    path = packages / "resnet_50/w16a16/packages/default/mla-stage-simulation.json"
    stages = (
        [{"stage_index": 0, "effective_ops": 8213719016, "total_ops": 10445905152, "simulated_latency_us": 678.432}]
        if status == "ok"
        else []
    )
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": "resnet_50",
                "build_profile_id": "w16a16",
                "components": {"model": {"status": status, "stages": stages}},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize(("status", "test_status"), [("ok", "passed"), ("mla-msim not found", "skipped")])
def test_package_publishes_the_mla_stage_simulation(
    tmp_path: Path,
    status: str,
    test_status: str,
    environment: str,
) -> None:
    packages, _ = _assembled_package(tmp_path)
    simulation_path = _add_mla_stage_simulation(packages, status)
    calls: list[tuple[str, str, dict | None, str]] = []

    def request(method: str, path: str, body: dict | None, key: str) -> dict:
        calls.append((method, path, body, key))
        if path == "/v1/runs":
            return {"run_id": "package-run"}
        if path.endswith("/artifacts/mla-stage-simulation"):
            return {"artifact_id": "00000000-0000-4000-8000-000000000003"}
        return {"ok": True}

    store = FakeStore()
    _publish_packages(packages, request, store, environment=environment)

    bodies = {path: body for _, path, body, _ in calls}
    artifact = bodies["/v1/runs/package-run/artifacts/mla-stage-simulation"]
    assert artifact["artifact_type"] == "mla-stage-simulation"
    assert artifact["s3_key"] == "models/feature%2Fmodels/aaaaaaaaaaaa/resnet_50/w16a16/mla-stage-simulation.json"
    assert bodies["/v1/runs/package-run/test-results/performance/mla-stage-simulation"] == {
        "status": test_status,
        "summary": json.loads(simulation_path.read_text(encoding="utf-8")),
        "report_artifact_id": "00000000-0000-4000-8000-000000000003",
    }
    assert [path for _, path, _, _ in calls][-1] == "/v1/runs/package-run/finalize"
    assert store.objects[-1][0] == simulation_path


def test_package_carries_the_profile_mla_stage_simulation(tmp_path: Path) -> None:
    compiled = _packaged_result(tmp_path)
    (compiled / "resnet_50/w16a16/mla-stage-simulation.json").write_text('{"simulated": true}', encoding="utf-8")

    assemble_package(
        repository=ROOT,
        compiled_dir=compiled,
        output_dir=tmp_path / "packages",
        model_id="resnet_50",
        build_profile_id="w16a16",
        package_id="default",
    )

    copied = tmp_path / "packages/resnet_50/w16a16/packages/default/mla-stage-simulation.json"
    assert copied.read_text(encoding="utf-8") == '{"simulated": true}'


def test_publish_package_rejects_a_simulation_of_another_build_profile(tmp_path: Path) -> None:
    packages, _ = _assembled_package(tmp_path)
    simulation_path = _add_mla_stage_simulation(packages)
    simulation = json.loads(simulation_path.read_text(encoding="utf-8"))
    simulation["build_profile_id"] = "w8a8"
    simulation_path.write_text(json.dumps(simulation), encoding="utf-8")
    calls = []

    def request(method, path, *args):
        calls.append((method, path))
        return {"run_id": "package-run"}

    with pytest.raises(ValidationError, match="build_profile_id must be 'w16a16'"):
        _publish_packages(packages, request, FakeStore())
    assert calls == []


@pytest.mark.parametrize(
    ("archive", "expected"),
    [
        ("resnet_50_w16a16_mpk.tar.gz", None),
        ("rf_detr_nano_w8a8_w16a16_default.zip", "application/zip"),
        ("resnet_50_w16a16.tar.gz", None),
    ],
)
def test_package_media_type_accepts_only_zip_packages(archive: str, expected: str | None) -> None:
    assert _package_media_type(archive) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ({"type": "file"}, "application/onnx"),
        ({"type": "file_set"}, "application/vnd.sima.source-file-set+json"),
        ({"type": "file", "media_type": "application/custom"}, "application/custom"),
    ],
)
def test_component_source_media_type_matches_source_shape(source: dict, expected: str) -> None:
    assert _component_source_media_type(source) == expected


def test_registry_errors_identify_the_failed_endpoint() -> None:
    def reject(method: str, path: str, body: dict | None, key: str) -> dict:
        raise RegistryPublicationError("artifact registry HTTP 403 unknown_error: request rejected")

    client = SigV4RegistryClient("https://registry.example.invalid", "us-west-2", request=reject)
    with pytest.raises(RegistryPublicationError, match=r"POST /v1/runs: artifact registry HTTP 403"):
        client.request("POST", "/v1/runs", {}, "create")


def test_publish_records_one_run_per_compiled_variant(tmp_path: Path, monkeypatch) -> None:
    dist = _packaged_result(tmp_path)
    calls: list[tuple[str, str, dict | None, str]] = []

    def request(method: str, path: str, body: dict | None, key: str) -> dict:
        calls.append((method, path, body, key))
        return {"run_id": "00000000-0000-4000-8000-000000000001"} if path == "/v1/runs" else {"ok": True}

    store = FakeStore()
    result = publish_compilations(
        repository=ROOT,
        dist_dir=dist,
        api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        bucket="artifacts",
        kms_key_id="alias/artifacts",
        environment="staging",
        branch="feature/models",
        git_sha="a" * 40,
        github_run_id="1234",
        github_run_attempt="1",
        github_run_url="https://github.com/sima-neat/models/actions/runs/1234",
        request=request,
        artifact_store=store,
    )

    assert result["count"] == 1
    assert [path for _, path, _, _ in calls] == [
        "/v1/runs",
        "/v1/runs/00000000-0000-4000-8000-000000000001/inputs/source-component",
        "/v1/runs/00000000-0000-4000-8000-000000000001/parameters",
        "/v1/runs/00000000-0000-4000-8000-000000000001/artifacts/mpk",
        "/v1/runs/00000000-0000-4000-8000-000000000001/test-results/compile/mpk-validation",
        "/v1/runs/00000000-0000-4000-8000-000000000001/finalize",
    ]
    create = calls[0][2]
    assert create is not None
    assert create["run_type"] == "model_compile"
    assert create["metadata"].pop("compile_timing") == COMPILE_TIMING
    assert create["metadata"] == {
        "model_id": "resnet_50",
        "build_profile_id": "w16a16",
        "component_id": "model",
        "artifact_kind": "mpk",
        "github_run_id": "1234",
        "license": {
            "spdx": "Apache-2.0",
            "redistribution": "allowed",
            "attribution": "Derived from microsoft/resnet-50 and distributed under Apache-2.0.",
        },
    }
    assert "model_categories" not in create
    source_input = calls[1][2]
    assert source_input is not None
    assert source_input["input_type"] == "onnx"
    assert source_input["media_type"] == "application/onnx"
    assert source_input["source_reference"].startswith("hf://models/onnx-community/resnet-50-ONNX@")
    assert source_input["metadata"] == {
        "model_id": "resnet_50",
        "component_id": "model",
        "source_type": "file",
        "model_card": "https://huggingface.co/onnx-community/resnet-50-ONNX",
    }
    parameters = calls[2][2]["parameters"]
    assert parameters["compiler_version"] == COMPILER_VERSION
    assert parameters["compile_invocation_id"] == "w16a16"
    assert parameters["target"] == "modalix"
    artifact = calls[3][2]
    assert result["runs"][0]["artifact_sha256"] == artifact["artifact_sha256"]
    assert artifact["s3_version_id"] == "version-1"
    assert artifact["s3_key"].startswith("models/feature%2Fmodels/aaaaaaaaaaaa/")
    assert store.objects[0][1] == artifact["s3_key"]

    receipt_path = dist / "resnet_50" / "w16a16" / "model" / "registry-publication.json"
    receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    models = load_models(ROOT)
    compiler_version = resolve_model_compiler(ROOT)["identity"]
    selected = build_matrix(
        models,
        ["resnet_50"],
        ["w16a16"],
        repository=ROOT,
        compiler_version=compiler_version,
    )
    monkeypatch.setattr("model_registry.registry.build_matrix", lambda *args, **kwargs: selected)
    snapshot = build_catalog_snapshot(
        repository=ROOT,
        branch="feature/models",
        git_sha="a" * 40,
        compiled_dir=dist,
    )
    resnet = next(model for model in snapshot["models"] if model["id"] == "resnet_50")
    assert resnet["builds"][0]["artifact_sha256"] == artifact["artifact_sha256"]
    # The fresh build carries one whole-model fingerprint for each stage its profile benchmarks.
    assert resnet["benchmark_fingerprints"] == {
        "w16a16": {
            stage: benchmark_fingerprint(ROOT, models["resnet_50"], "w16a16", {"model": resnet["builds"][0]}, stage)
            for stage in ("performance", "accuracy")
        }
    }
    package_dir = tmp_path / "packages" / "resnet_50/w16a16/packages/default"
    package_dir.mkdir(parents=True)
    package_dir.joinpath("registry-publication.json").write_text(
        json.dumps(
            {
                "packages": [
                    {
                        "model_id": "resnet_50",
                        "build_profile_id": "w16a16",
                        "package_id": "default",
                        "run_id": "package-run",
                        "artifact_sha256": "b" * 64,
                        "size_bytes": 123,
                        "manifest_sha256": "c" * 64,
                        "package_fingerprint": "c" * 64,
                        "component_run_ids": {"model": result["runs"][0]["run_id"]},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    snapshot = build_catalog_snapshot(
        repository=ROOT,
        branch="feature/models",
        git_sha="a" * 40,
        compiled_dir=dist,
        package_dir=tmp_path / "packages",
    )
    resnet = next(model for model in snapshot["models"] if model["id"] == "resnet_50")
    assert resnet["packages"] == [
        {
            "package_id": "default",
            "build_profile_id": "w16a16",
            "run_id": "package-run",
            "artifact_sha256": "b" * 64,
            "size_bytes": 123,
            "package_fingerprint": "c" * 64,
            "component_run_ids": {"model": result["runs"][0]["run_id"]},
        }
    ]


def test_publish_does_not_record_inherited_catalog_entries(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    calls: list[tuple[str, str, dict | None, str]] = []

    result = publish_compilations(
        repository=ROOT,
        dist_dir=dist,
        api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        bucket="artifacts",
        kms_key_id=None,
        environment="staging",
        branch="feature/docs",
        git_sha="a" * 40,
        github_run_id="1234",
        github_run_attempt="1",
        github_run_url="https://github.com/sima-neat/models/actions/runs/1234",
        request=lambda *args: calls.append(args) or {},
        artifact_store=FakeStore(),
    )

    assert result["count"] == 0
    assert result["runs"] == []
    assert calls == []


@pytest.mark.parametrize(
    ("rebuilt", "message"),
    [
        (False, "compiled MPK must be named resnet_50_w16a16_mpk.tar.gz, found resnet_50_mpk.tar.gz"),
        (True, "archive does not match the compile output manifest"),
    ],
)
def test_publish_rejects_archive_not_named_or_bound_to_output_manifest(
    tmp_path: Path, rebuilt: bool, message: str
) -> None:
    dist = _packaged_result(tmp_path)
    result_path = dist / "resnet_50" / "w16a16" / "model" / "compile-result.json"
    result = json.loads(result_path.read_text())
    if rebuilt:
        # The result names the right file but records a checksum the compile output manifest never saw.
        result["sha256"] = "0" * 64
    else:
        outputs_path = result_path.parent.parent / "compile-outputs.json"
        outputs = json.loads(outputs_path.read_text())
        renamed = (result_path.parent / result["archive"]).rename(result_path.parent / "resnet_50_mpk.tar.gz")
        outputs["outputs"][0]["mpk_path"] = f"model/{renamed.name}"
        outputs_path.write_text(json.dumps(outputs))
        result["archive"] = renamed.name
    result_path.write_text(json.dumps(result))
    calls = []
    store = FakeStore()

    with pytest.raises(ValidationError, match=message):
        publish_compilations(
            repository=ROOT,
            dist_dir=dist,
            api_url="https://registry.example.invalid",
            aws_region="us-west-2",
            bucket="artifacts",
            kms_key_id=None,
            environment="staging",
            branch="develop",
            git_sha="a" * 40,
            github_run_id="1234",
            github_run_attempt="1",
            github_run_url="https://github.com/sima-neat/models/actions/runs/1234",
            request=lambda *args: calls.append(args),
            artifact_store=store,
        )

    assert calls == []
    assert store.objects == []


def test_publish_retry_reuses_idempotency_keys_across_run_attempts(tmp_path: Path) -> None:
    dist = _packaged_result(tmp_path)

    def publish(attempt: str) -> list[tuple[str, str, dict | None, str]]:
        calls: list[tuple[str, str, dict | None, str]] = []

        def request(method: str, path: str, body: dict | None, key: str) -> dict:
            calls.append((method, path, body, key))
            return {"run_id": "00000000-0000-4000-8000-000000000001"} if path == "/v1/runs" else {"ok": True}

        publish_compilations(
            repository=ROOT,
            dist_dir=dist,
            api_url="https://registry.example.invalid",
            aws_region="us-west-2",
            bucket="artifacts",
            kms_key_id=None,
            environment="staging",
            branch="develop",
            git_sha="a" * 40,
            github_run_id="1234",
            github_run_attempt=attempt,
            github_run_url="https://github.com/sima-neat/models/actions/runs/1234",
            request=request,
            artifact_store=FakeStore(),
        )
        return calls

    assert publish("1") == publish("2")


def test_conversion_input_keeps_the_model_card_the_browser_links_to() -> None:
    from model_registry.conversion import FIELDS
    from model_registry.registry import _conversion_input

    source = {
        **dict.fromkeys(FIELDS, "value"),
        "run_id": "conversion-run",
        "artifact_id": "artifact",
        "conversion_fingerprint": "f" * 64,
    }
    metadata = _conversion_input(source, {"model_card": "https://example.test/card"})["metadata"]

    assert metadata["model_card"] == "https://example.test/card"
    assert metadata["conversion_run_id"] == "conversion-run"


def _direct_source_models() -> dict:
    """The models whose catalog entries need no saved conversion selection."""
    return {
        model_id: model
        for model_id, model in load_models(ROOT).items()
        if model["components"][0]["source"]["type"] != "conversion"
    }


def test_catalog_snapshot_reuses_unchanged_compile_runs() -> None:
    models = _direct_source_models()
    compiler_version = resolve_model_compiler(ROOT)["identity"]
    first = build_catalog_snapshot(
        repository=ROOT,
        branch="develop",
        git_sha="a" * 40,
        compiled_dir=None,
        previous={
            "models": [
                {
                    "id": model_id,
                    "builds": [
                        {
                            "build_profile_id": entry["build_profile_id"],
                            "component_id": component_id,
                            "compile_fingerprint": entry["compile_fingerprint"],
                            "artifact_sha256": "e" * 64,
                            "run_id": f"00000000-0000-4000-8000-{index:012d}",
                        }
                        for entry in build_matrix(
                            models,
                            [model_id],
                            repository=ROOT,
                            compiler_version=compiler_version,
                        )["include"]
                        for component_id in entry["component_ids"]
                    ],
                }
                for index, model_id in enumerate(models, 1)
            ]
        },
    )

    assert first["catalog_revision"] == "a" * 40
    assert len(first["taxonomy_sha256"]) == 64
    assert first["catalog_inputs"] == catalog_inputs(ROOT)
    assert "version" not in first["taxonomy"]
    assert first["taxonomy"]["architectures"]["resnet"]["description"]
    assert json.loads(json.dumps(first))["taxonomy"] == first["taxonomy"]
    assert all("taxonomy_version" not in model["categories"] for model in first["models"])
    entries = {model["id"]: model for model in first["models"]}
    assert entries["qwen3_5_0_8b"]["parameter_count_billion"] == 0.8
    assert entries["gemma_4_e2b_it_textonly"]["parameter_count_billion"] == 5.1
    assert "parameter_count_billion" not in entries["resnet_50"]


def test_every_catalog_model_states_whether_it_is_downloadable() -> None:
    """`sima-cli` refuses or allows a download by this field, so a carried-forward entry needs it too."""
    models = load_models(ROOT)
    licenses = json.loads((ROOT / LICENSES_RELATIVE_PATH).read_text(encoding="utf-8"))
    older_catalog = {
        "models": [{"id": model_id, "license": model["license"], "builds": []} for model_id, model in models.items()]
    }

    catalog = build_catalog_snapshot(
        repository=ROOT,
        branch="develop",
        git_sha="a" * 40,
        previous=older_catalog,
        incremental=True,
    )

    assert {entry["id"]: entry["license"].get("downloadable") for entry in catalog["models"]} == {
        model_id: licenses[model["license"]["spdx"]]["downloadable"] for model_id, model in models.items()
    }


def test_catalog_refuses_downloads_of_a_model_with_an_unlisted_license(monkeypatch) -> None:
    model = load_models(ROOT)["resnet_50"]
    model["license"]["spdx"] = "LicenseRef-Unlisted"
    monkeypatch.setattr("model_registry.registry.load_models", lambda root: {"resnet_50": model})

    [entry] = build_catalog_snapshot(repository=ROOT, branch="develop", git_sha="a" * 40, incremental=True)["models"]

    assert entry["license"] == {**model["license"], "downloadable": False}


def test_catalog_records_benchmark_fingerprints_bound_to_their_compile_runs() -> None:
    models = _direct_source_models()
    model = models["resnet_50"]
    matrix = build_matrix(
        models,
        sorted(models),
        repository=ROOT,
        compiler_version=COMPILER_IDENTITY,
    )["include"]

    def snapshot(run_prefix: str) -> dict:
        previous = {
            "models": [
                {
                    "id": model_id,
                    "builds": [
                        {
                            "build_profile_id": entry["build_profile_id"],
                            "component_id": component_id,
                            "compile_fingerprint": entry["compile_fingerprint"],
                            "artifact_sha256": "e" * 64,
                            "run_id": f"{run_prefix}-{index:012d}",
                        }
                        for index, entry in enumerate(matrix, 1)
                        if entry["model_id"] == model_id
                        for component_id in entry["component_ids"]
                    ],
                }
                for model_id in models
            ]
        }
        document = build_catalog_snapshot(repository=ROOT, branch="develop", git_sha="a" * 40, previous=previous)
        return next(item for item in document["models"] if item["id"] == "resnet_50")

    resnet = snapshot("00000000-0000-4000-8000")
    builds = {build["build_profile_id"]: {"model": build} for build in resnet["builds"]}
    assert all(
        set(build["model"])
        == {
            "build_profile_id",
            "compile_invocation_id",
            "component_id",
            "compile_fingerprint",
            "artifact_sha256",
            "run_id",
        }
        for build in builds.values()
    )
    # Each profile records one fingerprint per stage it benchmarks.
    assert resnet["benchmark_fingerprints"] == {
        profile_id: {
            stage: benchmark_fingerprint(ROOT, model, profile_id, builds[profile_id], stage)
            for stage in ("performance", "accuracy")
        }
        for profile_id in ("w16a16", "w8a8", "w8a16")
    }
    w8a8 = resnet["benchmark_fingerprints"]["w8a8"]
    assert w8a8["performance"] != w8a8["accuracy"]

    # A new compile run of identical inputs still needs its own benchmarks.
    rebuilt = snapshot("00000000-0000-4000-9000")
    assert [build["compile_fingerprint"] for build in rebuilt["builds"]] == [
        build["compile_fingerprint"] for build in resnet["builds"]
    ]
    for profile_id, fingerprints in resnet["benchmark_fingerprints"].items():
        for stage, fingerprint in fingerprints.items():
            assert rebuilt["benchmark_fingerprints"][profile_id][stage] != fingerprint


def test_incremental_catalog_keeps_prior_builds_for_missing_changed_invocations(monkeypatch) -> None:
    models = load_models(ROOT)
    compiler_version = resolve_model_compiler(ROOT)["identity"]
    invocation = build_matrix(
        models,
        ["resnet_50"],
        ["w16a16"],
        repository=ROOT,
        compiler_version=compiler_version,
    )["include"][0]
    changed = dict(invocation, compile_fingerprint="f" * 64)
    monkeypatch.setattr("model_registry.registry.build_matrix", lambda *args, **kwargs: {"include": [changed]})
    prior_build = {
        "build_profile_id": "w16a16",
        "compile_invocation_id": invocation["compile_invocation_id"],
        "component_id": "model",
        "compile_fingerprint": "e" * 64,
        "artifact_sha256": "d" * 64,
        "run_id": "00000000-0000-4000-8000-000000000001",
    }
    prior_benchmark_fingerprints = {"w16a16": {"performance": "a" * 64}}

    snapshot = build_catalog_snapshot(
        repository=ROOT,
        branch="develop",
        git_sha="a" * 40,
        previous={
            "models": [
                {"id": "resnet_50", "builds": [prior_build], "benchmark_fingerprints": prior_benchmark_fingerprints},
            ]
        },
        incremental=True,
    )

    resnet = next(model for model in snapshot["models"] if model["id"] == "resnet_50")
    assert resnet["builds"] == [prior_build]
    # The prior build's benchmark fingerprints stay visible with it while the replacement is pending.
    assert resnet["benchmark_fingerprints"] == prior_benchmark_fingerprints
    assert snapshot["pending_builds"] == [
        {
            "model_id": "resnet_50",
            "build_profile_id": "w16a16",
            "compile_invocation_id": invocation["compile_invocation_id"],
            "component_ids": ["model"],
            "compile_fingerprint": "f" * 64,
        }
    ]


def test_selected_same_fingerprint_rebuild_replaces_package_after_component_publication(
    monkeypatch,
    tmp_path: Path,
) -> None:
    models = load_models(ROOT)
    compiler_version = resolve_model_compiler(ROOT)["version"]
    invocation = build_matrix(
        models,
        ["resnet_50"],
        ["w16a16"],
        repository=ROOT,
        compiler_version=compiler_version,
    )["include"][0]
    monkeypatch.setattr("model_registry.registry.build_matrix", lambda *args, **kwargs: {"include": [invocation]})
    old_run_id = "00000000-0000-4000-8000-000000000001"
    new_run_id = "00000000-0000-4000-8000-000000000002"
    prior_build = {
        "build_profile_id": "w16a16",
        "compile_invocation_id": invocation["compile_invocation_id"],
        "component_id": "model",
        "compile_fingerprint": invocation["compile_fingerprint"],
        "artifact_sha256": "a" * 64,
        "run_id": old_run_id,
    }
    prior_package = {
        "package_id": "default",
        "build_profile_id": "w16a16",
        "run_id": "00000000-0000-4000-8000-000000000003",
        "artifact_sha256": "b" * 64,
        "size_bytes": 100,
        "package_fingerprint": "c" * 64,
        "component_run_ids": {"model": old_run_id},
    }
    selected_matrix = tmp_path / "selected-matrix.json"
    selected_matrix.write_text(json.dumps({"include": [invocation]}), encoding="utf-8")

    initial = build_catalog_snapshot(
        repository=ROOT,
        branch="develop",
        git_sha="d" * 40,
        selected_matrix=selected_matrix,
        previous={"models": [{"id": "resnet_50", "builds": [prior_build], "packages": [prior_package]}]},
        incremental=True,
    )

    resnet = next(model for model in initial["models"] if model["id"] == "resnet_50")
    assert resnet["builds"][0]["run_id"] == old_run_id
    assert resnet["builds"][0]["compile_fingerprint"] == invocation["compile_fingerprint"]
    assert resnet["packages"] == []
    assert initial["pending_builds"] == []

    compiled_dir = tmp_path / "compiled"
    component_dir = compiled_dir / "resnet_50" / "w16a16" / "model"
    component_dir.mkdir(parents=True)
    component_dir.joinpath("registry-publication.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "model_id": "resnet_50",
                        "build_profile_id": "w16a16",
                        "component_id": "model",
                        "run_id": new_run_id,
                        "artifact_sha256": "d" * 64,
                        "compile_fingerprint": invocation["compile_fingerprint"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    component_published = build_catalog_snapshot(
        repository=ROOT,
        branch="develop",
        git_sha="d" * 40,
        compiled_dir=compiled_dir,
        previous=initial,
        incremental=True,
    )
    resnet = next(model for model in component_published["models"] if model["id"] == "resnet_50")
    assert resnet["builds"][0]["run_id"] == new_run_id
    assert resnet["packages"] == []

    package_dir = tmp_path / "packages" / "resnet_50" / "w16a16" / "packages" / "default"
    package_dir.mkdir(parents=True)
    package_dir.joinpath("registry-publication.json").write_text(
        json.dumps(
            {
                "packages": [
                    {
                        "model_id": "resnet_50",
                        "build_profile_id": "w16a16",
                        "package_id": "default",
                        "run_id": "00000000-0000-4000-8000-000000000004",
                        "artifact_sha256": "e" * 64,
                        "size_bytes": 200,
                        "manifest_sha256": "f" * 64,
                        "package_fingerprint": "f" * 64,
                        "component_run_ids": {"model": new_run_id},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    complete = build_catalog_snapshot(
        repository=ROOT,
        branch="develop",
        git_sha="d" * 40,
        compiled_dir=compiled_dir,
        package_dir=tmp_path / "packages",
        previous=component_published,
        incremental=True,
    )
    resnet = next(model for model in complete["models"] if model["id"] == "resnet_50")
    assert resnet["packages"][0]["component_run_ids"] == {"model": new_run_id}


def test_publish_catalog_reads_current_then_publishes_complete_snapshot(monkeypatch) -> None:
    calls: list[tuple[str, str, dict | None, str]] = []
    read_urls: list[str] = []

    previous = {"models": []}
    target_catalog = {"canonical_sha256": "c" * 64, "catalog_revision": "a" * 40, "document": previous}
    monkeypatch.setattr(
        "model_registry.registry.build_catalog_snapshot",
        lambda **kwargs: {
            "schema_version": 2,
            "repository": "sima-neat/models",
            "git_ref": "refs/heads/develop",
            "catalog_revision": "a" * 40,
            "taxonomy_sha256": "b" * 64,
            "taxonomy": {},
            "models": [],
            "pending_builds": [],
        },
    )

    def request(method: str, path: str, body: dict | None, key: str) -> dict:
        calls.append((method, path, body, key))
        return {"stored": True}

    def read_request(url: str) -> dict:
        read_urls.append(url)
        return {"catalog": target_catalog}

    result = publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://models-registry.example.invalid",
        aws_region="us-west-2",
        branch="develop",
        git_sha="a" * 40,
        request=request,
        read_request=read_request,
    )

    assert result["registry"] == {"stored": True}
    assert read_urls == [
        "https://models-registry.example.invalid/v1/repositories/sima-neat/models/"
        "catalogs/current?git_ref=refs%2Fheads%2Fdevelop"
    ]
    assert calls[0][0:2] == ("POST", "/v1/repositories/sima-neat/models/catalogs/" + "a" * 40 + "/snapshots")
    assert calls[0][2] == {"initialize": False, "previous_snapshot": "c" * 64, "catalog": result["catalog"]}
    assert calls[0][3] == (
        "models-catalog-develop-" + "a" * 40 + "-" + "c" * 16 + "-" + canonical_sha256(calls[0][2])[:16]
    )


@pytest.mark.parametrize("branch", ["develop", "main"])
@pytest.mark.parametrize(
    "model_id,profile",
    [
        ("resnet_50", "w8a8"),
        ("hrnet_w32", "w8a8"),
        ("rf_detr_nano", "w8a8_mixed_w16a16"),
    ],
)
def test_approved_onnx_catalog_and_manual_benchmark_use_the_same_fingerprint(
    monkeypatch,
    tmp_path,
    branch,
    model_id,
    profile,
):
    """Also cover Main entries copied unchanged because their conversion was not selected."""
    from tests.test_report_publication import performance_report, publish, registered_build

    model = load_models(ROOT)[model_id]
    model["build-on-demand"] = True
    components = [item["id"] for item in model["components"]]
    builds = registered_build(tmp_path / "_compiled", model_id, profile, components)
    legacy = [
        {
            "build_profile_id": profile,
            "component_id": name,
            "compile_invocation_id": profile,
            "run_id": "old-run",
            "artifact_sha256": "e" * 64,
            "compile_fingerprint": "f" * 64,
        }
        for name in components
    ]
    previous = {
        "id": model_id,
        "builds": legacy,
        "packages": [],
        "benchmark_fingerprints": {profile: {"performance": "d" * 64}},
        "approved_deployments": {
            profile: {
                "deployment_id": "selected",
                "requirements": {
                    "invocations": [
                        {
                            "id": profile,
                            "component_ids": components,
                            "compile_fingerprint": "f" * 64,
                        }
                    ],
                    "packages": [],
                },
                "artifacts": [
                    {"component_id": name, "run_id": build["run_id"], "artifact_name": "mpk"}
                    for name, build in builds.items()
                ],
            }
        },
    }
    # A selected profile stays on demand, so its entry keeps the profile's build requirements.
    previous |= {"build_on_demand": True, "build_requirements": {profile: {}}}
    registry = FakeCatalogRegistry({name: ("a" * 40, {"models": [previous]}) for name in ("develop", "main")})
    reads = []

    def read(url):
        reads.append(url)
        if "/catalogs/current?" in url:
            return registry.read(url)
        build = next(build for build in builds.values() if f"/runs/{build['run_id']}/artifacts/mpk" in url)
        return {"artifact": {"sha256": build["artifact_sha256"]}}

    monkeypatch.setattr("model_registry.registry.load_models", lambda root: {model_id: model})
    result = publish_catalog(
        repository=ROOT,
        branch=branch,
        git_sha="b" * 40,
        api_url="https://writer.example.invalid",
        read_api_url="https://reader.example.invalid",
        aws_region="us-west-2",
        read_request=read,
        request=registry.request,
    )
    entry = result["catalog"]["models"][0]
    assert entry["builds"] == legacy  # Approved outputs remain server-owned.
    assert previous["benchmark_fingerprints"][profile]["performance"] == "d" * 64
    _, measurement = publish(tmp_path, model_id, profile, "performance", performance_report(components))
    assert entry["benchmark_fingerprints"][profile]["performance"] == measurement["benchmark_fingerprint"]
    assert entry["benchmark_fingerprints"][profile]["performance"] != "d" * 64
    assert len([url for url in reads if "/artifacts/mpk" in url]) == len(components)


def test_approved_profile_without_a_benchmark_declaration_drops_legacy_fingerprints(monkeypatch):
    from model_registry.registry import _refresh_approved_benchmarks

    # Old automatic measurements must not survive approval after a declaration is removed.
    model_id = "gpt_oss_20b"
    model = load_models(ROOT)[model_id]
    model.pop("performance", None)
    model.pop("accuracy", None)
    monkeypatch.setattr("model_registry.registry.load_and_validate_model", lambda *args: model)
    document = {
        "git_ref": "refs/heads/develop",
        "models": [
            {
                "id": model_id,
                "builds": [],
                "approved_deployments": {"w4a16": {}},
                "benchmark_fingerprints": {"w4a16": {"accuracy": "a" * 64}},
            }
        ],
    }
    _refresh_approved_benchmarks(ROOT, document, document, "https://reader.example.invalid", lambda url: {})
    assert "benchmark_fingerprints" not in document["models"][0]


def test_publish_catalog_keys_bind_dispatch_specific_documentation_receipts(monkeypatch) -> None:
    calls: list[tuple[str, str, dict | None, str]] = []
    target_catalog = {"canonical_sha256": "c" * 64, "catalog_revision": "b" * 40, "document": {"models": []}}
    monkeypatch.setattr(
        "model_registry.registry.publish_model_documentation",
        lambda **kwargs: {"fixture": {"run_id": kwargs["github_run_url"].rsplit("/", 1)[-1]}},
    )
    monkeypatch.setattr(
        "model_registry.registry.build_catalog_snapshot",
        lambda **kwargs: {"documentation": kwargs["documentation_receipts"]},
    )

    def publish(github_run_url: str) -> None:
        publish_catalog(
            repository=ROOT,
            api_url="https://registry.example.invalid",
            read_api_url="https://models-registry.example.invalid",
            aws_region="us-west-2",
            branch="develop",
            git_sha="a" * 40,
            bucket="artifacts",
            environment="staging",
            github_run_url=github_run_url,
            request=lambda *args: calls.append(args) or {"stored": True},
            read_request=lambda _: {"catalog": target_catalog},
        )

    publish("https://github.example.invalid/actions/runs/123")
    publish("https://github.example.invalid/actions/runs/456")

    assert calls[0][2] != calls[1][2]
    assert calls[0][3] != calls[1][3]


def test_publish_catalog_reads_current_catalog_after_documentation(monkeypatch) -> None:
    events: list[str] = []
    target_catalog = {"canonical_sha256": "c" * 64, "catalog_revision": "b" * 40, "document": {"models": []}}
    monkeypatch.setattr(
        "model_registry.registry.publish_model_documentation",
        lambda **kwargs: events.append("documentation") or {},
    )
    monkeypatch.setattr(
        "model_registry.registry.build_catalog_snapshot",
        lambda **kwargs: events.append("build") or {"models": []},
    )

    publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://models-registry.example.invalid",
        aws_region="us-west-2",
        branch="develop",
        git_sha="a" * 40,
        bucket="artifacts",
        environment="staging",
        request=lambda method, *args: events.append(method) or {"stored": True},
        read_request=lambda _: events.append("read current") or {"catalog": target_catalog},
    )

    assert events == ["read current", "documentation", "read current", "build", "POST"]


def _cataloged_revision(model_ids) -> dict:
    """A catalog at revision ``a`` * 40 that holds a documentation receipt for each of ``model_ids``."""
    return {
        "canonical_sha256": "c" * 64,
        "catalog_revision": "a" * 40,
        "document": {
            "models": [
                {"id": model_id, "documentation": {"format": "markdown", "run_id": f"run-{model_id}"}, "builds": []}
                for model_id in model_ids
            ]
        },
    }


def test_publish_catalog_reuses_documentation_receipts_of_a_cataloged_revision(monkeypatch) -> None:
    target_catalog = _cataloged_revision(_catalog_models(load_models(ROOT)))
    receipts = {model["id"]: model["documentation"] for model in target_catalog["document"]["models"]}
    snapshots: list[dict] = []

    def publish_documentation(**kwargs):
        raise AssertionError("a cataloged revision must not publish new documentation runs")

    monkeypatch.setattr("model_registry.registry.publish_model_documentation", publish_documentation)
    monkeypatch.setattr(
        "model_registry.registry.build_catalog_snapshot",
        lambda **kwargs: snapshots.append(kwargs["documentation_receipts"]) or {"models": []},
    )

    publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://models-registry.example.invalid",
        aws_region="us-west-2",
        branch="develop",
        git_sha="A" * 40,
        bucket="artifacts",
        environment="staging",
        github_run_url="https://github.example.invalid/actions/runs/456",
        request=lambda *args: {"stored": True},
        read_request=lambda _: {"catalog": target_catalog},
    )

    assert snapshots == [receipts]


def test_publish_catalog_publishes_documentation_for_a_model_the_cataloged_revision_lacks(monkeypatch) -> None:
    """A run that selected fewer models cataloged this revision, so its receipts lack a model this run adds."""
    model_ids = sorted(_catalog_models(load_models(ROOT)))
    target_catalog = _cataloged_revision(model_ids[1:])
    published: list[set[str]] = []
    monkeypatch.setattr(
        "model_registry.registry.publish_model_documentation",
        lambda **kwargs: published.append(set(kwargs["previous_receipts"])) or {},
    )
    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", lambda **kwargs: {"models": []})

    publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://models-registry.example.invalid",
        aws_region="us-west-2",
        branch="develop",
        git_sha="a" * 40,
        bucket="artifacts",
        environment="staging",
        request=lambda *args: {"stored": True},
        read_request=lambda _: {"catalog": target_catalog},
    )

    assert published == [set(model_ids[1:])]


def test_publish_catalog_publishes_documentation_when_a_cataloged_model_has_none(monkeypatch) -> None:
    target_catalog = {
        "canonical_sha256": "c" * 64,
        "catalog_revision": "a" * 40,
        "document": {"models": [{"id": "resnet_50", "builds": []}]},
    }
    published: list[str] = []
    monkeypatch.setattr(
        "model_registry.registry.publish_model_documentation",
        lambda **kwargs: published.append(kwargs["git_sha"]) or {"resnet_50": {"run_id": "new-run"}},
    )
    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", lambda **kwargs: {"models": []})

    publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://models-registry.example.invalid",
        aws_region="us-west-2",
        branch="develop",
        git_sha="a" * 40,
        bucket="artifacts",
        environment="staging",
        request=lambda *args: {"stored": True},
        read_request=lambda _: {"catalog": target_catalog},
    )

    assert published == ["a" * 40]


def _stage_catalog_build(
    tmp_path: Path,
    packages: list[dict],
    *,
    runtime_files: bool = False,
    listed_runtime_files: list[dict] | None = None,
    download: bool = False,
) -> Path:
    """Stage resnet_50/w16a16 from a fake registry, and with ``download`` fetch its files as the DevKit does. With
    ``runtime_files`` the package holds a tokenizer, which its metadata lists unless ``listed_runtime_files`` says
    otherwise."""
    dist = _packaged_result(tmp_path)
    source_archive = next(dist.glob("resnet_50/w16a16/model/*_mpk.tar.gz"))
    payload = source_archive.read_bytes()
    run_id = "00000000-0000-4000-8000-000000000001"
    descriptors = []
    package_payload = b""
    if runtime_files:
        content = b'{"version":"1.0"}'
        descriptors = [{"path": "model/tokenizer.json", "sha256": hashlib.sha256(content).hexdigest()}]
        if listed_runtime_files is not None:
            descriptors = listed_runtime_files
        archive = tmp_path / "package.zip"
        with zipfile.ZipFile(archive, "w") as package:
            package.writestr("model/tokenizer.json", content)
            package.writestr("unrelated.txt", "do not restore")
        package_payload = archive.read_bytes()
        packages = [
            {
                "package_id": "default",
                "build_profile_id": "w16a16",
                "run_id": "package-run",
                "artifact_sha256": hashlib.sha256(package_payload).hexdigest(),
                "size_bytes": len(package_payload),
                "component_run_ids": {"model": run_id},
            }
        ]
    catalog = {
        "catalog_revision": "a" * 40,
        "models": [
            {
                "id": "resnet_50",
                "builds": [
                    {
                        "build_profile_id": "w16a16",
                        "compile_invocation_id": "w16a16",
                        "component_id": "model",
                        "run_id": run_id,
                        "artifact_sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
                "packages": packages,
            }
        ],
    }

    def read(url: str) -> dict:
        if "/catalogs/current?" in url:
            return {"catalog": {"document": catalog}}
        if url.endswith("/artifacts/mpk"):
            return {
                "artifact": {
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                    "download_url": "https://download.example.invalid/mpk",
                }
            }
        if url.endswith("/artifacts/package"):
            return {
                "artifact": {
                    "sha256": hashlib.sha256(package_payload).hexdigest(),
                    "size_bytes": len(package_payload),
                    "download_url": "https://download.example.invalid/package",
                    "metadata": (
                        {"runtime_files": descriptors, "component_run_ids": {"model": run_id}} if runtime_files else {}
                    ),
                }
            }
        raise AssertionError(url)

    def download_nothing(url: str) -> bytes:
        raise AssertionError(f"staging downloaded {url}")

    result = stage_catalog_build(
        repository=ROOT,
        output_dir=tmp_path / "staged",
        api_url="https://registry.example.invalid",
        branch="develop",
        catalog_revision="a" * 40,
        model_id="resnet_50",
        build_profile_id="w16a16",
        compile_invocation_id="w16a16",
        read_request=read,
        download_request=download_nothing,
    )
    assert result["count"] == 1
    if download:
        download_build(
            tmp_path / "staged",
            "resnet_50",
            "w16a16",
            read=read,
            download=lambda url: payload if url.endswith("/mpk") else package_payload,
        )
    return tmp_path / "staged" / "resnet_50" / "w16a16"


def test_stage_catalog_build_stages_the_mpk_by_compile_run_without_its_bytes(tmp_path: Path) -> None:
    profile = _stage_catalog_build(tmp_path, [])

    source = next(tmp_path.glob("dist/resnet_50/w16a16/model/*_mpk.tar.gz"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    assert (profile / "model" / "registry-publication.json").is_file()
    assert not list((profile / "model").glob("*_mpk.tar.gz"))
    # Staged builds carry the manifest a fresh compile writes, so later stages read both alike.
    assert json.loads((profile / "compile-outputs.json").read_text(encoding="utf-8")) == {
        "model_id": "resnet_50",
        "build_profile_id": "w16a16",
        "compile_invocation_id": "w16a16",
        "outputs": [{"component_id": "model", "mpk_path": f"model/{source.name}", "mpk_sha256": digest}],
    }
    # The DevKit downloads the MPK from its compile run.
    assert json.loads((profile / "build-files.json").read_text(encoding="utf-8")) == {
        "api_url": "https://registry.example.invalid",
        "files": [
            {
                "path": f"model/{source.name}",
                "run_id": "00000000-0000-4000-8000-000000000001",
                "artifact": "mpk",
                "sha256": digest,
                "size_bytes": source.stat().st_size,
            }
        ],
        "runtime_package": None,
    }


def test_download_build_fetches_the_staged_mpk_the_compile_outputs_name(tmp_path: Path) -> None:
    profile = _stage_catalog_build(tmp_path, [], download=True)

    output = json.loads((profile / "compile-outputs.json").read_text(encoding="utf-8"))["outputs"][0]
    assert hashlib.sha256((profile / output["mpk_path"]).read_bytes()).hexdigest() == output["mpk_sha256"]


def test_stage_catalog_build_writes_the_receipt_of_the_profile_default_package(tmp_path: Path) -> None:
    package = {
        "package_id": "default",
        "build_profile_id": "w16a16",
        "run_id": "00000000-0000-4000-8000-000000000002",
        "artifact_sha256": "b" * 64,
        "size_bytes": 123,
        "package_fingerprint": "c" * 64,
        "component_run_ids": {"model": "00000000-0000-4000-8000-000000000001"},
    }
    other_profile = {**package, "build_profile_id": "w8a8", "run_id": "00000000-0000-4000-8000-000000000003"}

    profile = _stage_catalog_build(tmp_path, [other_profile, package])

    # The benchmarks read the package run from the same receipt publish-package writes.
    receipt = profile / "packages" / "default" / "registry-publication.json"
    assert json.loads(receipt.read_text(encoding="utf-8")) == {"packages": [{"model_id": "resnet_50", **package}]}


def test_stage_catalog_build_writes_no_package_receipt_without_a_cataloged_package(tmp_path: Path) -> None:
    other_profile = {
        "package_id": "default",
        "build_profile_id": "w8a8",
        "run_id": "00000000-0000-4000-8000-000000000003",
    }

    profile = _stage_catalog_build(tmp_path, [other_profile])

    assert not (profile / "packages").exists()


@pytest.mark.parametrize(
    "timing",
    [
        {"scope": "workflow", "started_at": "2026-08-13T00:00:00Z", "finished_at": "2026-08-13T01:00:00Z"},
        {"scope": "compile_recipe", "started_at": "2026-08-13T02:00:00Z", "finished_at": "2026-08-13T01:00:00Z"},
        {"scope": "compile_recipe", "started_at": "2026-08-13T00:00:00", "finished_at": "2026-08-13T01:00:00"},
        {"scope": "compile_recipe", "started_at": "invalid", "finished_at": "2026-08-13T01:00:00Z"},
        {},
        None,
    ],
)
def test_compile_timing_rejects_invalid_intervals(tmp_path: Path, timing) -> None:
    path = tmp_path / "compile-timing.json"
    path.write_text(json.dumps(timing))
    with pytest.raises(ValidationError, match="invalid compile timing"):
        _compile_timing(path)


def test_compile_timing_is_required_and_normalized_to_utc(tmp_path: Path) -> None:
    path = tmp_path / "compile-timing.json"
    with pytest.raises(ValidationError, match="invalid compile timing"):
        _compile_timing(path)
    path.write_text(
        json.dumps(
            {
                "scope": "compile_recipe",
                "started_at": "2026-08-13T00:00:00Z",
                "finished_at": "2026-08-13T01:29:52Z",
            }
        )
    )
    assert _compile_timing(path) == {
        "scope": "compile_recipe",
        "started_at": "2026-08-13T00:00:00+00:00",
        "finished_at": "2026-08-13T01:29:52+00:00",
    }


def test_publish_preserves_runner_audit_without_changing_compile_identity(tmp_path):
    dist = _packaged_result(tmp_path)
    path = dist / "resnet_50/w16a16/model/compile-result.json"
    original = json.loads(path.read_text())
    runner = {
        "requested_runner_class": "default",
        "runner_class": "default",
        "requested_runner_market": "on-demand",
        "runner_market": "on-demand",
        "runner_actual_market": "on-demand",
        "runner_name": "runner-test",
        "runner_instance_id": "i-test",
        "runner_instance_type": "c8gd.4xlarge",
        "runner_approval_id": "sima-neat/models:resnet_50",
        "runner_approval_spec_revision": "a" * 64,
    }

    def publish():
        calls = []

        def request(method, endpoint, body, key):
            calls.append((endpoint, body, key))
            return {"run_id": "compile-run"} if endpoint == "/v1/runs" else {"ok": True}

        result = publish_compilations(
            repository=ROOT,
            dist_dir=dist,
            api_url="https://registry.example.invalid",
            aws_region="us-west-2",
            bucket="artifacts",
            kms_key_id=None,
            environment="staging",
            branch="feature/models",
            git_sha="a" * 40,
            github_run_id="1234",
            github_run_attempt="1",
            github_run_url="https://example.invalid/run",
            request=request,
            artifact_store=FakeStore(),
        )
        parameters = next(body["parameters"] for endpoint, body, _ in calls if endpoint.endswith("/parameters"))
        return calls[0], parameters, result

    before, legacy_parameters, legacy_result = publish()
    original["provenance"].update(runner)
    path.write_text(json.dumps(original))
    after, parameters, result = publish()
    assert {field: parameters[field] for field in runner} == runner
    assert all(field not in legacy_parameters for field in runner)
    assert before == after  # Includes run fingerprint and idempotency key.
    assert result["runs"][0]["artifact_sha256"] == legacy_result["runs"][0]["artifact_sha256"]
    assert parameters["build_fingerprint"] == legacy_parameters["build_fingerprint"]


def test_package_run_retains_provenance_when_artifact_is_only_an_mpk(tmp_path):
    packages, assembled = _assembled_package(tmp_path)
    path = next(packages.rglob("package-result.json"))
    result = json.loads(path.read_text())
    result["manifest"]["provenance"].update(
        {
            "runner_market": "on-demand",
            "runner_instance_id": "i-test",
            "runner_actual_market": "on-demand",
            "runner_approval_spec_revision": "b" * 64,
        }
    )
    path.write_text(json.dumps(result))
    calls = []

    def request(method, endpoint, body, key):
        calls.append((endpoint, body))
        return {"run_id": "package-run"} if endpoint == "/v1/runs" else {"ok": True}

    published = _publish_packages(packages, request, FakeStore())
    parameters = next(body["parameters"] for endpoint, body in calls if endpoint.endswith("/parameters"))
    assert parameters["provenance"] == result["manifest"]["provenance"]
    assert published["packages"][0]["artifact_sha256"] == assembled["sha256"]


@pytest.mark.parametrize("continuing_revision", [False, True])
@pytest.mark.parametrize("published_package", [False, True])
def test_progress_publication_does_not_reimport_base_packages(
    monkeypatch,
    tmp_path: Path,
    continuing_revision: bool,
    published_package: bool,
) -> None:
    """A sibling publisher must not fill a pending profile from a moving base."""
    target_profile = {
        "id": "resnet_50",
        "builds": [
            {
                "build_profile_id": "w16a16",
                "component_id": "model",
                "compile_fingerprint": "old",
                "run_id": "target-build",
            }
        ],
        "packages": (
            [{"build_profile_id": "w16a16", "package_id": "default", "run_id": "target-package"}]
            if published_package
            else []
        ),
    }
    base_profile = {
        "id": "resnet_50",
        "builds": [
            {
                "build_profile_id": "w16a16",
                "component_id": "model",
                "compile_fingerprint": "new",
                "run_id": "base-build",
            }
        ],
        "packages": [{"build_profile_id": "w16a16", "package_id": "default", "run_id": "base-package"}],
    }
    target = {
        "canonical_sha256": "c" * 64,
        "catalog_revision": ("a" if continuing_revision else "b") * 40,
        "document": {"models": [target_profile]},
    }
    matrix = [
        {
            "model_id": "resnet_50",
            "build_profile_id": "w16a16",
            "component_ids": ["model"],
            "compile_fingerprint": "new",
        }
    ]
    monkeypatch.setattr("model_registry.registry._head_matrix", lambda *args: matrix)
    captured = {}

    def build_snapshot(**kwargs):
        captured.update(kwargs)
        return kwargs["previous"]

    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", build_snapshot)
    selected = tmp_path / "selected.json"
    result = publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://models-registry.example.invalid",
        aws_region="us-west-2",
        branch="feature",
        git_sha="a" * 40,
        base_branches=["develop"],
        selected_matrix=selected,
        request=lambda *args: {"stored": True},
        read_request=lambda url: {
            "catalog": ({"document": {"models": [base_profile]}} if url.endswith("develop") else target)
        },
    )
    profile = result["catalog"]["models"][0]
    expected = target_profile if continuing_revision else base_profile
    assert profile["packages"] == expected["packages"]
    assert profile["builds"] == expected["builds"]
    # Retrying initialization must not drop packages already published this revision.
    assert captured["selected_matrix"] == (None if continuing_revision else selected)


@pytest.mark.parametrize("continuing_revision", [False, True])
@pytest.mark.parametrize("has_previous", [False, True])
def test_deferred_conversion_inheritance_respects_catalog_revision(monkeypatch, continuing_revision, has_previous):
    """Unselected conversion entries keep their complete branch state during progress."""
    prior = {
        "id": "deferred",
        "builds": [],
        "build_requirements": {"unchanged": "requirements"},
        "packages": [{"build_profile_id": "w16a16", "package_id": "default", "run_id": "target-package"}],
    }
    base = {**prior, "packages": [{**prior["packages"][0], "run_id": "base-package"}]}
    pending = {
        "model_id": "deferred",
        "build_profile_id": "w16a16",
        "component_ids": ["model"],
        "compile_fingerprint": "target-fingerprint",
    }
    target_document = {"models": [prior] if has_previous else [], "pending_builds": [pending] if has_previous else []}
    registry = FakeCatalogRegistry(
        {
            "feature": (("a" if continuing_revision else "b") * 40, target_document),
            "develop": ("d" * 40, {"models": [base], "pending_builds": []}),
        }
    )
    monkeypatch.setattr("model_registry.registry.load_models", lambda root: {"deferred": object()})
    monkeypatch.setattr("model_registry.registry._catalog_models", lambda models: {})
    monkeypatch.setattr("model_registry.registry._head_matrix", lambda *args: [])
    monkeypatch.setattr(
        "model_registry.registry.build_catalog_snapshot",
        lambda **kwargs: {"git_ref": "refs/heads/feature", **kwargs["previous"]},
    )
    result = publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        branch="feature",
        git_sha="a" * 40,
        base_branches=["develop"],
        request=registry.request,
        read_request=registry.read,
    )["catalog"]
    expected = [prior] if has_previous else ([] if continuing_revision else [base])
    assert result["models"] == expected
    assert result.get("pending_builds", []) == ([pending] if has_previous else [])


@pytest.mark.parametrize("continuing_revision", [False, True])
def test_main_seeds_a_new_revision_with_the_builds_develop_finished(monkeypatch, continuing_revision):
    """A re-run of the same revision keeps the builds its first snapshot listed."""

    def catalog(origin):
        return {
            "models": [
                {
                    "id": "x",
                    "packages": [],
                    "builds": [
                        {
                            "build_profile_id": "w8a8",
                            "component_id": "model",
                            "compile_fingerprint": "k",
                            "run_id": origin,
                        }
                    ],
                }
            ]
        }

    target = {
        "catalog_revision": ("a" if continuing_revision else "b") * 40,
        "canonical_sha256": "c" * 64,
        "document": catalog("main"),
    }
    monkeypatch.setattr("model_registry.registry.load_models", lambda root: {"x": object()})
    monkeypatch.setattr("model_registry.registry._catalog_models", lambda models: models)
    monkeypatch.setattr(
        "model_registry.registry._head_matrix",
        lambda *args: [
            {"model_id": "x", "build_profile_id": "w8a8", "component_ids": ["model"], "compile_fingerprint": "k"},
        ],
    )
    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", lambda **kwargs: kwargs["previous"])
    monkeypatch.setattr("model_registry.registry._refresh_approved_benchmarks", lambda *args, **kwargs: None)
    result = publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        branch="main",
        git_sha="a" * 40,
        request=lambda *args: {"stored": True},
        read_request=lambda url: {"catalog": {"document": catalog("develop")} if url.endswith("develop") else target},
    )["catalog"]
    assert [build["run_id"] for build in result["models"][0]["builds"]] == [
        "main" if continuing_revision else "develop",
    ]


def test_deferred_conversion_inheritance_leaves_base_branch_selections_to_the_registry(monkeypatch):
    """A dispatch that selects other conversions must not post a base branch's approved builds as its own."""
    automatic = {"build_profile_id": "w16a16", "component_id": "model", "run_id": "base-build"}
    base = {
        "id": "deferred",
        "builds": [automatic],
        "packages": [{"run_id": "base-package"}],
        "approved_deployments": {"w8a8": {"run_id": "approved"}},
        "branch_deployments": {"w8a16": {"run_id": "branch"}},
        # The registry rejects fingerprints of a profile whose builds the snapshot does not hold.
        "benchmark_fingerprints": {"w8a8": {"accuracy": "a"}, "w8a16": {"accuracy": "b"}, "w16a16": {"accuracy": "c"}},
    }
    monkeypatch.setattr("model_registry.registry.load_models", lambda root: {"deferred": object()})
    monkeypatch.setattr("model_registry.registry._catalog_models", lambda models: {})
    monkeypatch.setattr("model_registry.registry._head_matrix", lambda *args: [])
    registry = FakeCatalogRegistry({"develop": ("d" * 40, {"models": [base], "pending_builds": []})})
    monkeypatch.setattr(
        "model_registry.registry.build_catalog_snapshot",
        lambda **kwargs: {"git_ref": "refs/heads/feature", **kwargs["previous"]},
    )
    result = publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        branch="feature",
        git_sha="a" * 40,
        base_branches=["develop"],
        request=registry.request,
        read_request=registry.read,
    )["catalog"]
    assert result["models"] == [
        {
            "id": "deferred",
            "builds": [automatic],
            "packages": [{"run_id": "base-package"}],
            "benchmark_fingerprints": {"w16a16": {"accuracy": "c"}},
        }
    ]


@pytest.mark.parametrize("continuing_revision", [False, True])
def test_progress_publication_keeps_the_prior_pending_order_and_clears_only_its_builds(
    monkeypatch, caplog, continuing_revision
):
    """The registry compares a progress snapshot's pending list with its own, entry for entry and in order."""

    def pending(model_id, fingerprint):
        return {
            "model_id": model_id,
            "build_profile_id": "w16a16",
            "component_ids": ["model"],
            "compile_fingerprint": fingerprint,
        }

    ours, theirs, later = pending("dfine_n", "d" * 64), pending("yolo26x_pose", "y" * 64), pending("densenet", "n" * 64)
    planned = [{"id": item["model_id"], "builds": []} for item in (ours, theirs, later)]
    registry = FakeCatalogRegistry(
        {
            "feature": (
                ("a" if continuing_revision else "b") * 40,
                {"models": planned, "pending_builds": [ours, theirs, later]},
            ),
            "develop": ("d" * 40, {"models": [], "pending_builds": []}),
        }
    )
    # The snapshot builder publishes our build, but lists the inherited entries in another order and adds one
    # a base branch started pending meanwhile.
    built = {
        "git_ref": "refs/heads/feature",
        "models": [
            {
                "id": "dfine_n",
                "builds": [{"build_profile_id": "w16a16", "component_id": "model", "compile_fingerprint": "d" * 64}],
            },
            *planned[1:],
        ],
        "pending_builds": [later, theirs, pending("new_model", "e" * 64)],
    }
    monkeypatch.setattr("model_registry.registry.load_models", lambda root: {})
    monkeypatch.setattr("model_registry.registry._catalog_models", lambda models: {})
    monkeypatch.setattr("model_registry.registry._head_matrix", lambda *args: [])
    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", lambda **kwargs: dict(built))
    result = publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        branch="feature",
        git_sha="a" * 40,
        base_branches=["develop"],
        request=registry.request,
        read_request=registry.read,
    )["catalog"]
    if continuing_revision:
        assert result["pending_builds"] == [theirs, later]
        assert "new_model/w16a16 is not pending in this catalog revision" in caplog.text
    else:
        assert result["pending_builds"] == built["pending_builds"]


def test_progress_publication_leaves_a_catalog_without_a_pending_list_alone(monkeypatch):
    """A branch catalog from before the pending list keeps the list the snapshot builder computes."""
    target = {"catalog_revision": "a" * 40, "canonical_sha256": "c" * 64, "document": {"models": []}}
    built = {
        "models": [],
        "pending_builds": [
            {
                "model_id": "dfine_n",
                "build_profile_id": "w16a16",
                "component_ids": ["model"],
                "compile_fingerprint": "d" * 64,
            }
        ],
    }
    monkeypatch.setattr("model_registry.registry.load_models", lambda root: {})
    monkeypatch.setattr("model_registry.registry._catalog_models", lambda models: {})
    monkeypatch.setattr("model_registry.registry._head_matrix", lambda *args: [])
    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", lambda **kwargs: dict(built))
    result = publish_catalog(
        repository=ROOT,
        api_url="https://registry.example.invalid",
        read_api_url="https://registry.example.invalid",
        aws_region="us-west-2",
        branch="feature",
        git_sha="a" * 40,
        base_branches=["develop"],
        request=lambda *args: {"stored": True},
        read_request=lambda url: {"catalog": {"document": {"models": []}} if url.endswith("develop") else target},
    )["catalog"]
    assert result["pending_builds"] == built["pending_builds"]


def _conflicting_publishers(monkeypatch, conflicts: int, error: str = "HTTP 409 catalog_snapshot_conflict"):
    """Publish dfine_n while other publishers replace the catalog before each of the first `conflicts` POSTs."""

    def build(model_id):
        return {"build_profile_id": "w16a16", "component_id": "model", "compile_fingerprint": model_id[0] * 64}

    def pending(model_id):
        return {
            "model_id": model_id,
            "build_profile_id": "w16a16",
            "component_ids": ["model"],
            "compile_fingerprint": model_id[0] * 64,
        }

    catalog = {
        "catalog_revision": "a" * 40,
        "canonical_sha256": "0" * 64,
        "document": {"models": [], "pending_builds": [pending("dfine_n"), pending("yolo26n"), pending("vit")]},
    }
    calls = {"load_models": 0, "_head_matrix": 0, "reads": 0, "posts": [], "sleeps": []}

    def read(url):
        calls["reads"] += 1
        return {"catalog": json.loads(json.dumps(catalog))}

    def request(method, path, body, key):
        calls["posts"].append((body, key))
        if len(calls["posts"]) <= conflicts:
            # Another build publishes between this publisher's read and its POST.
            other = "yolo26n" if len(calls["posts"]) == 1 else f"other_{len(calls['posts'])}"
            catalog["document"]["models"].append({"id": other, "builds": [build(other)]})
            catalog["document"]["pending_builds"] = [
                item for item in catalog["document"]["pending_builds"] if item["model_id"] != other
            ]
            catalog["canonical_sha256"] = str(len(calls["posts"])) * 64
            raise RegistryPublicationError(f"{method} {path}: artifact registry {error}: catalog changed")
        return {"stored": True}

    def snapshot(**kwargs):
        # The real builder keeps the prior catalog's builds and adds this job's receipt.
        models = [*kwargs["previous"]["models"], {"id": "dfine_n", "builds": [build("dfine_n")]}]
        return {"models": sorted(models, key=lambda model: model["id"]), "pending_builds": []}

    def merge(sources, matrix):
        return {"models": list(sources[0]["models"])}

    monkeypatch.setattr(
        "model_registry.registry.load_models",
        lambda root: calls.__setitem__("load_models", calls["load_models"] + 1) or {},
    )
    monkeypatch.setattr(
        "model_registry.registry._head_matrix",
        lambda *args: calls.__setitem__("_head_matrix", calls["_head_matrix"] + 1) or [],
    )
    monkeypatch.setattr("model_registry.registry.merge_catalog_sources", merge)
    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", snapshot)
    monkeypatch.setattr(
        "model_registry.registry.time", SimpleNamespace(sleep=calls["sleeps"].append, monotonic=lambda: 0)
    )

    def publish():
        return publish_catalog(
            repository=ROOT,
            api_url="https://registry.example.invalid",
            read_api_url="https://registry.example.invalid",
            aws_region="us-west-2",
            branch="develop",
            git_sha="a" * 40,
            request=request,
            read_request=read,
        )

    return publish, calls, pending


def test_catalog_conflict_rereads_the_catalog_and_publishes_both_builds(monkeypatch) -> None:
    publish, calls, pending = _conflicting_publishers(monkeypatch, conflicts=1)

    result = publish()

    assert result["registry"] == {"stored": True}
    assert calls["reads"] == 2
    first, second = calls["posts"]
    assert first[0]["previous_snapshot"] == "0" * 64
    assert [model["id"] for model in first[0]["catalog"]["models"]] == ["dfine_n"]
    # The second snapshot replaces the other publisher's catalog and keeps its build beside this one.
    assert second[0]["previous_snapshot"] == "1" * 64
    assert second[0]["initialize"] is False
    assert [model["id"] for model in second[0]["catalog"]["models"]] == ["dfine_n", "yolo26n"]
    assert second[0]["catalog"]["pending_builds"] == [pending("vit")]
    assert second[1] == "models-catalog-develop-" + "a" * 40 + "-" + "1" * 16 + "-" + canonical_sha256(second[0])[:16]
    assert result["catalog"] == second[0]["catalog"]
    # The checkout is loaded once, however often the catalog is read.
    assert (calls["load_models"], calls["_head_matrix"]) == (1, 1)
    assert len(calls["sleeps"]) == 1 and 0.2 <= calls["sleeps"][0] <= 2


def test_catalog_conflict_reads_each_approved_checksum_once(monkeypatch) -> None:
    publish, calls, _ = _conflicting_publishers(monkeypatch, conflicts=2)
    caches = []
    monkeypatch.setattr(
        "model_registry.registry._refresh_approved_benchmarks", lambda *args, digests: caches.append(digests)
    )

    publish()

    assert len(caches) == 3
    assert all(cache is caches[0] for cache in caches)


def test_other_publication_errors_are_not_retried(monkeypatch) -> None:
    publish, calls, _ = _conflicting_publishers(monkeypatch, conflicts=1, error="HTTP 409 catalog_revision_conflict")

    with pytest.raises(RegistryPublicationError, match="catalog_revision_conflict"):
        publish()

    assert (calls["reads"], len(calls["posts"]), calls["sleeps"]) == (1, 1, [])


def test_catalog_conflict_retries_stop_at_the_time_limit(monkeypatch) -> None:
    from model_registry.registry import CATALOG_CONFLICT_RETRY_SECONDS

    publish, calls, _ = _conflicting_publishers(monkeypatch, conflicts=100)
    clock = iter([0, 60, CATALOG_CONFLICT_RETRY_SECONDS - 1, CATALOG_CONFLICT_RETRY_SECONDS])
    monkeypatch.setattr("model_registry.registry.time.monotonic", lambda: next(clock))  # the helper's stand-in

    with pytest.raises(RegistryPublicationError, match="catalog_snapshot_conflict"):
        publish()

    # The clock is read once to set the limit and once after each conflict; the third conflict is past it.
    assert (calls["reads"], len(calls["posts"]), len(calls["sleeps"])) == (3, 3, 2)
    assert calls["load_models"] == 1


@pytest.mark.parametrize("same_revision", [False, True])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("on_demand", [False, True])
def test_forced_rebuild_checks_revision_before_publication(
    monkeypatch,
    tmp_path,
    same_revision,
    force,
    published,
    on_demand,
):
    selected = tmp_path / "selected.json"
    selected.write_text(
        json.dumps(
            {
                "include": [
                    {
                        "model_id": "resnet_50",
                        "build_profile_id": "w16a16",
                        "compile_invocation_id": "w16a16",
                    }
                ]
            }
        )
    )
    target = {
        "catalog_revision": ("a" if same_revision else "b") * 40,
        "canonical_sha256": "c" * 64,
        "document": {
            "models": [
                {
                    "id": "resnet_50",
                    "builds": [],
                    "build_on_demand": on_demand,
                    "packages": [{"build_profile_id": "w16a16", "package_id": "default"}] if published else [],
                }
            ]
        },
    }
    monkeypatch.setattr("model_registry.registry._head_matrix", lambda *args: [])
    snapshots = []
    writes = []

    def build_snapshot(**kwargs):
        snapshots.append(kwargs)
        return kwargs["previous"]

    monkeypatch.setattr("model_registry.registry.build_catalog_snapshot", build_snapshot)

    def publish():
        return publish_catalog(
            repository=ROOT,
            api_url="https://registry.example.invalid",
            read_api_url="https://models-registry.example.invalid",
            aws_region="us-west-2",
            branch="feature",
            git_sha="a" * 40,
            selected_matrix=selected,
            force_rebuild_all=force,
            read_request=lambda url: {"catalog": target},
            request=lambda *args: writes.append(args) or {"stored": True},
        )

    if same_revision and force and published and not on_demand:
        with pytest.raises(ValidationError, match="new Git revision"):
            publish()
        assert not snapshots
        assert not writes
    else:
        publish()
        assert len(writes) == 1
        assert snapshots[0]["selected_matrix"] == (None if same_revision else selected)


def test_iam_registry_reads_sign_only_the_configured_api(monkeypatch):
    import io

    import model_registry.registry as registry

    base = "https://private.example.test"
    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", base)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    calls = []

    def signed(self, method, path, body, key):
        calls.append((self.api_url, self.region, method, path))
        return {"authenticated": True}

    monkeypatch.setattr(registry.SigV4RegistryClient, "request", signed)
    monkeypatch.setattr("model_registry.fetch.urlopen", lambda request, timeout: io.BytesIO(b'{"public": true}'))
    assert registry._public_registry_json(base + "/v1/repositories") == {"authenticated": True}
    assert calls == [(base, "us-west-2", "GET", "/v1/repositories")]
    for url in [
        "https://private.example.test.attacker.test/v1/repositories",
        "https://s3.example.test/object",
        base + "/other",
    ]:
        assert registry._public_registry_json(url) == {"public": True}
    assert len(calls) == 1


def test_iam_registry_reads_require_a_region(monkeypatch):
    import model_registry.registry as registry

    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", "https://private.example.test")
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    with pytest.raises(RegistryPublicationError, match="AWS_REGION is required"):
        registry._public_registry_json("https://private.example.test/v1/repositories")


def test_private_conversion_reader_keeps_dataset_credentials_separate(monkeypatch):
    import subprocess

    import model_registry.registry as registry

    base = "https://private.example.test"
    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", base)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    for name in ("ACCESS_KEY_ID", "SECRET_ACCESS_KEY", "SESSION_TOKEN"):
        monkeypatch.setenv("AWS_" + name, "dataset-" + name)
        monkeypatch.setenv("MODEL_REGISTRY_READ_AWS_" + name, "registry-" + name)
    commands, configs = [], []

    def request(command, **kwargs):
        commands.append(command)
        configs.append(kwargs["input"])
        return subprocess.CompletedProcess(command, 0, '{"artifact": {}}\n200', "")

    monkeypatch.setattr(registry.subprocess, "run", request)
    assert registry._public_registry_json(base + "/v1/runs/run/artifacts/onnx") == {"artifact": {}}
    assert 'user = "registry-ACCESS_KEY_ID:registry-SECRET_ACCESS_KEY"' in configs[0]
    assert 'header = "x-amz-security-token: registry-SESSION_TOKEN"' in configs[0]
    assert "dataset-" not in configs[0]
    # Any process on the runner can read curl's arguments, so no credential appears in them.
    assert not any("registry-" in argument or "dataset-" in argument for argument in commands[0])
    import os

    assert os.environ["AWS_ACCESS_KEY_ID"] == "dataset-ACCESS_KEY_ID"


REGISTRY_API = "https://registry.example.invalid"
COMPILED_MODEL = b"compiled model"
COMPILED_BUILD_FILE = BuildFile(
    "model/model.tar.gz", "00000000-0000-4000-8000-000000000001", "mpk",
    hashlib.sha256(COMPILED_MODEL).hexdigest(), len(COMPILED_MODEL),
)  # fmt: skip


def fake_registry_download(
    monkeypatch: pytest.MonkeyPatch, responses: list[Exception | bytes]
) -> tuple[Callable[[str], dict], list[str], list[float]]:
    """A registry that records COMPILED_BUILD_FILE and signs a new link on every read of it, with each download
    answered by the next response. Returns the read, the links downloaded, and the backoff sleeps."""
    import io

    reads, links, sleeps = [], [], []

    def read(url: str) -> dict:
        assert url == f"{REGISTRY_API}/v1/runs/{COMPILED_BUILD_FILE.run_id}/artifacts/mpk"
        reads.append(url)
        return {"artifact": {
            "sha256": COMPILED_BUILD_FILE.sha256, "size_bytes": COMPILED_BUILD_FILE.size_bytes,
            "download_url": f"https://objects.example.invalid/model.tar.gz?signature={len(reads)}",
        }}  # fmt: skip

    def urlopen(request, timeout):
        links.append(request.full_url)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(response)

    monkeypatch.setattr("model_registry.fetch.urlopen", urlopen)
    monkeypatch.setattr("model_registry.fetch.time.sleep", sleeps.append)
    monkeypatch.setattr("model_registry.fetch.random.uniform", lambda low, high: 0.5)
    return read, links, sleeps


def _signed(*signatures: int) -> list[str]:
    return [f"https://objects.example.invalid/model.tar.gz?signature={signature}" for signature in signatures]


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionResetError(104, "Connection reset by peer"),
        # The server closed the connection before the declared size arrived.
        COMPILED_MODEL[:8],
        # The link signed for the first attempt expired before it was used.
        HTTPError(_signed(1)[0], 403, "Forbidden", {}, None),
    ],
    ids=["dropped", "cut_off", "expired_link"],
)
def test_a_failed_download_is_retried_through_a_link_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception | bytes
) -> None:
    read, links, sleeps = fake_registry_download(monkeypatch, [failure, COMPILED_MODEL])

    path = download_build_file(read, REGISTRY_API, tmp_path, COMPILED_BUILD_FILE)

    assert path == tmp_path / "model" / "model.tar.gz"
    assert path.read_bytes() == COMPILED_MODEL
    assert links == _signed(1, 2)
    assert sleeps == [1.5]
    assert sorted(item.name for item in path.parent.iterdir()) == ["model.tar.gz"]


@pytest.mark.parametrize(
    ("response", "error", "message"),
    [
        (HTTPError(_signed(1)[0], 404, "Not Found", {}, None), FetchError, "after 1 attempt(s): HTTP Error 404"),
        (b"compiled modeL", ValidationError, "model.tar.gz: download failed SHA-256 verification"),
        (COMPILED_MODEL + b"!", ValidationError, "model.tar.gz: download exceeds its declared size"),
    ],
    ids=["missing", "other_sha256", "oversized"],
)
def test_a_download_that_cannot_succeed_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: Exception | bytes, error: type, message: str
) -> None:
    read, links, sleeps = fake_registry_download(monkeypatch, [response])

    with pytest.raises(error, match=re.escape(message)):
        download_build_file(read, REGISTRY_API, tmp_path, COMPILED_BUILD_FILE)

    assert links == _signed(1)
    assert sleeps == []
    assert list((tmp_path / "model").iterdir()) == []


def test_a_download_stops_after_its_last_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read, links, sleeps = fake_registry_download(monkeypatch, [COMPILED_MODEL[:8]] * REGISTRY_DOWNLOAD_ATTEMPTS)

    with pytest.raises(
        FetchError,
        match=re.escape(
            f"model/model.tar.gz after 5 attempt(s): the download ended after 8 of {len(COMPILED_MODEL)} bytes"
        ),
    ):
        download_build_file(read, REGISTRY_API, tmp_path, COMPILED_BUILD_FILE)

    assert links == _signed(1, 2, 3, 4, 5)
    assert sleeps == [1.5, 2.5, 4.5, 8.5]
    assert list((tmp_path / "model").iterdir()) == []


def test_package_publication_records_runtime_files_for_retained_builds(tmp_path):
    packages, assembled = _assembled_package(tmp_path, runtime_files=True)
    calls = {}

    def request(method, path, body, key):
        calls[path] = body
        return {"run_id": "package-run"} if path == "/v1/runs" else {"ok": True}

    _publish_packages(packages, request, FakeStore())
    artifact = calls["/v1/runs/package-run/artifacts/package"]
    file = next(item for item in assembled["manifest"]["files"] if item["path"] == "model/tokenizer.json")
    assert artifact["media_type"] == "application/zip"
    assert artifact["metadata"]["runtime_files"] == [{"path": file["path"], "sha256": file["sha256"]}]


@pytest.mark.parametrize("runtime_files", [False, True])
def test_package_publication_excludes_declared_resources_from_runtime_files(tmp_path, monkeypatch, runtime_files):
    import model_registry.package as package_module

    model = load_model(ROOT / "models/resnet_50")
    resource_root = tmp_path / "resources"
    (resource_root / "voices").mkdir(parents=True)
    payloads = {"config.json": b"{}", "voices/a.json": b"[]"}
    for name, content in payloads.items():
        (resource_root / name).write_bytes(content)
    model["resources"] = {
        "runtime": {
            "source": {
                "repository": "example/runtime",
                "revision": "0" * 40,
                "files": {
                    name: {"sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}
                    for name, content in payloads.items()
                },
            },
            "install_path": "runtime",
        }
    }

    class LocalFetcher:
        def __init__(self, _cache_dir):
            pass

        def fetch(self, spec):
            return resource_root / spec.uri.split("@" + "0" * 40 + "/", 1)[1], True

    monkeypatch.setattr(package_module, "load_and_validate_model", lambda *_args: model)
    monkeypatch.setattr(package_module, "Fetcher", LocalFetcher)
    monkeypatch.setattr("model_registry.registry.load_models", lambda *_args: {model["id"]: model})
    packages, assembled = _assembled_package(tmp_path, runtime_files=runtime_files)
    calls = {}

    def request(method, path, body, key):
        calls[path] = body
        return {"run_id": "package-run"} if path == "/v1/runs" else {"ok": True}

    _publish_packages(packages, request, FakeStore())

    metadata = calls["/v1/runs/package-run/artifacts/package"]["metadata"]
    assert assembled["manifest"]["resources"][0]["paths"] == ["runtime/config.json", "runtime/voices/a.json"]
    if runtime_files:
        assert metadata["runtime_files"] == [
            {
                "path": "model/tokenizer.json",
                "sha256": hashlib.sha256(b'{"version":"1.0"}').hexdigest(),
            }
        ]
    else:
        assert "runtime_files" not in metadata


def test_retained_build_restores_declared_package_runtime_files(tmp_path):
    from model_registry.runtime_files import read_runtime_files

    staged = _stage_catalog_build(tmp_path, [], runtime_files=True)
    # The stage job names the package; the DevKit downloads it and restores the runtime files.
    assert not (staged / "model/tokenizer.json").exists()
    assert json.loads((staged / "build-files.json").read_text(encoding="utf-8"))["runtime_package"]["run_id"] == (
        "package-run"
    )

    profile = _stage_catalog_build(tmp_path / "downloaded", [], runtime_files=True, download=True)
    assert (profile / "model/tokenizer.json").read_bytes() == b'{"version":"1.0"}'
    assert read_runtime_files(profile) == [
        {
            "path": "model/tokenizer.json",
            "sha256": hashlib.sha256(b'{"version":"1.0"}').hexdigest(),
        }
    ]
    assert not (profile / "unrelated.txt").exists()
    assert not (profile / "packages/default/package.zip").exists()


def test_staging_rejects_a_package_that_lists_no_runtime_files(tmp_path: Path) -> None:
    # Publication lists runtime_files only when there are some, so an empty list is a broken registry record.
    with pytest.raises(ValidationError, match="package run package-run: runtime_files must be a non-empty list"):
        _stage_catalog_build(tmp_path, [], runtime_files=True, listed_runtime_files=[])

    assert not (tmp_path / "staged" / "resnet_50" / "w16a16" / "build-files.json").exists()


def test_staging_rejects_the_signed_read_api_the_devkit_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", "https://registry.example.invalid/")

    with pytest.raises(
        ValidationError,
        match=re.escape(
            "cannot stage from https://registry.example.invalid: it is the registry API this job reads with credentials"
        ),
    ):
        _stage_catalog_build(tmp_path, [])

    assert not (tmp_path / "staged").exists()
    # A public read URL beside a configured signed-read API stages.
    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", "https://private.example.invalid")
    assert (_stage_catalog_build(tmp_path / "public", []) / "build-files.json").is_file()
