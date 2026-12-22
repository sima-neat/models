import hashlib
import io
from urllib.error import HTTPError

import pytest
from model_registry import fetch, registry_http
from model_registry.registry_http import RegistryPublicationError


@pytest.mark.parametrize("name", ["mpk", "package", "llima", "file-" + "a" * 64, "onnx"])
def test_board_retries_denied_artifacts_only_at_trusted_iam_endpoint(tmp_path, monkeypatch, name):
    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", "https://iam.example")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    data = b"synthetic build"
    run = "00000000-0000-4000-8000-000000000001"
    item = fetch.BuildFile("model/output", run, name, hashlib.sha256(data).hexdigest(), len(data))
    profile = tmp_path / "superpoint/w8a16"
    profile.mkdir(parents=True)
    fetch.StagedBuildFiles("https://public.example", (item,)).write(profile)

    def denied(request, timeout):
        raise HTTPError(request.full_url, 403, "restricted", {}, io.BytesIO(b"{}"))

    def signed(client, method, path, body, key):
        assert (client.api_url, method, path) == ("https://iam.example", "GET", f"/v1/runs/{run}/artifacts/{name}")
        return {"artifact": {"sha256": item.sha256, "size_bytes": len(data), "download_url": "https://cdn.example"}}

    monkeypatch.setattr(fetch, "urlopen", denied)
    monkeypatch.setattr(registry_http.SigV4RegistryClient, "_curl_request", signed)
    fetch.download_build(tmp_path, "superpoint", "w8a16", download=lambda url: data)
    assert (profile / item.path).read_bytes() == data


def test_a_failed_signed_retry_reports_the_public_denial_too(monkeypatch):
    monkeypatch.setenv("MODEL_REGISTRY_IAM_READ_API_URL", "https://iam.example")
    monkeypatch.setenv("AWS_REGION", "us-west-2")

    def denied(request, timeout):
        body = b'{"error": {"code": "download_restricted", "message": "fixture"}}'
        raise HTTPError(request.full_url, 403, "restricted", {}, io.BytesIO(body))

    def refused(client, method, path, body, key):
        raise RegistryPublicationError("artifact registry HTTP 403 unknown_error: request rejected")

    monkeypatch.setattr(fetch, "urlopen", denied)
    monkeypatch.setattr(registry_http.SigV4RegistryClient, "_curl_request", refused)
    url = "https://public.example/v1/runs/00000000-0000-4000-8000-000000000001/artifacts/mpk"
    with pytest.raises(RegistryPublicationError) as failure:
        registry_http.read_registry_json_authenticated(url)
    assert "public artifact registry HTTP 403 download_restricted" in str(failure.value)
    assert "the signed retry also failed: GET /v1/runs/" in str(failure.value)
