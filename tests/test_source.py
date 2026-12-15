from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml
from model_registry.errors import SourcePolicyError
from model_registry.source import SourceSpec, redact_url, source_identity

DIGEST = "a" * 64
REVISION = "0123456789abcdef0123456789abcdef01234567"
ROOT = Path(__file__).resolve().parents[1]
GITHUB_RELEASE_FILE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-obb.pt"
GITHUB_RELEASE_DOWNLOAD = re.compile(
    r"github\.com(?::443)?/(?:repos/)?[\w.-]+/[\w.-]+/releases/(?:download|assets)/", re.IGNORECASE
)
# A GitHub release file or a Meta AI Research checkpoint: no commit or hash addresses it, so its owner can replace or
# delete it. Hostnames match in any case and with the explicit default port, as SourceSpec.resolve_url accepts both.
REPLACEABLE_FILE = re.compile(rf"{GITHUB_RELEASE_DOWNLOAD.pattern}|dl\.fbaipublicfiles\.com(?::443)?/", re.IGNORECASE)


def test_hugging_face_uri_resolves_full_commit() -> None:
    source = SourceSpec(
        uri=f"hf://models/owner/repository@{REVISION}/nested/model.onnx",
        sha256=DIGEST,
        size_bytes=10,
    )
    assert source.resolve_url() == (f"https://huggingface.co/owner/repository/resolve/{REVISION}/nested/model.onnx")
    assert source.filename == "model.onnx"


@pytest.mark.parametrize("repo_type", ["datasets", "spaces"])
def test_hugging_face_non_model_repo_types(repo_type: str) -> None:
    source = SourceSpec(
        uri=f"hf://{repo_type}/owner/repository@{REVISION}/data/file.bin",
        sha256=DIGEST,
        size_bytes=10,
    )
    assert source.resolve_url().startswith(f"https://huggingface.co/{repo_type}/owner/repository/resolve/{REVISION}/")


@pytest.mark.parametrize(
    "uri",
    [
        "hf://models/owner/repository@main/model.onnx",
        "http://huggingface.co/owner/repository/model.onnx",
        "https://user:secret@huggingface.co/owner/repository/model.onnx",
        "https://huggingface.co/owner/repository/resolve/main/model.onnx",
        f"https://huggingface.co/owner/repository/resolve/{REVISION}/model.onnx?token=secret",
        f"https://huggingface.co:444/owner/repository/resolve/{REVISION}/model.onnx",
        "https://unapproved.example/model.onnx",
        f"hf://models/owner/repository@{REVISION}/../model.onnx",
    ],
)
def test_mutable_or_unapproved_sources_fail(uri: str) -> None:
    source = SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10)
    with pytest.raises(SourcePolicyError):
        source.resolve_url()


def test_redaction_removes_credentials_query_and_fragment() -> None:
    value = redact_url("https://user:secret@example.test/model.onnx?token=top-secret#fragment")
    assert value == "https://example.test/model.onnx"
    assert "secret" not in value


@pytest.mark.parametrize(
    "uri",
    [
        "https://artifacts.stg.neat.sima.ai/models-onnx/rf_detr_small/latest/model.onnx",
        f"https://artifacts.stg.neat.sima.ai/other/{DIGEST}/123-1/model.onnx",
    ],
)
def test_approved_hosts_reject_sources_outside_bounded_paths(uri: str) -> None:
    with pytest.raises(SourcePolicyError):
        SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10).resolve_url()


def test_github_release_file_addressed_by_tag_is_a_source() -> None:
    source = SourceSpec(uri=GITHUB_RELEASE_FILE, sha256=DIGEST, size_bytes=10)
    assert source.resolve_url() == GITHUB_RELEASE_FILE
    assert source.filename == "yolov8n-obb.pt"


@pytest.mark.parametrize("path", ["LICENSE", "licenses/LICENSE"])
def test_github_raw_file_requires_a_full_commit(path: str) -> None:
    uri = f"https://raw.githubusercontent.com/NVlabs/SegFormer/{REVISION}/{path}"
    source = SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10)
    assert source.resolve_url() == uri
    assert source.filename == "LICENSE"


OPENMMLAB_CHECKPOINT = (
    "https://download.openmmlab.com/mmsegmentation/v0.5/hrnet/fcn_hr18_512x512_160k_ade20k/"
    "fcn_hr18_512x512_160k_ade20k_20200614_214426-ca961836.pth"
)


def test_openmmlab_released_checkpoint_is_a_source() -> None:
    source = SourceSpec(uri=OPENMMLAB_CHECKPOINT, sha256=DIGEST, size_bytes=10)
    assert source.resolve_url() == OPENMMLAB_CHECKPOINT
    assert source.filename == "fcn_hr18_512x512_160k_ade20k_20200614_214426-ca961836.pth"


@pytest.mark.parametrize(
    "path",
    [
        "mmsegmentation/v0.5/hrnet/fcn_hr18_512x512_160k_ade20k/fcn_hr18_512x512_160k_ade20k.pth",
        "mmsegmentation/latest/hrnet/fcn_hr18/fcn_hr18_20200614_214426-ca961836.pth",
        "mmsegmentation/v0.5/hrnet/fcn_hr18/fcn_hr18_20200614_214426-ca961836.onnx",
        "mmsegmentation/v0.5/fcn_hr18_20200614_214426-ca961836.pth",
        "misc/v0.5/hrnet/fcn_hr18/fcn_hr18_20200614_214426-ca961836.pth",
    ],
)
def test_other_openmmlab_files_are_not_sources(path: str) -> None:
    with pytest.raises(SourcePolicyError, match="released checkpoint"):
        SourceSpec(uri=f"https://download.openmmlab.com/{path}", sha256=DIGEST, size_bytes=10).resolve_url()


META_RESEARCH_CHECKPOINT = "https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth"


@pytest.mark.parametrize(
    ("uri", "filename"),
    [
        (META_RESEARCH_CHECKPOINT, "dino_resnet50_pretrain.pth"),
        ("https://dl.fbaipublicfiles.com/dino/x.pth", "x.pth"),
    ],
)
def test_meta_research_released_checkpoint_is_a_source(uri: str, filename: str) -> None:
    source = SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10)
    assert source.resolve_url() == uri
    assert source.filename == filename


@pytest.mark.parametrize(
    "path",
    [
        "dino_resnet50_pretrain.pth",
        "dino/dino_resnet50_pretrain/dino_resnet50_pretrain.onnx",
        "dino/dino_resnet50_pretrain/",
        "Dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth",
        "dino/dino resnet50/dino_resnet50_pretrain.pth",
    ],
)
def test_other_meta_research_files_are_not_sources(path: str) -> None:
    with pytest.raises(SourcePolicyError, match="released .pth checkpoint"):
        SourceSpec(uri=f"https://dl.fbaipublicfiles.com/{path}", sha256=DIGEST, size_bytes=10).resolve_url()


BIG_VISION_OBJECT = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=1711547605575873"


@pytest.mark.parametrize(
    ("uri", "filename"),
    [
        (BIG_VISION_OBJECT, "paligemma_tokenizer.model"),
        ("https://storage.googleapis.com/big_vision/siglip/weights.npz?generation=1", "weights.npz"),
        (BIG_VISION_OBJECT.replace("storage.googleapis.com", "Storage.GoogleAPIs.com:443"), 
         "paligemma_tokenizer.model"),
    ],
)
def test_big_vision_object_addressed_by_generation_is_a_source(uri: str, filename: str) -> None:
    source = SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10)
    assert source.resolve_url() == uri
    assert source.filename == filename


@pytest.mark.parametrize(
    "uri",
    [
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?",
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=",
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=latest",
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=0",
        f"{BIG_VISION_OBJECT}&alt=media",
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?token=secret&generation=1",
        BIG_VISION_OBJECT.replace("/big_vision/", "/other_bucket/"),
        BIG_VISION_OBJECT.replace("/big_vision/", "/big_vision_mirror/"),
        BIG_VISION_OBJECT.replace("/big_vision/paligemma_tokenizer.model", "/big_vision/"),
        BIG_VISION_OBJECT.replace("/big_vision/", "/big_vision/nested%2F"),
        "https://storage.googleapis.com/download/storage/v1/b/big_vision/o/paligemma_tokenizer.model?generation=1",
    ],
)
def test_other_cloud_storage_urls_are_not_sources(uri: str) -> None:
    with pytest.raises(SourcePolicyError, match="big_vision bucket addressed by"):
        SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10).resolve_url()


@pytest.mark.parametrize(
    ("uri", "reason"),
    [
        (BIG_VISION_OBJECT.replace("storage.googleapis.com", "big_vision.storage.googleapis.com"), "not approved"),
        (BIG_VISION_OBJECT.replace("storage.googleapis.com", "storage.cloud.google.com"), "not approved"),
        (f"{BIG_VISION_OBJECT}#sha256", "credentials, query parameters, or fragments"),
        (BIG_VISION_OBJECT.replace("https://", "http://"), "scheme must be hf or https"),
    ],
)
def test_big_vision_objects_elsewhere_or_with_fragments_are_not_sources(uri: str, reason: str) -> None:
    with pytest.raises(SourcePolicyError, match=reason):
        SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10).resolve_url()


def test_a_host_without_its_own_check_still_refuses_a_query() -> None:
    # A host approved only for this call has no URL check of its own, so the query rule applies as before.
    allowed = {"models.example"}
    assert SourceSpec(uri="https://models.example/model.onnx", sha256=DIGEST, size_bytes=10).resolve_url(allowed)
    for query in ("generation=1711547605575873", "token=secret"):
        source = SourceSpec(uri=f"https://models.example/model.onnx?{query}", sha256=DIGEST, size_bytes=10)
        with pytest.raises(SourcePolicyError, match="credentials, query parameters, or fragments"):
            source.resolve_url(allowed)


def test_a_source_query_is_kept_out_of_its_identity() -> None:
    # The generation addresses the bytes; the identity, and so every fingerprint, comes from their SHA-256.
    member = {"path": "tokenizer/tokenizer.model", "uri": BIG_VISION_OBJECT, "sha256": DIGEST, "size_bytes": 10}
    assert source_identity({"type": "file", **member}) == DIGEST
    moved = {**member, "uri": BIG_VISION_OBJECT.replace("1711547605575873", "1")}
    assert source_identity({"type": "file_set", "files": [member]}) == source_identity(
        {"type": "file_set", "files": [moved]}
    )


@pytest.mark.parametrize(
    ("uri", "reason"),
    [
        ("https://api.github.com/repos/ultralytics/assets/releases/assets/508126877", "host is not approved"),
        ("https://raw.githubusercontent.com/ultralytics/assets/main/yolov8n-obb.pt", "full commit"),
        ("https://raw.githubusercontent.com/NVlabs/SegFormer/master/LICENSE", "full commit"),
        ("https://raw.githubusercontent.com/NVlabs/SegFormer/1022b45/LICENSE", "full commit"),
        (f"https://raw.githubusercontent.com/NVlabs/SegFormer/{REVISION}/", "file path"),
        ("https://github.com/ultralytics/assets/raw/main/yolov8n-obb.pt", "by its tag"),
        ("https://github.com/ultralytics/assets/archive/refs/tags/v8.4.0.zip", "by its tag"),
        ("https://github.com/ultralytics/assets/releases/latest/download/yolov8n-obb.pt", "by its tag"),
        ("https://github.com/ultralytics/assets/releases/download/v8.4.0/nested/yolov8n-obb.pt", "by its tag"),
        ("https://github.com/ultralytics/assets/releases/download/v8.4.0/..%2Fyolov8n-obb.pt", "by its tag"),
        ("https://github.com/ultralytics/assets/releases/download/v8.4.0/../yolov8n-obb.pt", "dot or parent segments"),
        (f"{GITHUB_RELEASE_FILE}?token=secret", "credentials, query parameters, or fragments"),
        (f"{GITHUB_RELEASE_FILE}#sha256", "credentials, query parameters, or fragments"),
        (GITHUB_RELEASE_FILE.replace("github.com", "user:secret@github.com"), "credentials, query parameters"),
        (GITHUB_RELEASE_FILE.replace("github.com", "github.com:444"), "default TLS port"),
        (GITHUB_RELEASE_FILE.replace("https://", "http://"), "scheme must be hf or https"),
    ],
)
def test_other_github_urls_are_not_sources(uri: str, reason: str) -> None:
    with pytest.raises(SourcePolicyError, match=reason):
        SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10).resolve_url()


def test_scripts_and_shared_tooling_download_nothing_from_github_releases() -> None:
    # A source is pinned in model.yaml and fetched by the registry, and datasets come from the Dataset
    # Registry, so no script or tool names a release file itself.
    offenders = [
        path.relative_to(ROOT).as_posix()
        for top in ("models", "scripts", "tools")
        for path in sorted((ROOT / top).rglob("*"))
        if path.is_file()
        and path.name != "model.yaml"
        and "__pycache__" not in path.parts
        and GITHUB_RELEASE_DOWNLOAD.search(path.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert offenders == []


def pins_replaceable_file_outside_conversion(model_yaml: str) -> bool:
    document = yaml.safe_load(model_yaml)
    document.get("conversion", {}).pop("source", None)
    return bool(REPLACEABLE_FILE.search(yaml.safe_dump(document, width=float("inf"))))


@pytest.mark.parametrize(
    ("uri", "section", "expected"),
    [
        (GITHUB_RELEASE_FILE, "conversion", False),
        (GITHUB_RELEASE_FILE, "compilation", True),
        (META_RESEARCH_CHECKPOINT, "conversion", False),
        (META_RESEARCH_CHECKPOINT, "compilation", True),
        (GITHUB_RELEASE_FILE.replace("github.com", "GitHub.com"), "compilation", True),
        (META_RESEARCH_CHECKPOINT.replace("dl.fbaipublicfiles.com", "DL.FBAIPUBLICFILES.COM"), "compilation", True),
        (GITHUB_RELEASE_FILE.replace("github.com", "github.com:443"), "compilation", True),
        (META_RESEARCH_CHECKPOINT.replace("dl.fbaipublicfiles.com", "dl.fbaipublicfiles.com:443"), "compilation", True),
    ],
)
def test_replaceable_file_pin_is_found_outside_the_conversion_source(uri: str, section: str, expected: bool) -> None:
    model_yaml = yaml.safe_dump({section: {"source": {"uri": uri, "sha256": DIGEST, "size_bytes": 10}}})
    assert pins_replaceable_file_outside_conversion(model_yaml) is expected


def test_only_conversion_sources_pin_replaceable_files() -> None:
    # A conversion reads its checkpoint once and the registry keeps the converted model. A compile source is
    # fetched on every build, so it stays on a host whose pinned files cannot be replaced or deleted.
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in sorted((ROOT / "models").glob("*/model.yaml"))
        if pins_replaceable_file_outside_conversion(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_vulcan_onnx_source() -> None:
    uri = f"https://artifacts.stg.neat.sima.ai/models-onnx/rf_detr_small/{DIGEST}/123-1/model.onnx"
    assert SourceSpec(uri=uri, sha256=DIGEST, size_bytes=10).resolve_url() == uri


def test_a_file_set_without_an_entrypoint_keeps_compile_source_identities_unchanged() -> None:
    members = [{"path": "model.onnx", "sha256": "a" * 64, "size_bytes": 1}]
    compile_source = {"type": "file_set", "entrypoint": "model.onnx", "files": members}
    # The identity a compile source had before resources could omit the entrypoint; a change here recompiles models.
    document = {"entrypoint": "model.onnx", "files": [{**members[0], "media_type": "application/octet-stream"}]}
    expected = hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    assert source_identity(compile_source) == expected
    assert source_identity({"type": "file_set", "files": members}) != expected
