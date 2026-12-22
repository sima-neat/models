import io
import json
import os
from pathlib import Path

import pytest
import yaml
from model_registry import compiler_transfer


class Storage:
    """An S3 stand-in that keeps uploaded objects in memory and serves them back as a stream."""

    def __init__(self):
        self.objects = {}

    def upload_fileobj(self, fileobj, bucket, key, ExtraArgs, Config):
        assert ExtraArgs == {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "test-key"}
        assert Config is compiler_transfer.UPLOAD_CONFIG
        chunks = []
        while chunk := fileobj.read(1024):
            chunks.append(chunk)
        self.objects[key] = b"".join(chunks)

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


@pytest.fixture(autouse=True)
def kms_key(monkeypatch):
    monkeypatch.setenv("KMS_KEY_ID", "test-key")


def output(tmp_path):
    profile = tmp_path / "source" / "superpoint" / "w8a16"
    profile.mkdir(parents=True)
    (profile / "model.mpk").write_bytes(b"synthetic model")
    return tmp_path / "source", profile


def test_private_round_trip(tmp_path):
    source, _ = output(tmp_path)
    storage = Storage()
    compiler_transfer.upload(storage, "bucket", "archive", source)
    compiler_transfer.download(storage, "bucket", "archive", tmp_path / "out")
    assert (tmp_path / "out/superpoint/w8a16/model.mpk").read_bytes() == b"synthetic model"


def test_links_inside_the_output_arrive_as_plain_files(tmp_path):
    source, profile = output(tmp_path)
    (profile / "alias.mpk").symlink_to("model.mpk")
    os.link(profile / "model.mpk", profile / "copy.mpk")
    storage = Storage()
    compiler_transfer.upload(storage, "bucket", "archive", source)
    compiler_transfer.download(storage, "bucket", "archive", tmp_path / "out")
    received = tmp_path / "out/superpoint/w8a16"
    for name in ("alias.mpk", "copy.mpk"):
        assert not (received / name).is_symlink()
        assert (received / name).read_bytes() == b"synthetic model"


@pytest.mark.parametrize("link", ["outside", "folder", "dangling"])
def test_unsendable_links_fail_before_anything_is_uploaded(tmp_path, link):
    source, profile = output(tmp_path)
    (tmp_path / "secret").write_bytes(b"not compiler output")
    target = {"outside": tmp_path / "secret", "folder": profile, "dangling": profile / "missing"}[link]
    (profile / "link").symlink_to(target)
    storage = Storage()
    with pytest.raises(ValueError, match="superpoint/w8a16/link"):
        compiler_transfer.upload(storage, "bucket", "archive", source)
    assert storage.objects == {}


def test_empty_output_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="Missing compiler output"):
        compiler_transfer.upload(Storage(), "bucket", "archive", tmp_path / "empty")


def test_a_failed_archive_aborts_the_upload(tmp_path, monkeypatch):
    source, _ = output(tmp_path)

    def broken(stream, entries):
        stream.write(b"partial")
        raise OSError("disk read failed")

    monkeypatch.setattr(compiler_transfer, "write_archive", broken)
    storage = Storage()
    for _ in range(100):  # the writer and the upload race at the end of the pipe
        with pytest.raises(RuntimeError, match="archive failed"):
            compiler_transfer.upload(storage, "bucket", "archive", source)
        assert storage.objects == {}


def test_the_upload_failing_does_not_hang_the_archive_writer(tmp_path):
    source, profile = output(tmp_path)
    (profile / "large.bin").write_bytes(os.urandom(4 * 1024 * 1024))

    class Denied(Storage):
        def upload_fileobj(self, fileobj, bucket, key, ExtraArgs, Config):
            fileobj.read(10)
            raise PermissionError("AccessDenied")

    with pytest.raises(PermissionError):
        compiler_transfer.upload(Denied(), "bucket", "archive", source)


def test_downloads_refuse_links(tmp_path):
    import tarfile

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        member = tarfile.TarInfo("link")
        member.type = tarfile.SYMTYPE
        member.linkname = "/etc/passwd"
        tar.addfile(member)
    storage = Storage()
    storage.objects["archive"] = buffer.getvalue()
    with pytest.raises(ValueError, match="Unexpected link"):
        compiler_transfer.download(storage, "bucket", "archive", tmp_path / "out")


def test_only_the_reference_graph_step_gets_the_read_only_registry_session():
    path = Path(__file__).resolve().parents[1] / ".github/workflows/vulcan-model-reference-accuracy.yml"
    steps = yaml.safe_load(path.read_text())["jobs"]["reference"]["steps"]
    (reader,) = [step for step in steps if step.get("id") == "conversion-reader"]
    (prepare,) = [step for step in steps if "prepare_reference_graph.py" in step.get("run", "")]
    assert reader["if"] == prepare["if"]
    assert reader["with"]["output-env-credentials"] is False
    (statement,) = json.loads(reader["with"]["inline-session-policy"])["Statement"]
    assert statement["Action"] == "execute-api:Invoke"
    assert statement["Resource"].endswith(":*:*/*/GET/v1/runs/*/artifacts/onnx")
    assert prepare["env"]["MODEL_REGISTRY_IAM_READ_API_URL"] == "${{ vars.VULCAN_ARTIFACT_REGISTRY_API_URL }}"
    assert prepare["env"]["AWS_REGION"] == reader["with"]["aws-region"]
    # The baseline script, which runs model code, never sees the session.
    assert [step for step in steps if "steps.conversion-reader." in json.dumps(step)] == [prepare]
