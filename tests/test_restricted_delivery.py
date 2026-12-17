import shutil
from pathlib import Path

import pytest
from model_registry import compiler_transfer

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", [
    "superpoint", "superglue_outdoor", "lightstereo_s", "lightstereo_m", "lightstereo_l",
])
def test_private_compiler_policy(model):
    assert not compiler_transfer.public_output(ROOT, model)
    assert compiler_transfer.public_output(ROOT, "resnet_50")


def test_private_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("KMS_KEY_ID", "test-key")
    source = tmp_path / "source"
    profile = source / "superpoint" / "w8a16"
    profile.mkdir(parents=True)
    (profile / "model.mpk").write_bytes(b"synthetic model")

    class Storage:
        def upload_file(self, filename, bucket, key, ExtraArgs):
            assert ExtraArgs == {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "test-key"}
            shutil.copyfile(filename, tmp_path / key)

        def download_file(self, bucket, key, filename):
            shutil.copyfile(tmp_path / key, filename)

    compiler_transfer.transfer(Storage(), "bucket", "archive", source, upload=True)
    compiler_transfer.transfer(Storage(), "bucket", "archive", tmp_path / "out", upload=False)
    assert (tmp_path / "out/superpoint/w8a16/model.mpk").read_bytes() == b"synthetic model"
