"""Private inter-job transfer for builds that must never enter GitHub artifacts."""
from __future__ import annotations

import json
import os
import re
import tarfile
import tempfile
from pathlib import Path

import boto3

from .model import load_model
from .registry import LICENSES_RELATIVE_PATH, _catalog_license


def public_output(root: Path, model_id: str) -> bool:
    model = load_model(root / "models" / model_id)
    licenses = json.loads((root / LICENSES_RELATIVE_PATH).read_text(encoding="utf-8"))
    return _catalog_license(model, licenses)["downloadable"] is True


def transfer(client, bucket: str, key: str, directory: Path, *, upload: bool) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / "output.tar"
        if upload:
            if not directory.is_dir() or not any(directory.iterdir()):
                raise ValueError("Missing compiler output")
            with tarfile.open(archive, "w") as tar:
                for child in directory.iterdir():
                    tar.add(child, arcname=child.name)
            client.upload_file(str(archive), bucket, key, ExtraArgs={
                "ServerSideEncryption": "aws:kms", "SSEKMSKeyId": os.environ["KMS_KEY_ID"],
            })
        else:
            client.download_file(bucket, key, str(archive))
            with tarfile.open(archive) as tar:
                if any(not (item.isfile() or item.isdir()) for item in tar):
                    raise ValueError("Unexpected link or device in compiler output")
                tar.extractall(directory, filter="data")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["policy", "upload", "download", "collect"])
    action = parser.parse_args().action
    model = os.environ["MODEL_ID"]
    if action == "policy":
        print("public=true" if public_output(Path.cwd(), model) else "public=false")
        return
    profile = os.environ["BUILD_PROFILE_ID"]
    # Run IDs survive partial reruns. Reuse outputs from successful sibling jobs.
    run = os.environ["GITHUB_RUN_ID"]
    invocations = (json.loads(os.environ["INVOCATIONS"]) if action == "collect"
                   else [os.environ["COMPILE_INVOCATION_ID"]])
    client = boto3.client("s3", region_name=os.environ["AWS_REGION"])
    for invocation in invocations:
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", part) for part in (run, model, profile, invocation)):
            raise ValueError("Invalid compiler output identity")
        key = f"models/ci-compiler/{run}/{model}/{profile}/{invocation}.tar"
        if action == "collect":
            directory = Path("_invocations") / f"compiler-output-{model}-{profile}-{invocation}"
        elif action == "download":
            directory = Path("_compiled")
        else:
            directory = Path(os.environ["ARTIFACT_ROOT"])
        transfer(client, os.environ["ARTIFACT_BUCKET"], key, directory, upload=action == "upload")


if __name__ == "__main__":
    main()
