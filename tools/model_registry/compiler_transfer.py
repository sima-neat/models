"""Private inter-job transfer for builds that must never enter GitHub artifacts."""

from __future__ import annotations

import json
import os
import re
import stat
import tarfile
import threading
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig

# A stream has no known size, so S3 multipart parts stay this size: 10,000 parts hold 640 GiB.
UPLOAD_CONFIG = TransferConfig(multipart_chunksize=64 * 1024 * 1024, max_concurrency=4)


def output_entries(directory: Path) -> list[tuple[str, Path, os.stat_result]]:
    """Every file and folder of the output, checked before any byte leaves the compile job.

    A symlink to a file inside the output is sent as a copy of that file, as GitHub artifacts did. Any other link or
    special file fails here, while the compile job can still report it, never after a compile in the publish job.
    """
    root = directory.resolve()
    entries: list[tuple[str, Path, os.stat_result]] = []
    refused: list[str] = []
    for current, folders, files in os.walk(directory):
        folders.sort()
        for name in [*folders, *sorted(files)]:
            path = Path(current) / name
            arcname = path.relative_to(directory).as_posix()
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                target = path.resolve()
                if not target.is_file() or not target.is_relative_to(root):
                    refused.append(arcname)
                    continue
                info = target.stat()
            elif not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                refused.append(arcname)
                continue
            entries.append((arcname, path, info))
    if refused:
        raise ValueError(
            "Compiler output has links or special files that cannot be transferred: " + ", ".join(refused[:20])
        )
    if not entries:
        raise ValueError("Missing compiler output")
    return entries


def write_archive(stream, entries: list[tuple[str, Path, os.stat_result]]) -> None:
    """Write entries as plain files and folders, so a hardlink travels as its own copy."""
    with tarfile.open(fileobj=stream, mode="w|") as tar:
        for arcname, path, info in entries:
            member = tarfile.TarInfo(arcname)
            member.mtime = int(info.st_mtime)
            member.mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISDIR(info.st_mode):
                member.type = tarfile.DIRTYPE
                tar.addfile(member)
            else:
                member.size = info.st_size
                with path.open("rb") as source:
                    tar.addfile(member, source)


class _Upstream:
    """The read end of the archive pipe. It fails instead of ending when the archive writer failed, so the upload
    aborts rather than storing a truncated archive."""

    def __init__(self, raw, failure: list[BaseException]):
        self._raw = raw
        self._failure = failure

    def read(self, size: int = -1) -> bytes:
        data = self._raw.read(size)
        # The buffered pipe returns fewer bytes than asked only at its end.
        if (size < 0 or len(data) < size) and self._failure:
            raise RuntimeError("Compiler output archive failed") from self._failure[0]
        return data


def upload(client, bucket: str, key: str, directory: Path) -> None:
    """Stream the output to S3 without a second copy on disk."""
    entries = output_entries(directory)
    read_fd, write_fd = os.pipe()
    failure: list[BaseException] = []

    def writer() -> None:
        try:
            with os.fdopen(write_fd, "wb") as stream:
                try:
                    write_archive(stream, entries)
                except BaseException as exc:
                    failure.append(exc)  # recorded before the pipe closes, so the upload never sees a clean end
                    raise
        except BaseException as exc:  # handed to the upload, which aborts on it
            if not failure:
                failure.append(exc)

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    with os.fdopen(read_fd, "rb") as raw:
        try:
            client.upload_fileobj(
                _Upstream(raw, failure),
                bucket,
                key,
                ExtraArgs={
                    "ServerSideEncryption": "aws:kms",
                    "SSEKMSKeyId": os.environ["KMS_KEY_ID"],
                },
                Config=UPLOAD_CONFIG,
            )
        finally:
            raw.close()  # a writer still blocked on the pipe stops with BrokenPipeError
            thread.join()
    if failure:
        raise RuntimeError("Compiler output archive failed") from failure[0]


def download(client, bucket: str, key: str, directory: Path) -> None:
    """Extract the archive while it streams from S3, without keeping the archive on disk."""
    directory.mkdir(parents=True, exist_ok=True)
    body = client.get_object(Bucket=bucket, Key=key)["Body"]
    with tarfile.open(fileobj=body, mode="r|") as tar:
        for member in tar:
            if not (member.isfile() or member.isdir()):
                raise ValueError("Unexpected link or device in compiler output")
            tar.extract(member, directory, filter="data")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["upload", "download", "collect"])
    action = parser.parse_args().action
    model = os.environ["MODEL_ID"]
    profile = os.environ["BUILD_PROFILE_ID"]
    # Run IDs survive partial reruns. Reuse outputs from successful sibling jobs.
    run = os.environ["GITHUB_RUN_ID"]
    invocations = (
        json.loads(os.environ["INVOCATIONS"]) if action == "collect" else [os.environ["COMPILE_INVOCATION_ID"]]
    )
    client = boto3.client("s3", region_name=os.environ["AWS_REGION"])
    for invocation in invocations:
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", part) for part in (run, model, profile, invocation)):
            raise ValueError("Invalid compiler output identity")
        key = f"models/ci-compiler/{run}/{model}/{profile}/{invocation}.tar"
        bucket = os.environ["ARTIFACT_BUCKET"]
        if action == "upload":
            upload(client, bucket, key, Path(os.environ["ARTIFACT_ROOT"]))
        elif action == "download":
            download(client, bucket, key, Path("_compiled"))
        else:
            download(client, bucket, key, Path("_invocations") / f"compiler-output-{model}-{profile}-{invocation}")


if __name__ == "__main__":
    main()
