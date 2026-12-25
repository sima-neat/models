"""The installed `sima-cli models` commands against the local preview, as docs/downloading-models.md describes them.

The preview answers as the customer registry does. Two of its packages hold real files: a ZIP and a deployment
folder that this repository's packaging code wrote.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pty
import re
import select
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from model_registry.artifact import verify_llima

from tests.test_llima import deployment
from tests.test_registry import _assembled_package

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/downloading-models.md").read_text(encoding="utf-8")
ARCHIVE_MODEL, ARCHIVE_PROFILE = "resnet_50", "w16a16"
FOLDER_MODEL, FOLDER_PROFILE = "qwen3_5_0_8b", "w4a16"


@pytest.fixture(scope="module")
def cli() -> Path:
    path = Path(os.environ.get("SIMA_CLI_BIN") or Path.home() / ".sima-cli/.venv/bin/sima-cli")
    if not path.is_file():
        # A pull request must not pass without this check, so a missing CLI fails there.
        (pytest.fail if os.environ.get("GITHUB_ACTIONS") else pytest.skip)(f"sima-cli is not installed at {path}")
    return path


@pytest.fixture(scope="module")
def packages(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The archive, and the folder with its manifest."""
    archives, assembled = _assembled_package(tmp_path_factory.mktemp("archive"))
    (archive,) = archives.rglob(assembled["archive"])
    folder = deployment(tmp_path_factory.mktemp("folder") / "deployment")
    manifest = {
        "model_id": FOLDER_MODEL,
        "build_profile_id": FOLDER_PROFILE,
        "package_id": "default",
        "files": verify_llima(folder),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {ARCHIVE_MODEL: archive, FOLDER_MODEL: folder}


@pytest.fixture(scope="module")
def registry(packages: dict[str, Path]) -> Iterator[str]:
    """The address of a customer preview that serves the two packages' real bytes."""
    with pytest.MonkeyPatch.context() as patch:
        # The preview reads its audience when it loads.
        patch.setenv("MODEL_BROWSER_UI_MODE", "customer")
        spec = importlib.util.spec_from_file_location("customer_preview", ROOT / "artifact-browser/preview.py")
        preview = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preview)

    entries = {
        (model["id"], package["build_profile_id"]): package for model, package in preview._index()["packages"].values()
    }
    archive, folder = entries[ARCHIVE_MODEL, ARCHIVE_PROFILE], entries[FOLDER_MODEL, FOLDER_PROFILE]
    manifest = packages[FOLDER_MODEL] / "manifest.json"
    for package, path in ((archive, packages[ARCHIVE_MODEL]), (folder, manifest)):
        package["artifact_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        package["size_bytes"] = path.stat().st_size

    files = {(archive["run_id"], "package"): packages[ARCHIVE_MODEL], (folder["run_id"], "package"): manifest}
    folder_artifacts = []
    for item in json.loads(manifest.read_text(encoding="utf-8"))["files"]:
        files[folder["run_id"], item["artifact"]] = packages[FOLDER_MODEL] / item["path"]
        folder_artifacts.append(
            {
                "name": item["artifact"],
                "artifact_type": "model-file",
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
                "metadata": {"path": item["path"]},
            }
        )
    invented_artifacts = preview._deployment_artifacts
    preview._deployment_artifacts = lambda artifact, run_id: (
        [artifact, *folder_artifacts] if run_id == folder["run_id"] else invented_artifacts(artifact, run_id)
    )

    class Registry(preview.PreviewHandler):
        def do_GET(self) -> None:  # noqa: N802
            parts = self.path.split("/")
            if parts[1] == "download":
                self._bytes(files[parts[2], parts[3]].read_bytes(), "application/octet-stream")
            else:
                super().do_GET()

        def _download_link(self, s3_key: str | None = None) -> None:
            run_id, name = self.path.split("/")[3::2]
            self._json({"artifact": {"download_url": f"{address}/download/{run_id}/{name}", "s3_key": s3_key}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Registry)
    address = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield address
    server.shutdown()


@pytest.fixture
def environment(registry: str) -> dict[str, str]:
    return os.environ | {
        "SIMA_MODELS_REGISTRY_BASE_URL": registry,
        "SIMA_CLI_CHECK_FOR_UPDATE": "0",
        "COLUMNS": "200",
        "LINES": "60",
        "TERM": "xterm",
    }


@pytest.fixture
def models(cli: Path, environment: dict[str, str], tmp_path: Path) -> Callable[..., subprocess.CompletedProcess]:
    def run(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [cli, "models", *arguments], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=120
        )

    return run


def answer(command: list[str], environment: dict[str, str], cwd: Path, replies: list[tuple[str, str]]) -> str:
    """Runs a command in a terminal and sends each reply once the text it answers is on the screen."""
    terminal, inside = pty.openpty()
    process = subprocess.Popen(command, stdin=inside, stdout=inside, stderr=inside, env=environment, cwd=cwd)
    os.close(inside)
    screen, position = "", 0
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if replies and (found := screen.find(replies[0][0], position)) >= 0:
            position = found + len(replies[0][0])
            os.write(terminal, replies.pop(0)[1].encode())
        if select.select([terminal], [], [], 0.2)[0]:
            try:
                output = os.read(terminal, 65536).decode("utf-8", "replace")
            except OSError:  # Linux raises this when the command ends.
                output = ""
            if not output:
                break
            if "\x1b[6n" in output:  # The menu asks where the cursor is.
                os.write(terminal, b"\x1b[1;1R")
            screen += re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", output)
    process.kill()
    os.close(terminal)
    assert process.wait() == 0 and not replies, screen
    return screen


def test_a_customer_lists_the_main_catalog(models) -> None:
    branches = json.loads(models("branches", "--json").stdout)["branches"]
    listed = json.loads(models("list", "--query", ARCHIVE_MODEL, "--json").stdout)

    assert [branch["name"] for branch in branches] == ["main"]
    assert listed["branch"] == "main"
    variants = {(item["metadata"]["model_id"], item["metadata"]["build_profile_id"]) for item in listed["models"]}
    assert (ARCHIVE_MODEL, ARCHIVE_PROFILE) in variants
    assert all(ARCHIVE_MODEL in model_id for model_id, _ in variants), "the search returned other models"


def test_the_model_card_shows_a_variants_results(cli, environment, tmp_path) -> None:
    screen = answer(
        [str(cli), "models", "list", "--query", "rf_detr_nano"],
        environment,
        tmp_path,
        [("(rf_detr_nano)", "\r"), ("rf_detr_nano / ", "\r"), ("Download this model artifact?", "n\r")],
    )

    # The CLI leaves out a section whose results it cannot read.
    for section in ("RF-DETR Nano", "Artifacts", "Validation", "Accuracy", "Benchmark"):
        assert section in screen


def test_download_writes_the_archive_where_the_guide_says(models, packages, tmp_path) -> None:
    result = models("download", "--id", ARCHIVE_MODEL, "--variant", ARCHIVE_PROFILE, "--output", "out")

    # The guide gives the same path for rf_detr_nano.
    assert "neat-models/rf_detr_nano/w8a16_w16a16/rf_detr_nano_w8a16_w16a16_default.zip" in GUIDE
    name = f"{ARCHIVE_MODEL}_{ARCHIVE_PROFILE}_default.zip"
    downloaded = tmp_path / "out" / ARCHIVE_MODEL / ARCHIVE_PROFILE / name
    assert result.returncode == 0, result.stdout + result.stderr
    assert downloaded.read_bytes() == packages[ARCHIVE_MODEL].read_bytes()


def test_download_keeps_an_existing_package_unless_forced(models, packages, tmp_path) -> None:
    command = ("download", "--id", ARCHIVE_MODEL, "--variant", ARCHIVE_PROFILE, "--output", "out")
    models(*command)
    (downloaded,) = tmp_path.rglob("*.zip")
    downloaded.write_bytes(b"mine")

    refused = models(*command)
    kept = downloaded.read_bytes()
    forced = models(*command, "--force")

    assert refused.returncode != 0
    assert "Use --force to replace it." in refused.stdout + refused.stderr
    assert kept == b"mine"
    assert forced.returncode == 0
    assert downloaded.read_bytes() == packages[ARCHIVE_MODEL].read_bytes()


def test_download_writes_every_file_of_a_deployment_folder(models, packages, tmp_path) -> None:
    result = models("download", "--id", FOLDER_MODEL, "--variant", FOLDER_PROFILE, "--output", "out", "--json")

    assert result.returncode == 0, result.stdout + result.stderr
    folder = Path(tmp_path, json.loads(result.stdout)["path"])
    source = packages[FOLDER_MODEL]
    files = {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    assert {path.relative_to(folder): path.read_bytes() for path in folder.rglob("*") if path.is_file()} == files


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(
            ("download", "--id", "lightstereo_s", "--variant", "w16a16"),
            "Model 'lightstereo_s' is not downloadable: The LicenseRef-OpenStereo-Academic license does not permit "
            "redistribution.",
            id="license",
        ),
        pytest.param(
            ("download", "--id", "rf_detr_nano", "--variant", "W8A16_W16A16"),
            "No completed model build found for model 'rf_detr_nano', variant 'W8A16_W16A16'.",
            id="variant",
        ),
        pytest.param(
            ("list", "--branch", "my-branch", "--json"),
            "No published model catalog for branch 'my-branch'",
            id="branch",
        ),
        pytest.param(
            ("list", "--query", "rf_detr_nano"),
            "Model selection requires an interactive terminal. Use --json to list models.",
            id="terminal",
        ),
    ],
)
def test_each_failure_prints_the_message_the_guide_explains(models, tmp_path, arguments, message) -> None:
    result = models(*arguments)

    assert result.returncode != 0
    assert message in result.stdout + result.stderr
    assert message in GUIDE
    assert not list(tmp_path.iterdir()), "a refused command left files behind"
