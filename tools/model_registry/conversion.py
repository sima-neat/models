"""Conversion publication and immutable compile selections using ordinary registry runs."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote
from urllib.request import urlopen

from .dependencies import onnx_opset_version
from .errors import ValidationError
from .fetch import sha256_file
from .model import conversion_outputs, load_and_validate_model
from .source import source_identity

REPOSITORY_PATH = "/v1/repositories/sima-neat/models"
ARTIFACT = "onnx"
FIELDS = ("s3_bucket", "s3_key", "s3_version_id", "sha256", "size_bytes", "media_type")

# The conversion fingerprint holds a model's own inputs, the ONNX opset and, for a model whose conversion imports
# it, CONVERT_TOOLING. Raise this in the change that makes other shared tooling produce a different converted
# model from the same inputs, such as a new Python version in scripts/run_model_conversion.sh or a new bundle
# layout. Every conversion-backed model then needs Vulcan Model Convert again.
FINGERPRINT_VERSION = 1
# The conversion mechanics every convert.py may share: hashed only for a model whose conversion imports it.
CONVERT_TOOLING = "tools/model_utils/convert.py"
# Generic ONNX graph and export utilities: hashed only for a conversion or compile that imports them.
ONNX_GRAPH_TOOLING = "tools/model_utils/onnx_graph.py"
# Other stages' dependencies, which never reach the conversion environment.
OTHER_STAGE_REQUIREMENTS = {"requirements-compile.txt", "requirements-accuracy.txt", "requirements-performance.txt"}
# The low-level graph work of surgery.py, which conversion and compilation share: fingerprinted like surgery.py.
SURGERY_HELPER = "utils/surgery_helpers.py"
# The helpers under scripts/: an input of conversion or a benchmark only when that stage's code imports it.
STAGE_HELPERS = {
    *(f"utils/{stage}_helpers.py" for stage in ("convert", "compile", "accuracy", "performance")),
    SURGERY_HELPER,
}
# Marks utils/ as a package and holds only its docstring, so no stage hashes it.
HELPER_PACKAGE = "utils/__init__.py"


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def local_imports(scripts: Path, entry: Path) -> tuple[set[Path], set[str]]:
    """Return ``entry`` and the modules under ``scripts`` it imports, directly or through one another, with every
    module name they import.

    A script reaches a sibling by its name (``calibration``) and a stage helper as ``utils.<stage>_helpers``. A
    script imported as ``models.<id>.scripts`` has that prefix dropped. Other files under ``scripts`` are never
    looked up, and ``utils/__init__.py`` stays out: it holds only its docstring.
    """
    if not entry.is_file():
        raise ValidationError(f"{entry}: stage script not found")
    package = f"models.{scripts.parent.name}.scripts."
    files: set[Path] = set()
    names: set[str] = set()
    pending = [entry]
    while pending:
        path = pending.pop()
        if path in files:
            continue
        files.add(path)
        try:
            nodes = ast.walk(ast.parse(path.read_bytes(), filename=str(path)))
        except SyntaxError as exc:
            raise ValidationError(f"{path}: cannot read its imports: {exc}") from exc
        found = []
        for node in nodes:
            if isinstance(node, ast.Import):
                found += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                # "from utils import accuracy_helpers" names the module; "from . import x" in utils/ names utils.x.
                base = "utils" if node.level == 1 and path.parent.name == "utils" else ""
                module = ".".join(part for part in (base, node.module or "") if part)
                found += [module] if module else []
                found += [f"{module}.{alias.name}" if module else alias.name for alias in node.names]
        for name in found:
            name = name.removeprefix(package)
            names.add(name)
            first, _, rest = name.partition(".")
            if first != "utils":
                sibling = scripts / f"{first}.py"
                pending += [sibling] if sibling.is_file() else []
            elif rest:
                helper = f"utils/{rest.partition('.')[0]}.py"
                if (scripts / helper).is_file():
                    pending.append(scripts / helper)
                elif helper in STAGE_HELPERS:
                    raise ValidationError(f"{path}: imports {helper}, which is not under {scripts}")
    return files, names


def _imported_only(scripts: Path, path: Path) -> bool:
    """Whether a file under scripts/ is a conversion input only when conversion imports it."""
    relative = path.relative_to(scripts)
    return (relative.parent == Path() and relative.suffix == ".py") or relative.as_posix() in {
        *STAGE_HELPERS,
        HELPER_PACKAGE,
    }


def conversion_fingerprint(root: Path, model: dict) -> str:
    """Return the digest of what decides a model's converted output: its source, conversion code and outputs."""
    scripts = root / "models" / model["id"] / "scripts"
    imported, names = local_imports(scripts, scripts / "convert.py")
    paths = [scripts / "requirements-convert.txt"]
    if "model_utils.convert" in names:
        paths.append(root / CONVERT_TOOLING)
    if "model_utils.onnx_graph" in names:
        paths.append(root / ONNX_GRAPH_TOOLING)
    # A module beside convert.py or a stage helper counts only when imported: surgery.py imported by convert.py
    # counts, while unimported compile, benchmark, calibration and precision code does not. Anything else under
    # scripts/, such as an exporter patch or another helper package, always counts.
    paths += [
        path
        for path in scripts.rglob("*")
        if path.is_file()
        and path.name not in OTHER_STAGE_REQUIREMENTS
        and (path in imported or not _imported_only(scripts, path))
    ]
    files = {}
    for path in sorted(set(paths)):
        if "__pycache__" in path.relative_to(root).parts:
            continue
        if not path.is_file() or path.is_symlink():
            raise ValidationError(f"conversion input must be a regular file: {path}")
        files[path.relative_to(root).as_posix()] = sha256_file(path)[0]
    return digest(
        {
            "version": FINGERPRINT_VERSION,
            "model_id": model["id"],
            "source": source_identity(model["conversion"]["default"]["source"]),
            "outputs": conversion_outputs(scripts.parent),
            "onnx_opset": onnx_opset_version(root),
            "files": files,
        }
    )


def selections() -> dict:
    try:
        value = json.loads(os.environ.get("MODEL_REGISTRY_CONVERSIONS", "{}"))
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except ValueError as exc:
        raise ValidationError("MODEL_REGISTRY_CONVERSIONS must contain the saved plan JSON") from exc


def apply_selection(model: dict, selected: dict | None = None, *, root: Path | None = None) -> None:
    if model["components"][0]["source"]["type"] != "conversion":
        return
    selected = selections() if selected is None else selected
    item = selected.get(model["id"])
    if not isinstance(item, dict):
        raise ValidationError(f"{model['id']}: resolve conversion with plan-stages before compilation")
    if root is not None and item.get("conversion_fingerprint") != conversion_fingerprint(root, model):
        raise ValidationError(f"{model['id']}: saved conversion does not match this checkout's recipe")
    for component in model["components"]:
        component["source"] = {"type": "conversion", **item}


def _artifact(read, base: str, run_id: str) -> dict:
    item = read(f"{base.rstrip('/')}/v1/runs/{quote(run_id, safe='')}/artifacts/{ARTIFACT}")["artifact"]
    if item.get("object_status") != "available" or item.get("artifact_type") != "model-onnx":
        raise ValidationError("Selected conversion output is unavailable; run conversion again")
    if not item.get("s3_version_id") or item.get("metadata", {}).get("validation") != "passed":
        raise ValidationError("Selected conversion output lacks an exact validated object version")
    return item


def input_record(item: dict) -> dict:
    return {
        **{key: item[key] for key in FIELDS},
        "input_type": "onnx",
        "source_reference": f"run:{item['run_id']}/artifacts/{ARTIFACT}",
        "metadata": {
            "conversion_run_id": item["run_id"],
            "artifact_id": item["artifact_id"],
            "conversion_fingerprint": item["conversion_fingerprint"],
        },
    }


def _resolve(read, base, run_type, fingerprint):
    from .stage_plan import _is_not_found

    try:
        return read(f"{base.rstrip('/')}{REPOSITORY_PATH}/resolve?run_type={run_type}&fingerprint={fingerprint}")["run"]
    except Exception as exc:
        if _is_not_found(exc, "fingerprint_not_found"):
            return None
        raise


def select_conversion(read, read_api_url: str, model_id: str, fingerprint: str, producer: str | None = None) -> dict:
    """Select a validated conversion, keeping the recorded producer on compile retries."""
    if producer is None:
        conversion = _resolve(read, read_api_url, "model_conversion", fingerprint)
        if not conversion:
            raise ValidationError(f"{model_id}: no matching validated conversion; run Vulcan Model Convert first")
        producer = conversion["id"]
    artifact = _artifact(read, read_api_url, producer)
    return {
        **{key: artifact[key] for key in FIELDS},
        "run_id": producer,
        "artifact_id": artifact["id"],
        "conversion_fingerprint": fingerprint,
        "read_api_url": read_api_url.rstrip("/"),
    }


def plan_conversions(root, models, *, read, read_api_url, client=None, branch="") -> dict:
    result = {}
    for model_id, model in models.items():
        if model["components"][0]["source"]["type"] != "conversion":
            continue
        if read is None or not read_api_url or client is None:
            raise ValidationError(f"{model_id}: conversion planning requires registry reader and publisher credentials")
        fingerprint = conversion_fingerprint(root, model)
        workflow = os.environ.get("GITHUB_RUN_ID", "")
        commit = os.environ.get("GITHUB_SHA", "")
        if not workflow or not commit:
            raise ValidationError("conversion planning requires GITHUB_RUN_ID and GITHUB_SHA for retry identity")
        plan_fingerprint = digest([workflow, commit, model_id, fingerprint])
        key = f"conversion-plan-{plan_fingerprint}"
        plan = client.request(
            "POST",
            "/v1/runs",
            {
                "run_type": "model_compile_plan",
                "commit_sha": commit,
                "git_ref": f"refs/heads/{branch}",
                "run_fingerprint": plan_fingerprint,
                "environment": {"fingerprint": digest(["conversion-plan", read_api_url])},
                "metadata": {"model_id": model_id, "github_run_id": workflow},
            },
            key + "-create",
        )
        path = f"/v1/runs/{plan['run_id']}"
        provenance = read(f"{read_api_url.rstrip('/')}{path}/provenance")
        prior = next((i for i in provenance["inputs"] if i["name"] == "conversion"), None)
        producer = prior["metadata"]["conversion_run_id"] if prior else None
        selection = select_conversion(read, read_api_url, model_id, fingerprint, producer)
        if prior and any(prior[field] != selection[field] for field in FIELDS):
            raise ValidationError("Recorded conversion object changed; refusing to reselect latest")
        if provenance["run"]["status"] not in {"running", "completed"}:
            raise ValidationError("Compile plan expired; start a new workflow or use its saved selection")
        if provenance["run"]["status"] != "completed":
            client.request(
                "PUT",
                path + "/parameters",
                {
                    "parameters": {
                        "model_id": model_id,
                        "conversion_fingerprint": fingerprint,
                    }
                },
                key + "-parameters",
            )
            client.request("PUT", path + "/inputs/conversion", input_record(selection), key + "-input")
            client.request("POST", path + "/finalize", {"status": "completed"}, key + "-finalize")
        result[model_id] = selection
    return result


def _safe_path(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or any(p in {"", ".", ".."} for p in name.split("/")) or "\\" in name:
        raise ValidationError(f"unsafe ONNX bundle path: {name}")
    return name


def _external_data_files(path: Path) -> set[str]:
    import onnx
    from google.protobuf.message import Message

    names = set()

    def visit(message):
        if isinstance(message, onnx.TensorProto):
            for field in message.external_data:
                if field.key == "location":
                    name = _safe_path(field.value)
                    if PurePosixPath(name).parts[0] in {"manifest.json", ".bundle.tar.gz"}:
                        raise ValidationError(f"reserved ONNX bundle path: {name}")
                    names.add(name)
        for descriptor, value in message.ListFields():
            if descriptor.type == descriptor.TYPE_MESSAGE:
                # A singular field holds one message, a repeated one a container of them. FieldDescriptor.is_repeated
                # does not exist in protobuf 4, the newest a TensorFlow 2.17 conversion environment can install.
                for child in [value] if isinstance(value, Message) else value:
                    visit(child)

    visit(onnx.load(str(path), load_external_data=False))
    return names


def bundle_conversion(directory: Path, output: Path, outputs: list[str]) -> Path:
    missing = [name for name in outputs if not (directory / name).is_file()]
    if missing:
        raise ValidationError(f"Conversion did not write the declared outputs: {', '.join(missing)}")
    onnx_outputs = [directory / name for name in outputs if name.endswith(".onnx")]
    names = set(outputs).union(*map(_external_data_files, onnx_outputs))
    files = []
    for name in sorted(names):
        path = directory / name
        if not path.is_file() or path.resolve() != directory.resolve() / name or path.is_symlink():
            raise ValidationError(f"Conversion files must be regular files within output directory: {name}")
        if path.resolve() == output.resolve() or (output.exists() and path.samefile(output)):
            raise ValidationError(f"Conversion bundle would overwrite model data: {name}")
        sha, size = sha256_file(path)
        files.append({"path": name, "sha256": sha, "size_bytes": size})
    import onnx

    for path in onnx_outputs:
        onnx.checker.check_model(str(path))
    manifest = json.dumps({"version": 1, "entrypoint": outputs[0], "files": files}, sort_keys=True).encode()
    import io

    # Weights widened from BF16 to float32 compress at 1 MB/s with gzip's default level 9, which takes hours for 10 GB.
    # Level 4 runs at 24 MB/s and writes 5 to 10% more.
    with (
        output.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0, filename="") as zipped,
    ):
        with tarfile.open(fileobj=zipped, mode="w") as archive:
            for item in [{"path": "manifest.json", "size_bytes": len(manifest)}, *files]:
                name = item["path"]
                with io.BytesIO(manifest) if name == "manifest.json" else (directory / name).open("rb") as stream:
                    info = tarfile.TarInfo(name)
                    info.size = item["size_bytes"]
                    info.mode = 0o644
                    archive.addfile(info, stream)
    return output


def _verify_bundle(directory: Path, source: dict | None = None) -> None:
    manifest = json.loads((directory / "manifest.json").read_text())
    if source is not None:
        archive_path = directory / ".bundle.tar.gz"
        if sha256_file(archive_path) != (source["sha256"], source["size_bytes"]):
            raise ValidationError("Cached conversion bundle checksum or size mismatch")
        with tarfile.open(archive_path, "r:gz") as archive:
            if json.load(archive.extractfile("manifest.json")) != manifest:
                raise ValidationError("Cached conversion manifest differs from the verified bundle")
    names = [item["path"] for item in manifest["files"]]
    if manifest["version"] != 1 or manifest["entrypoint"] not in names or len(names) != len(set(names)):
        raise ValidationError("Invalid conversion bundle manifest")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if set(names) | {"manifest.json"} | ({".bundle.tar.gz"} if source else set()) != actual:
        raise ValidationError("Conversion bundle members differ from manifest")
    for item in manifest["files"]:
        path = directory / _safe_path(item["path"])
        if path.is_symlink() or sha256_file(path) != (item["sha256"], item["size_bytes"]):
            raise ValidationError("Conversion bundle file checksum or size mismatch")


def _entrypoint(directory: Path) -> Path:
    return directory / json.loads((directory / "manifest.json").read_text())["entrypoint"]


def fetch_conversion(source: dict, cache_dir: Path | None = None):
    from .fetch import default_cache_dir
    from .registry_http import read_registry_json_authenticated

    artifact = _artifact(read_registry_json_authenticated, source["read_api_url"], source["run_id"])
    if any(artifact[key] != source[key] for key in FIELDS) or artifact["id"] != source["artifact_id"]:
        raise ValidationError("Conversion reference no longer matches the saved plan")
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / "conversions" / source["sha256"]
    if destination.exists():
        _verify_bundle(destination, source)
        return _entrypoint(destination), True, source["sha256"], source["size_bytes"]
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        bundle = Path(tmp) / "onnx.tar.gz"
        with urlopen(artifact["download_url"], timeout=120) as response, bundle.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256_file(bundle) != (source["sha256"], source["size_bytes"]):
            raise ValidationError("Conversion download checksum or size mismatch")
        unpacked = Path(tmp) / "output"
        unpacked.mkdir()
        with tarfile.open(bundle, "r:gz") as archive:
            members = archive.getmembers()
            if len({m.name for m in members}) != len(members) or any(not m.isfile() for m in members):
                raise ValidationError("ONNX bundle must contain unique regular files only")
            for member in members:
                path = unpacked / _safe_path(member.name)
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        _verify_bundle(unpacked)
        bundle.rename(unpacked / ".bundle.tar.gz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            unpacked.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            _verify_bundle(destination, source)
    return _entrypoint(destination), False, source["sha256"], source["size_bytes"]


def publish_conversion(
    root: Path,
    model_id: str,
    directory: Path,
    *,
    client,
    store,
    bucket: str,
    environment: str,
    branch: str,
    git_sha: str,
    workflow: str,
    validation: str,
) -> dict:
    if validation != "passed":
        raise ValidationError("Conversion publication requires passed conversion tests")
    model = load_and_validate_model(root / "models" / model_id)
    fingerprint = conversion_fingerprint(root, model)
    outputs = conversion_outputs(root / "models" / model_id)
    bundle = bundle_conversion(directory, directory / "onnx.tar.gz", outputs)
    sha, size = sha256_file(bundle)
    key = "conversion-" + digest([workflow, environment, model_id, fingerprint, sha])
    run = client.request(
        "POST",
        "/v1/runs",
        {
            "run_type": "model_conversion",
            "commit_sha": git_sha,
            "git_ref": f"refs/heads/{branch}",
            "run_fingerprint": fingerprint,
            "environment": {"fingerprint": digest(["conversion", environment])},
            "metadata": {"model_id": model_id, "github_run_id": workflow},
        },
        key + "-create",
    )
    path = f"/v1/runs/{run['run_id']}"
    upstream = model["conversion"]["default"]["source"]
    client.request(
        "PUT",
        path + "/inputs/upstream",
        {
            "input_type": "model-source",
            "source_reference": model["upstream"]["repository"],
            "sha256": source_identity(upstream),
            "metadata": {"source": upstream},
        },
        key + "-input",
    )
    client.request(
        "PUT",
        path + "/parameters",
        {
            "parameters": {
                "model_id": model_id,
                "conversion_fingerprint": fingerprint,
                "conversion": model["conversion"],
                "outputs": outputs,
            },
        },
        key + "-parameters",
    )
    stored = store.ensure_native_sha256(bundle, f"models/conversions/{model_id}/{sha}/onnx.tar.gz", sha)
    client.request(
        "PUT",
        path + "/artifacts/onnx",
        {
            "artifact_type": "model-onnx",
            "s3_bucket": bucket,
            "s3_key": stored.key,
            "s3_version_id": stored.version_id,
            "sha256": sha,
            "size_bytes": size,
            "media_type": "application/gzip",
            "retention_class": "branch",
            "metadata": {"validation": "passed", "entrypoint": outputs[0], "bundle_version": 1},
        },
        key + "-artifact",
    )
    client.request(
        "PUT",
        path + "/test-results/correctness/conversion",
        {
            "status": "passed",
            "summary": {
                "onnx_checked": [name for name in outputs if name.endswith(".onnx")],
                "model_tests": validation,
            },
        },
        key + "-test",
    )
    client.request("POST", path + "/finalize", {"status": "completed"}, key + "-finalize")
    return {"run_id": run["run_id"], "conversion_fingerprint": fingerprint, "sha256": sha, "size_bytes": size}
