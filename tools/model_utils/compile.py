"""What every ONNX model's scripts/compile.py shares: its command line, its build parameters, the compiler log
level, a temporary build directory, and the MPK it finds, reads, and audits.

The recipe stays in the model: quantization, the compile call, calibration preprocessing, precision marks, and the
interface its MPK must have. Graph surgery belongs to the conversion. Every ONNX compile imports this module, so an
edit recompiles every ONNX build. It imports only what the Model Compiler environment has. fidelity.py holds the
numerical fidelity measurement.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import os
import tarfile
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from model_registry.model import conversion_outputs, load_model, profile_component_for


def compiler_log_level() -> int:
    """The log level a recipe passes to the Model Compiler.

    DEBUG in a GitHub Actions job, so a failed CI compile leaves its full log. INFO anywhere else, so a compile on
    a developer's machine stays readable.
    """
    return logging.DEBUG if os.environ.get("GITHUB_ACTIONS") == "true" else logging.INFO


@dataclass(frozen=True)
class CompileArguments:
    """What scripts/run_model_compilation.sh passes to compile.py, with each path resolved."""

    # The conversion's outputs in conversion.outputs order, or the one pinned ONNX source.
    models: list[Path]
    output_dir: Path
    build_profile: str
    dataset: Path | None
    fidelity_dataset: Path | None


def parse_arguments(description: str, model_dir: Path, argv: Sequence[str] | None = None) -> CompileArguments:
    """Resolve the selected build's files and datasets in the order declared by model.yaml."""
    metadata = load_model(model_dir)
    profiles = [profile["id"] for profile in metadata["build_profiles"]]
    calibrations = [
        f"{profile['id']} uses {binding['calibration']}"
        for profile in metadata["build_profiles"]
        for binding in profile["components"]
        if binding.get("calibration")
    ]
    fidelity = metadata.get("numerical_fidelity")

    # Keep the docstring's line breaks, so its example command stays runnable in --help.
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model", type=_path, action="append", required=True, help="a verified source file; one per conversion output"
    )
    parser.add_argument("--output-dir", type=_path, required=True, help="the build's output directory")
    parser.add_argument(
        "--build-profile",
        required=True,
        choices=profiles,
        metavar="PROFILE",
        help=f"available profiles: {', '.join(profiles)}",
    )
    # The runner passes the invocation, which a profile names after itself.
    parser.add_argument("--compile-invocation", help=argparse.SUPPRESS)
    parser.add_argument(
        "--dataset",
        type=_path,
        help="calibration data: " + ", ".join(calibrations) if calibrations else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--fidelity-dataset",
        type=_path,
        help=(
            f"required for fidelity: {fidelity['dataset']['id']} {fidelity['dataset']['variant']}"
            if fidelity
            else argparse.SUPPRESS
        ),
    )
    args = parser.parse_args(argv)
    if args.compile_invocation not in (None, args.build_profile):
        parser.error("a build profile compiles in one invocation named after it")

    models = _model_paths(parser, args.model, model_dir, metadata)
    dataset = args.dataset.expanduser().resolve() if args.dataset is not None else None
    if dataset is not None and not dataset.exists():
        parser.error(f"dataset does not exist: {dataset}")
    if args.fidelity_dataset is None and fidelity is not None:
        parser.error("model.yaml declares numerical_fidelity; pass --fidelity-dataset")
    fidelity_dataset = args.fidelity_dataset.expanduser().resolve() if args.fidelity_dataset is not None else None
    if fidelity_dataset is not None and not fidelity_dataset.exists():
        parser.error(f"fidelity dataset does not exist: {fidelity_dataset}")
    output_dir = args.output_dir.expanduser().resolve()
    return CompileArguments(models, output_dir, args.build_profile, dataset, fidelity_dataset)


def _path(value: str) -> Path:
    # Path("") would silently turn an unset dataset variable into the working directory.
    if not value:
        raise argparse.ArgumentTypeError("needs a nonempty path; pass . for the current directory")
    return Path(value)


def _model_paths(
    parser: argparse.ArgumentParser, passed: list[Path], model_dir: Path, metadata: dict[str, Any]
) -> list[Path]:
    """Return the --model files resolved, in conversion.outputs order, or stop through parser.error."""
    # Check names before resolving, so a model.onnx symbolic link to a content-addressed file passes.
    if metadata["components"][0]["source"]["type"] == "conversion":
        expected = conversion_outputs(model_dir)
        by_name = {path.name: path for path in passed}
        if len(by_name) != len(passed) or set(by_name) != set(expected):
            parser.error(f"pass one --model per conversion output: {', '.join(expected)}")
        passed = [by_name[name] for name in expected]
    elif len(passed) != 1 or passed[0].suffix != ".onnx":
        parser.error(f"pass one --model, the verified ONNX source, not {' '.join(map(str, passed))}")
    models = [path.expanduser().resolve() for path in passed]
    for model in models:
        if not model.is_file():
            parser.error(f"model does not exist: {model}")
    return models


def component_parameters(model_dir: Path, profile_id: str, component_id: str) -> dict[str, Any]:
    """Return one component's parameters in a build profile, raising ValidationError if undeclared."""
    _, binding = profile_component_for(load_model(model_dir), profile_id, component_id)
    return binding["parameters"]


@contextmanager
def temporary_build_dir() -> Iterator[Path]:
    """A directory for the compiler's intermediate files, removed on exit, under RUNNER_TEMP when CI sets it."""
    with tempfile.TemporaryDirectory(prefix="model-build-", dir=os.environ.get("RUNNER_TEMP")) as directory:
        try:
            yield Path(directory)
        except SystemExit as error:
            # AFE can exit with status zero on a fatal error, before the recipe audits the MPK.
            if error.code not in (0, None):
                raise
            raise RuntimeError("Model Compiler exited before the build finished") from error


def find_one_mpk(directory: Path) -> Path:
    """Return the one *_mpk.tar.gz the compiler wrote into directory, raising RuntimeError otherwise."""
    archives = sorted(directory.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one MPK in {directory}, found {[archive.name for archive in archives]}")
    return archives[0]


def read_mpk_manifest(archive: Path) -> tuple[list[str], dict[str, Any]]:
    """The member names of an MPK archive and its one _mpk.json manifest, refusing a link or a path outside it."""
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                raise RuntimeError(f"unsafe MPK member: {member.name}")
        names = [member.name for member in members]
        manifests = [name for name in names if name.endswith("_mpk.json")]
        if len(manifests) != 1:
            raise RuntimeError(f"expected one MPK manifest, found {manifests}")
        source = stream.extractfile(manifests[0])
        if source is None:
            raise RuntimeError(f"cannot read MPK manifest: {manifests[0]}")
        return names, json.load(source)


def audit_single_mla_mpk(
    archive: Path, *, input_bytes: dict[str, int], output_bytes: list[int], output_kernel: str
) -> None:
    """Require one MLA plugin, one ELF, no host plugin or shared object, and the declared interface and kernel."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )

    input_nodes = manifest.get("input_nodes", [])
    inputs = {node.get("name"): node.get("size") for node in input_nodes}
    if len(inputs) != len(input_nodes):
        raise RuntimeError(f"MPK input interface repeats an input: {[node.get('name') for node in input_nodes]}")
    if inputs != input_bytes:
        raise RuntimeError(f"MPK input interface mismatch: {inputs}")

    terminal = plugins[-1]
    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    if kernel != output_kernel:
        raise RuntimeError(f"MPK output kernel mismatch: {kernel!r}, expected {output_kernel!r}")
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    if outputs != output_bytes:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}")


def audit_float32_single_mla_mpk(
    archive: Path,
    input_shapes: Mapping[str, Sequence[int]],
    output_shapes: Sequence[Sequence[int]],
    *,
    output_kernel: str = "pass_through",
) -> None:
    """Require one MLA segment with no host fallback and the float32 interface implied by input_shapes/output_shapes."""
    input_bytes = {name: math.prod(shape) * 4 for name, shape in input_shapes.items()}
    output_bytes = [math.prod(shape) * 4 for shape in output_shapes]
    audit_single_mla_mpk(archive, input_bytes=input_bytes, output_bytes=output_bytes, output_kernel=output_kernel)


def _run_subprocess_worker(target: Callable[..., Any], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    # AFE can raise SystemExit(None) or SystemExit(0) on fatal error, which must not make the worker exit 0.
    try:
        target(**arguments)
    except BaseException as error:
        raise RuntimeError(f"{target.__name__} failed") from error


def run_in_subprocess(target: Callable[..., Any], **kwargs: Any) -> None:
    """Run a module-level compile step in a fresh spawned process so compiler memory is released on exit."""
    name = target.__name__
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(
        name=name, target=_run_subprocess_worker, args=(target, kwargs)
    )
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)
