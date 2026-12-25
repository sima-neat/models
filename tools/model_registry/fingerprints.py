"""Fingerprints: what a compile, a performance benchmark, or an accuracy benchmark depends on.

A fingerprint hashes everything a stage's result depends on. Each published run carries its fingerprint as
the run fingerprint, so a registry run with the same fingerprint means that stage need not run again.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .benchmark_declarations import (
    ACCURACY_REQUIREMENTS,
    BASELINE_SCRIPT,
    PERFORMANCE_REQUIREMENTS,
    SCRIPTS,
    benchmark_runner,
    benchmarked_profiles,
    recognizes_speech,
)
from .conversion import HELPER_PACKAGE, ONNX_GRAPH_TOOLING, STAGE_HELPERS, SURGERY_HELPER, local_imports
from .dependencies import onnx_opset_version, resolve_benchmark_runtime, resolve_model_compiler
from .errors import ValidationError
from .model import CONVERSION_FILES, SCRIPTS_DIR, build_profile_for, compile_invocations_for, load_and_validate_model
from .package import package_resources
from .source import source_identity

# Shared code used by ONNX builds.
COMPILE_TOOLING = (
    "scripts/run_model_compilation.sh",
    "tools/model_registry/model.py",
    "tools/model_utils/compile.py",
    "tools/model_registry/mla_stage_simulation.py",
    "tools/model_inputs/images.py",
)
# Read only by the compile of a model that declares numerical_fidelity.
FIDELITY_TOOLING = "tools/model_utils/fidelity.py"

_IGNORED_BUILD_PARTS = {".git", "__pycache__"}
_IGNORED_BUILD_SUFFIXES = {".pyc", ".pyo"}
# Customer-facing inference script consumed by benchmark scripts, never a compile input.
INFERENCE_SCRIPT = "scripts/inference.py"
# Siblings a benchmark reaches by these names are the model's own: missing, they fail the stage, not fall through to
# another module of that name.
BENCHMARK_SIBLINGS = ("inference", "calibration")
PACKAGE_INPUT_TOOLING = "tools/model_inputs/package.py"
ACCURACY_HELPER_TOOLING = "tools/model_report/accuracy.py"
PERFORMANCE_HELPER_TOOLING = "tools/model_report/performance.py"
# Conversion produces the pinned source, the benchmarks and inference script consume the MPK, the baseline scripts
# run the source on a host, the conversion, accuracy and performance helpers serve only their stages, and
# utils/__init__.py holds only its docstring; none changes compilation. utils/compile_helpers.py and
# utils/surgery_helpers.py stay compile inputs.
NON_COMPILE_SCRIPTS = {
    *SCRIPTS.values(),
    BASELINE_SCRIPT,
    INFERENCE_SCRIPT,
    *CONVERSION_FILES,
    *(
        f"{SCRIPTS_DIR}/{helper}"
        for helper in {*STAGE_HELPERS, HELPER_PACKAGE} - {"utils/compile_helpers.py", SURGERY_HELPER}
    ),
}

# Each benchmark stage's registry run type.
BENCHMARK_RUN_TYPES = {"performance": "model_performance", "accuracy": "model_accuracy"}
# Bump only when a non-fingerprinted workflow or Core-installer change could alter measured results.
BENCHMARK_FINGERPRINT_VERSION = 1
# Report writing, schema validation, and publication. Workflow YAML and neat_core.py stay out because the pinned
# Core is hashed under runtime, and CI plumbing or install-retry edits must not re-measure every model.
# metrics.json is left out: it names and labels metrics, so adding or editing one must not rerun every benchmark.
BOARD_STAGE_TOOLING = (
    "tools/model_report/__init__.py",
    "schemas/model-report.schema.json",
    "tools/model_registry/report_publication.py",
)
PERFORMANCE_TOOLING = (
    *BOARD_STAGE_TOOLING,
    "scripts/unpack_benchmark_datasets.sh",
    "scripts/run_model_performance.sh",
)
LLIMA_PERFORMANCE_TOOLING = (
    "tools/model_report/generation_benchmark.py",
    "tools/model_report/board_telemetry.py",
    "scripts/install_mole_benchmark_runtime.sh",
    "scripts/stage_benchmark_inputs.sh",
)
# What the accuracy.py of a deployment that generates text shares: the MoLE scorer and the MoLE it installs.
# Hashed only for those models, so a change there reruns their accuracy and no other model's.
LLIMA_ACCURACY_TOOLING = (
    "tools/model_report/genai_accuracy.py",
    "scripts/install_mole_benchmark_runtime.sh",
)
# The 720p benchmark frame, which the performance.py of a model that PyNeat measures builds.
FRAME_TOOLING = "tools/model_inputs/frame.py"
ACCURACY_TOOLING = (
    *BOARD_STAGE_TOOLING,
    # The seeded draw every accuracy.py takes its --limit sample from.
    "tools/model_inputs/subset.py",
    "tools/model_registry/runtime_files.py",
    "scripts/install_dataset_registry.sh",
    "scripts/cache_accuracy_dataset.sh",
    "scripts/unpack_benchmark_datasets.sh",
    "scripts/run_model_accuracy.sh",
)
# What a speech model's accuracy.py shares: the recording reader, the transcription loop and the transcript
# scorer. Hashed only for models whose accuracy datasets require a speech metric, so a change there reruns the
# accuracy of speech recognition models and of text-to-speech models scored by WER, and of no other model. Every
# metric the scorer computes belongs in SPEECH_METRICS: wer_as_written reads the same module, so leaving it out
# would reuse a result from an older implementation.
SPEECH_METRICS = {"wer", "wer_as_written", "cer"}
FLEURS_READER = "tools/model_inputs/fleurs.py"
SPEECH_ACCURACY_TOOLING = (
    FLEURS_READER,
    "tools/model_report/english_normalizer.py",
    "tools/model_report/english_spelling.json",
    "tools/model_report/speech_accuracy.py",
    "tools/model_report/speech_error_rates.py",
    "tools/model_report/speech_transcript.py",
)
# What a speech model's performance.py shares: the recording reader and the timed passes. Hashed only for models
# that recognize speech. A text-to-speech model's performance.py hashes only the reader, when it imports it.
SPEECH_PERFORMANCE_TOOLING = (
    FLEURS_READER,
    "tools/model_report/speech_performance.py",
    "tools/model_report/speech_transcript.py",
)
# The client of Neat's GenAI server, which a speech model packaged as a deployment folder transcribes through in
# both stages. Hashed only for those models, so a change there reruns no speech model that runs its own graphs.
GENAI_TRANSCRIPTION_TOOLING = "tools/model_inputs/genai_transcription.py"
# The adapter that times a speech model's standalone inference. Hashed only for the stage scripts that import it.
SPEECH_TIMING_TOOLING = "tools/model_report/speech_timing.py"
# Readers of datasets only some speech models evaluate, by registry ID: hashed into the accuracy fingerprint of the
# models that declare the dataset, so a reader change reruns only them. fleurs.py stays in the speech lists.
DATASET_READER_TOOLING = {"librispeech": "tools/model_inputs/librispeech.py"}


def _hash_files(digest: Any, root: Path, paths: set[Path] | list[Path]) -> None:
    for path in sorted(set(paths), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode()
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)


def _fingerprint(identity: dict[str, Any]) -> str:
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _file_digests(root: Path, required: list[str], optional: list[str] = ()) -> dict[str, str | None]:
    digests: dict[str, str | None] = {}
    for relative in [*required, *optional]:
        path = root / relative
        if not path.is_file():
            if relative in required:
                raise ValidationError(f"stage input not found: {relative}")
            digests[relative] = None
            continue
        digests[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _imports_module(paths: Iterable[Path], target: str) -> bool:
    """Whether any Python file in paths imports the dotted module name target."""
    for path in paths:
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except SyntaxError as exc:
            raise ValidationError(f"{path}: cannot read its imports: {exc}") from exc
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name == target or alias.name.startswith(f"{target}.") for alias in node.names):
                    return True
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module == target or node.module.startswith(f"{target}."):
                    return True
                if any(f"{node.module}.{alias.name}" == target for alias in node.names):
                    return True
    return False


def _compile_input_files(root: Path, model: dict[str, Any]) -> list[Path]:
    """Code the compile runs: the shared runner and the model's scripts."""
    candidates: list[Path] = []
    for relative in (*COMPILE_TOOLING, *([FIDELITY_TOOLING] if model.get("numerical_fidelity") else [])):
        path = root / relative
        if not path.is_file():
            raise ValidationError(f"model compile input not found: {path}")
        candidates.append(path)
    model_dir = root / "models" / model["id"]
    model_scripts = [
        item
        for item in (model_dir / SCRIPTS_DIR).rglob("*")
        if item.is_file()
        and item.suffix in {".py", ".sh"}
        and item.relative_to(model_dir).as_posix() not in NON_COMPILE_SCRIPTS
    ]
    candidates.extend(model_scripts)
    if _imports_module((item for item in model_scripts if item.suffix == ".py"), "model_utils.onnx_graph"):
        onnx_graph = root / ONNX_GRAPH_TOOLING
        if not onnx_graph.is_file():
            raise ValidationError(f"model compile input not found: {onnx_graph}")
        candidates.append(onnx_graph)
    symlinks = sorted(item for item in candidates if item.is_symlink())
    if symlinks:
        relative = ", ".join(item.relative_to(root).as_posix() for item in symlinks)
        raise ValidationError(f"build inputs must not be symbolic links: {relative}")
    return sorted(
        {
            item
            for item in candidates
            if not (_IGNORED_BUILD_PARTS & set(item.relative_to(root).parts))
            and item.suffix not in _IGNORED_BUILD_SUFFIXES
        },
        key=lambda item: item.relative_to(root).as_posix(),
    )


def _calibration_projection(model: dict[str, Any], binding: dict[str, Any]) -> dict[str, Any] | None:
    calibration_id = binding.get("calibration")
    if calibration_id is None:
        return None
    try:
        return next(item for item in model["calibrations"] if item["id"] == calibration_id)
    except StopIteration as exc:  # Kept fail-closed even when called without full catalog validation.
        raise ValidationError(f"unknown calibration {calibration_id!r}") from exc


def _component_compile_projection(component: dict[str, Any]) -> dict[str, Any]:
    source = component["source"]
    if source["type"] == "conversion":
        source = {"type": "conversion", "sha256": source["sha256"]}
    return {"id": component["id"], "source": source}


def _binding_compile_projection(model: dict[str, Any], binding: dict[str, Any]) -> dict[str, Any]:
    return {
        **{key: binding[key] for key in ("id", "parameters") if key in binding},
        **({"calibration": _calibration_projection(model, binding)} if binding.get("calibration") is not None else {}),
    }


def compile_fingerprint(
    repository: str | Path,
    model_id: str,
    profile_id: str,
    compile_invocation_id: str,
    compiler_version: str,
    *,
    conversion_sources: dict[str, Any] | None = None,
) -> str:
    """Identity of one compile invocation: what it compiles, how, and with which compiler."""
    root = Path(repository).expanduser().resolve()
    compiler = compiler_version.strip()
    if not compiler:
        raise ValidationError("compiler version must not be empty")
    model = load_and_validate_model(root / "models" / model_id, root / "schemas" / "model.schema.json")
    try:
        profile = next(item for item in model["build_profiles"] if item["id"] == profile_id)
        invocation = next(item for item in compile_invocations_for(profile) if item["id"] == compile_invocation_id)
    except StopIteration as exc:
        raise ValidationError(f"unknown compile invocation: {model_id}/{profile_id}/{compile_invocation_id}") from exc
    from .conversion import apply_selection

    apply_selection(model, conversion_sources, root=root)
    components = {item["id"]: item for item in model["components"]}
    bindings = {item["id"]: item for item in profile["components"]}
    if any(components[item]["interface"]["format"] == "huggingface" for item in invocation["components"]):
        # LLiMa recipes orchestrate a pinned compiler; graph options belong in parameters.
        return _fingerprint(
            {
                "compiler_version": compiler,
                "target": profile["target"],
                "components": [
                    {
                        "source_sha256": source_identity(components[component_id]["source"]),
                        "parameters": bindings[component_id]["parameters"],
                    }
                    for component_id in invocation["components"]
                ],
            }
        )
    identity = {
        "model_id": model_id,
        "compile_invocation": {
            "id": compile_invocation_id,
            "components": [
                {
                    "component": _component_compile_projection(components[component_id]),
                    "binding": _binding_compile_projection(model, bindings[component_id]),
                }
                for component_id in invocation["components"]
            ],
        },
        "build_profile": {
            "id": profile_id,
            "target": profile["target"],
        },
        # scripts/compile.py measures numerical fidelity as it compiles.
        "fidelity": model.get("numerical_fidelity"),
        # Packages are assembled only when their profile compiles, so a changed resource must recompile it.
        # Models without resources keep their fingerprints.
        **(
            {
                "resources": [
                    {
                        "id": item["id"],
                        "source_sha256": source_identity(item["source"]),
                        "install_path": item["install_path"],
                    }
                    for item in package_resources(model)
                ]
            }
            if model.get("resources")
            else {}
        ),
        "compiler_version": compiler,
        # convert.py exports the graph compile.py compiles at this opset.
        "onnx_opset": onnx_opset_version(root),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
    _hash_files(digest, root, _compile_input_files(root, model))
    return digest.hexdigest()


def benchmark_fingerprint(
    repository: str | Path,
    model: dict[str, Any],
    build_profile_id: str,
    builds: dict[str, dict[str, Any]],
    stage: str,
) -> str:
    """Identity of a build profile's whole-model benchmark on a DevKit.

    ``builds`` maps each component ID to its compile ``run_id`` and, for MPKs, ``artifact_sha256``; it covers
    the build of every component, the stage's declaration, the model's script, and the shared tooling. An
    accuracy declaration holds each dataset it evaluates with the metrics its datasets/<id>.yaml requires for
    the model's tasks, so changing another task's entry or another dataset's file keeps this fingerprint. The
    performance of a model PyNeat measures uses the first dataset of a profile with accuracy, without the scoring
    requirements.
    """
    root = Path(repository).expanduser().resolve()
    model_id = str(model["id"])
    if stage not in model:
        raise ValidationError(f"{model_id} declares no {stage}")
    components = [component["id"] for component in model["components"]]
    missing = [component_id for component_id in components if component_id not in builds]
    if missing:
        raise ValidationError(f"{stage} of {model_id}/{build_profile_id} needs compiled component {missing[0]!r}")
    model_dir = f"models/{model_id}"
    # The stage script and every local module it reaches, such as inference.py, calibration.py or its helper.
    scripts = root / model_dir / SCRIPTS_DIR
    local, imports = local_imports(scripts, root / model_dir / SCRIPTS[stage])
    imported = {name.partition(".")[0] for name in imports}
    local.update(scripts / f"{name}.py" for name in BENCHMARK_SIBLINGS if name in imported)
    required = [path.relative_to(root).as_posix() for path in sorted(local)]
    required.extend(PERFORMANCE_TOOLING if stage == "performance" else ACCURACY_TOOLING)
    if "model_inputs.package" in imports:
        required.append(PACKAGE_INPUT_TOOLING)
    if stage == "accuracy" and "model_report.accuracy" in imports:
        required.append(ACCURACY_HELPER_TOOLING)
    if stage == "performance" and "model_report.performance" in imports:
        required.append(PERFORMANCE_HELPER_TOOLING)
    if "model_report.speech_timing" in imports:
        required.append(SPEECH_TIMING_TOOLING)
    native = model["components"][0]["interface"]["format"] == "huggingface"
    performance_input = None
    if stage == "performance":
        runner = benchmark_runner(model)
        # run_model_performance.sh gives a model PyNeat measures, a speech deployment included, only the first
        # dataset returned for this profile, and a model MoLE measures none.
        if runner == "pyneat" and build_profile_id in benchmarked_profiles(model, "accuracy"):
            name, pin = next(iter(model["accuracy"]["datasets"].items()))
            performance_input = {"name": name, "sha256": pin["sha256"]}
        required.extend(LLIMA_PERFORMANCE_TOOLING if runner == "mole" else [FRAME_TOOLING])
        if recognizes_speech(model):
            required.extend(SPEECH_PERFORMANCE_TOOLING)
        elif "model_inputs.fleurs" in imports:
            # A text-to-speech model reads its prompts from FLEURS and never runs the transcription timer.
            required.append(FLEURS_READER)
    if stage == "accuracy" and benchmark_runner(model) == "mole":
        required.extend(LLIMA_ACCURACY_TOOLING)
    if stage == "accuracy" and any(
        SPEECH_METRICS.intersection(dataset["required_metrics"]) for dataset in model[stage]["datasets"].values()
    ):
        required.extend(SPEECH_ACCURACY_TOOLING)
    if stage == "accuracy":
        evaluated = {dataset["id"] for dataset in model[stage]["datasets"].values()}
        required.extend(reader for dataset_id, reader in DATASET_READER_TOOLING.items() if dataset_id in evaluated)
    if native and recognizes_speech(model):
        required.append(GENAI_TRANSCRIPTION_TOOLING)
    runtime = resolve_benchmark_runtime(root)
    if not native:
        runtime.pop("llima", None)
    optional = [f"{model_dir}/{ACCURACY_REQUIREMENTS if stage == 'accuracy' else PERFORMANCE_REQUIREMENTS}"]
    baseline = build_profile_for(model, build_profile_id).get("benchmark_baseline") if stage == "performance" else None
    if baseline:
        reference = load_and_validate_model(root / "models" / baseline["model_id"])
        invocation = compile_invocations_for(build_profile_for(reference, baseline["build_profile"]))[0]
        baseline = {
            **baseline,
            "compile_fingerprint": compile_fingerprint(
                root,
                reference["id"],
                baseline["build_profile"],
                invocation["id"],
                resolve_model_compiler(root)["identity"],
            ),
        }
    return _fingerprint(
        {
            "version": BENCHMARK_FINGERPRINT_VERSION,
            "stage": stage,
            "model_id": model_id,
            "build_profile_id": build_profile_id,
            "builds": {
                component_id: {
                    "compile_run_id": builds[component_id]["run_id"],
                    # Completed native runs are immutable; selection records identify them without file digests.
                    **({} if native else {"artifact_sha256": builds[component_id]["artifact_sha256"]}),
                }
                for component_id in components
            },
            stage: {key: value for key, value in model[stage].items() if key != "build_profiles"},
            **({"performance_input": performance_input} if performance_input else {}),
            **({"benchmark_baseline": baseline} if baseline else {}),
            "files": _file_digests(root, required, optional),
            "runtime": runtime,
        }
    )
