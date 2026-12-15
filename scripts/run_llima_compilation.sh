#!/usr/bin/env bash
# Compile and deploy one LLiMa model into a complete registry artifact.
# Usage: run_llima_compilation.sh <model_dir> <build_profile> <compile_invocation> <output_root>
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 <model_dir> <build_profile> <compile_invocation> <output_root>" >&2
  exit 2
fi
MODEL_DIR="$(cd "$1" && pwd)"
BUILD_PROFILE_ID="$2"
COMPILE_INVOCATION_ID="$3"
MODEL_ID="$(basename "$MODEL_DIR")"
REPOSITORY="$(cd "$MODEL_DIR/../.." && pwd)"
PROFILE_OUTPUT_DIR="$4/$MODEL_ID/$BUILD_PROFILE_ID"
PYTHON="${MODEL_COMPILER_PYTHON:-python3}"

command -v llima-compile >/dev/null || { echo "LLiMa is missing from the Model Compiler environment" >&2; exit 1; }
command -v llima-deploy >/dev/null || { echo "llima-deploy is missing from the Model Compiler environment" >&2; exit 1; }

component_id="$("$PYTHON" -m model_registry matrix --repository "$REPOSITORY" \
  --models "$MODEL_ID" --profiles "$BUILD_PROFILE_ID" | "$PYTHON" -c '
import json, sys
entries = [entry for entry in json.load(sys.stdin)["include"] if entry["compile_invocation_id"] == sys.argv[1]]
if len(entries) != 1 or len(entries[0]["component_ids"]) != 1:
    raise SystemExit("LLiMa requires one component per compile invocation")
print(entries[0]["component_id"])
' "$COMPILE_INVOCATION_ID")"
cache_args=()
if [[ -n "${MODEL_REGISTRY_CACHE_DIR:-}" ]]; then
  cache_args=(--cache-dir "$MODEL_REGISTRY_CACHE_DIR")
fi
checkpoint="$("$PYTHON" -m model_registry fetch "$MODEL_DIR" --component "$component_id" \
  ${cache_args[@]+"${cache_args[@]}"} --json | "$PYTHON" -c '
import json, sys
print(json.load(sys.stdin)["path"])
')"
# An action model's profile names its LeRobot dataset as its calibration; other models have none.
calibration="$("$PYTHON" -m model_registry fetch-calibration "$MODEL_DIR" --build-profile "$BUILD_PROFILE_ID" \
  --component "$component_id" ${cache_args[@]+"${cache_args[@]}"} --json | "$PYTHON" -c '
import json, sys
print(json.load(sys.stdin)["path"])
')"

rm -rf "$PROFILE_OUTPUT_DIR"
mkdir -p "$(dirname "$PROFILE_OUTPUT_DIR")"
work="$(mktemp -d "$(dirname "$PROFILE_OUTPUT_DIR")/.llima-XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BUILD_PROFILE_ID="$BUILD_PROFILE_ID" "$PYTHON" - \
  "$MODEL_DIR" "$BUILD_PROFILE_ID" "$component_id" "$checkpoint" "$work/compiled" "$calibration" <<'PY'
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.parse import urlsplit
from model_registry.artifact import save_llima_recipe
from model_registry.model import load_and_validate_model

model_dir, profile_id, component_id, checkpoint, output, calibration = sys.argv[1:]
model = load_and_validate_model(model_dir)
# LLiMa derives artifact names from the checkpoint directory's basename.
named_checkpoint = Path(output).parent / "source" / Path(urlsplit(model["upstream"]["repository"]).path).name
named_checkpoint.parent.mkdir()
named_checkpoint.symlink_to(Path(checkpoint).parent.resolve(), target_is_directory=True)
profile = next(item for item in model["build_profiles"] if item["id"] == profile_id)
component = next(item for item in model["components"] if item["id"] == component_id)
source = component["source"]
binding = next(item for item in profile["components"] if item["id"] == component_id)
parameters = binding["parameters"]
files = {item["path"]: item["uri"] for item in source["files"]}
source_root = Path(checkpoint).parents[len(Path(source["entrypoint"]).parts) - 1]
arguments = []
for name, value in parameters.items():
    if name in {"precision", "speculative_method", "draft_precision", "draft_model_path", "tokenizer"} or (
        name == "language_group_size" and value == 128
    ):
        continue
    if isinstance(value, bool):
        arguments.append(f"--{'' if value else 'no-'}{name}")
    else:
        arguments.extend([f"--{name}", str(value)])
if "draft_model_path" in parameters:
    draft = Path(parameters["draft_model_path"])
    named_draft = named_checkpoint.parent / draft.name
    named_draft.symlink_to((source_root / draft).resolve(), target_is_directory=True)
    arguments.extend(["--draft_model_path", str(named_draft)])
if "tokenizer" in parameters:
    # A policy's backbone tokenizer files (and configuration, when it has one), pinned in a folder of the file set.
    tokenizer_files = sorted(path for path in files if path.startswith(parameters["tokenizer"] + "/"))
    if not tokenizer_files:
        raise SystemExit(f"tokenizer {parameters['tokenizer']!r} names no pinned folder")
    named_tokenizer = named_checkpoint.parent / Path(parameters["tokenizer"]).name
    named_tokenizer.symlink_to((source_root / parameters["tokenizer"]).resolve(), target_is_directory=True)
    arguments.extend(["--tokenizer", str(named_tokenizer)])
datasets = {}
if calibration:
    # LLiMa records an action model's requests, with the float model's actions, from a LeRobot dataset folder.
    pin = next(item for item in model["calibrations"] if item["id"] == binding["calibration"])["dataset"]
    data = named_checkpoint.parent / binding["calibration"]
    with tarfile.open(calibration) as archive:
        archive.extractall(data, filter="data")
    arguments.extend(["--data", str(data)])
    datasets[data.name] = (pin["id"], pin["variant"])
subprocess.run(["bash", str(Path(model_dir) / "scripts/compile.sh"), str(named_checkpoint), output, *arguments], check=True)
checkpoints = {named_checkpoint.name: files[source["entrypoint"]]}
output_name = named_checkpoint.name.removesuffix("-Safetensors")
if output_name == named_checkpoint.name:
    output_name += "-" + parameters["precision"]
saved_arguments = [named_checkpoint.name, output_name, *arguments]
if "draft_model_path" in parameters:
    saved_arguments[saved_arguments.index("--draft_model_path") + 1] = named_draft.name
    saved_arguments[1] += "-DFlash" if parameters.get("speculative_method") == "dflash" else "-MTP"
    checkpoints[named_draft.name] = files[parameters["draft_model_path"] + "/config.json"]
if "tokenizer" in parameters:
    saved_arguments[saved_arguments.index("--tokenizer") + 1] = named_tokenizer.name
    # The folder downloads as the repository of its first Hugging Face file; a file pinned on another host
    # downloads into the folder by itself.
    for path in tokenizer_files:
        if files[path].startswith("hf://"):
            checkpoints.setdefault(named_tokenizer.name, files[path])
        else:
            checkpoints[f"{named_tokenizer.name}/{path.removeprefix(parameters['tokenizer'] + '/')}"] = files[path]
if calibration:
    saved_arguments[saved_arguments.index("--data") + 1] = data.name
save_llima_recipe(Path(model_dir) / "scripts", Path(output), saved_arguments, checkpoints, datasets)
PY
mkdir -p "$PROFILE_OUTPUT_DIR/$component_id"
llima-deploy "$work/compiled" "$PROFILE_OUTPUT_DIR/$component_id/deployment"
for file in compile.sh compile.py config.py; do
  if [[ -f "$work/compiled/$file" ]]; then
    install -m 0755 "$work/compiled/$file" "$PROFILE_OUTPUT_DIR/$component_id/deployment/$file"
  fi
done
"$PYTHON" -m model_registry verify-artifact "$PROFILE_OUTPUT_DIR/$component_id" --write-manifest
printf '{"scope": "compile_recipe", "started_at": "%s", "finished_at": "%s"}\n' \
  "$started_at" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$PROFILE_OUTPUT_DIR/compile-timing.json"

identity=(--model-id "$MODEL_ID" --build-profile-id "$BUILD_PROFILE_ID"
  --compile-invocation-id "$COMPILE_INVOCATION_ID" --components "$component_id")
"$PYTHON" -m model_registry record-compile-outputs "$PROFILE_OUTPUT_DIR" "${identity[@]}" >/dev/null
"$PYTHON" -m model_registry validate-compile-outputs "$PROFILE_OUTPUT_DIR/compile-outputs.json" \
  --output-root "$PROFILE_OUTPUT_DIR" "${identity[@]}"
