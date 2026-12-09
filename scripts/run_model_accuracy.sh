#!/usr/bin/env bash
# Measure a build profile's whole-model accuracy on the DevKit with the model's scripts/accuracy.py.
#
# Usage: run_model_accuracy.sh <model_dir> <build_profile> <compiled_dir> <output_dir>
#
# <compiled_dir> holds <model_id>/<build_profile>/compile-outputs.json and the MPKs it lists.
# unpack_benchmark_datasets.sh unpacks each declared dataset into DATASET_DIR, or reuses the folder an earlier step of
# the job unpacked there. The script takes them all in one run, with --limit when model.yaml sets accuracy.samples.
# It writes model-report.json into <output_dir> with tools/model_report; check-report then holds it to model.yaml
# and records the board in environment.json.

set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 <model_dir> <build_profile> <compiled_dir> <output_dir>" >&2
  exit 2
fi
MODEL_DIR="$(cd "$1" && pwd)"
BUILD_PROFILE_ID="$2"
COMPILED_DIR="$3"
OUTPUT_DIR="$4"
REGISTRY_PYTHON="${REGISTRY_PYTHON:-python3}"
PYNEAT_PYTHON="${PYNEAT_PYTHON:-$HOME/pyneat/bin/python}"
LLIMA_MOLE_PYTHON="${LLIMA_MOLE_PYTHON:-${SIMA_MOLE_VENV_PATH:-/media/nvme/llima/mole-venv}/bin/python}"
# Scratch space for accuracy wheels; removed on exit. NVMe keeps it off the root filesystem.
WORK_DIR="${WORK_DIR:-/media/nvme/neat-tests/model-accuracy-${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-1}}"
# The unpacked datasets, inside WORK_DIR unless the caller shares them between steps.
DATASET_DIR="${DATASET_DIR:-$WORK_DIR/datasets}"

SCRIPT="$MODEL_DIR/scripts/accuracy.py"
REQUIREMENTS="$MODEL_DIR/scripts/requirements-accuracy.txt"
REPOSITORY="$(cd "$MODEL_DIR/../.." && pwd)"
MODEL_ID="$(basename "$MODEL_DIR")"

# Print one field of the JSON on stdin; the DevKit has no jq.
json_field() {
  "$REGISTRY_PYTHON" -c 'import json, sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"
}

trap 'rm -rf "$WORK_DIR"' EXIT
# One JSON line per dataset with its directory; none when the profile measures no accuracy.
resolutions="$("$(dirname "${BASH_SOURCE[0]}")/unpack_benchmark_datasets.sh" "$MODEL_DIR" "$BUILD_PROFILE_ID" \
  "$DATASET_DIR")"
if [[ -z "$resolutions" ]]; then
  echo "$MODEL_ID declares no DevKit accuracy for $BUILD_PROFILE_ID."
  exit 0
fi

# The script takes each MPK as <component>=<path>, or the deployment folder of a model that is packaged as one.
listed="$("$REGISTRY_PYTHON" -m model_registry model-component-artifacts "$COMPILED_DIR" \
  --repository "$REPOSITORY" --model "$MODEL_ID" --build-profile "$BUILD_PROFILE_ID")"
first="${listed%%$'\n'*}"
deployment="$(dirname "${first#*=}")/deployment"
build=()
if [[ -d "$deployment" ]]; then
  build=(--deployment "$deployment")
else
  while IFS= read -r input; do build+=(--mpk "$input"); done <<< "$listed"
fi

# Supporting files travel with the compiled package and are verified before the model script reads them.
resources=()
runtime_dir="$("$REGISTRY_PYTHON" -m model_registry model-runtime-directory "$COMPILED_DIR" \
  --model "$MODEL_ID" --build-profile "$BUILD_PROFILE_ID")"
if [[ -n "$runtime_dir" ]]; then resources+=(--resources "$runtime_dir"); fi

# The script takes each dataset as <name>=<path>, named as in model.yaml.
mkdir -p "$OUTPUT_DIR"
datasets=()
while IFS= read -r resolution; do
  datasets+=(--dataset "$(json_field name <<< "$resolution")=$(json_field directory <<< "$resolution")")
done <<< "$resolutions"

# accuracy.samples in model.yaml caps the samples the script evaluates; unset, it evaluates every sample.
samples="$("$REGISTRY_PYTHON" -c 'import json, sys; print(json.loads(sys.argv[1]).get("samples", ""))' \
  "${resolutions%%$'\n'*}")"
limit=()
if [[ -n "$samples" ]]; then
  limit=(--limit "$samples")
fi

# MoLE's Python scores a deployment that generates text, offline, from the unpacked datasets; PyNeat's scores
# every other model.
runner="$("$REGISTRY_PYTHON" -c '
import sys
from model_registry.benchmark_declarations import benchmark_runner
from model_registry.model import load_model
print(benchmark_runner(load_model(sys.argv[1])))
' "$MODEL_DIR")"
if [[ "$runner" == mole ]]; then
  mkdir -p "$WORK_DIR"
  TMPDIR="$WORK_DIR" HF_HOME="$WORK_DIR/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    PYTHONPATH="$REPOSITORY/tools" PYTHONDONTWRITEBYTECODE=1 "$LLIMA_MOLE_PYTHON" "$SCRIPT" "${build[@]}" \
    "${datasets[@]}" "${limit[@]}" --output "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/accuracy.log"
else
  # Accuracy packages go in a folder beside PyNeat's environment, never into it, so its numpy stays in place.
  site="$WORK_DIR/site-packages"
  if [[ -f "$REQUIREMENTS" ]]; then
    "$PYNEAT_PYTHON" -m pip install --quiet --disable-pip-version-check --no-deps --only-binary=:all: \
      --target "$site" -r "$REQUIREMENTS"
  fi
  PYTHONPATH="$REPOSITORY/tools:$site" PYTHONDONTWRITEBYTECODE=1 "$PYNEAT_PYTHON" "$SCRIPT" "${build[@]}" \
    "${datasets[@]}" "${resources[@]}" "${limit[@]}" --output "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/accuracy.log"
fi
"$REGISTRY_PYTHON" -m model_registry check-report "$OUTPUT_DIR" --repository "$REPOSITORY" \
  --stage accuracy --model "$MODEL_ID" --build-profile "$BUILD_PROFILE_ID"
