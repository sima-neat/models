#!/usr/bin/env bash
# Measure a build profile's whole-model accuracy on the DevKit with the model's scripts/accuracy.py.
#
# Usage: run_model_accuracy.sh <model_dir> <build_profile> <compiled_dir> <output_dir>
#
# <compiled_dir> holds <model_id>/<build_profile>/compile-outputs.json and the MPKs it lists.
# unpack_benchmark_datasets.sh unpacks each declared dataset into DATASET_DIR, or reuses the folder an earlier step of
# the job unpacked there. The script takes them all in one run, with --limit for each dataset that sets samples in
# model.yaml.
# It writes model-report.json into <output_dir> with tools/model_report; check-report then holds it to model.yaml
# and records the board in environment.json, and check-accuracy-samples fails a run that scored fewer samples than
# a dataset holds while the dataset sets no samples in model.yaml.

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

# The script takes each dataset as <name>=<path>, named as in model.yaml. A dataset's samples in model.yaml cap the
# samples the script evaluates on it; a dataset without samples is evaluated whole.
mkdir -p "$OUTPUT_DIR"
datasets=()
samples=()
while IFS= read -r resolution; do
  name="$(json_field name <<< "$resolution")"
  datasets+=(--dataset "$name=$(json_field directory <<< "$resolution")")
  count="$("$REGISTRY_PYTHON" -c 'import json, sys; print(json.load(sys.stdin).get("samples", ""))' <<< "$resolution")"
  if [[ -n "$count" ]]; then samples+=("$name=$count"); fi
done <<< "$resolutions"

# runner is the Python that scores the model: "mole" for a deployment that generates text, "pyneat" for every other
# model. MoLE's reads its datasets offline, from the unpacked folders.
runner="$("$REGISTRY_PYTHON" -c '
import sys
from model_registry.benchmark_declarations import benchmark_runner
from model_registry.model import load_model
print(benchmark_runner(load_model(sys.argv[1])))
' "$MODEL_DIR")"
pythonpath="$REPOSITORY/tools"
resources=()
limit=()
if [[ "$runner" == mole ]]; then
  # genai_accuracy takes each dataset's cap as --limit <name>=<samples>.
  for cap in "${samples[@]}"; do limit+=(--limit "$cap"); done
  python="$LLIMA_MOLE_PYTHON"
  mkdir -p "$WORK_DIR"
  export TMPDIR="$WORK_DIR" HF_HOME="$WORK_DIR/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
else
  # A PyNeat accuracy.py takes one --limit for all its datasets, so the datasets that declare samples declare the
  # same one. A dataset without samples must hold no more, or the speech scripts' clamp, to be scored whole.
  counts="$(for cap in "${samples[@]}"; do echo "${cap##*=}"; done | sort -u)"
  if [[ -n "$counts" ]]; then
    if [[ "$(wc -l <<< "$counts")" -ne 1 ]]; then
      echo "error: $MODEL_ID: every accuracy dataset that declares samples must declare the same one" >&2
      exit 2
    fi
    limit=(--limit "$counts")
  fi
  python="$PYNEAT_PYTHON"
  # Supporting files travel with the compiled package and are verified before the model script reads them.
  runtime_dir="$("$REGISTRY_PYTHON" -m model_registry model-runtime-directory "$COMPILED_DIR" \
    --model "$MODEL_ID" --build-profile "$BUILD_PROFILE_ID")"
  if [[ -n "$runtime_dir" ]]; then resources+=(--resources "$runtime_dir"); fi
  # Accuracy packages go in a folder beside PyNeat's environment, never into it, so its numpy stays in place.
  site="$WORK_DIR/site-packages"
  pythonpath+=":$site"
  if [[ -f "$REQUIREMENTS" ]]; then
    "$python" -m pip install --quiet --disable-pip-version-check --no-deps --only-binary=:all: \
      --target "$site" -r "$REQUIREMENTS"
  fi
fi

PYTHONPATH="$pythonpath" PYTHONDONTWRITEBYTECODE=1 "$python" "$SCRIPT" "${build[@]}" \
  "${datasets[@]}" "${resources[@]}" "${limit[@]}" --output "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/accuracy.log"
"$REGISTRY_PYTHON" -m model_registry check-report "$OUTPUT_DIR" --repository "$REPOSITORY" \
  --stage accuracy --model "$MODEL_ID" --build-profile "$BUILD_PROFILE_ID"
"$REGISTRY_PYTHON" -m model_registry check-accuracy-samples "$OUTPUT_DIR" --repository "$REPOSITORY" \
  --model "$MODEL_ID"
