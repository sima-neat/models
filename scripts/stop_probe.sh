#!/usr/bin/env bash
# Usage: scripts/stop_probe.sh in the accuracy job after staging one W4A16 deployment and its datasets.
set -euo pipefail
[[ "$BUILD_PROFILE_ID" == w4a16 ]]
mkdir -p "$WORK_DIR"
scripts/unpack_benchmark_datasets.sh "_source/models/$MODEL_ID" w4a16 "$DATASET_DIR" > "$WORK_DIR/pins.jsonl"
listed="$("$REGISTRY_PYTHON" -m model_registry model-component-artifacts _compiled --repository _source \
  --model "$MODEL_ID" --build-profile w4a16)"
first="${listed%%$'\n'*}"
deployment="$(dirname "${first#*=}")/deployment"
test -d "$deployment/devkit"
export TMPDIR="$WORK_DIR" HF_HOME="$WORK_DIR/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$PWD/_source/tools" PYTHONDONTWRITEBYTECODE=1
"${LLIMA_MOLE_PYTHON:-/media/nvme/llima/mole-venv/bin/python}" -u scripts/stop_probe.py board "$deployment"
