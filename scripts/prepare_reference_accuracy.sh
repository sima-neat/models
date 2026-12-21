#!/usr/bin/env bash
# Usage: prepare_reference_accuracy.sh (from the reference accuracy workflow)
set -euo pipefail

[[ "$MODEL_ID" =~ ^[a-z][a-z0-9_]*$ ]]
[[ "$MODE" =~ ^(datasets|validate|score)$ ]]
test -f "models/$MODEL_ID/scripts/baseline_accuracy.py"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m venv "$RUNNER_TEMP/registry"
registry_python="$RUNNER_TEMP/registry/bin/python"
"$registry_python" -m pip install . sima-cli==2.1.25
export PATH="$RUNNER_TEMP/registry/bin:$PATH"
sima-cli neat install --help
scripts/install_dataset_registry.sh "$registry_python" "$DATASET_REGISTRY_ENVIRONMENT"
