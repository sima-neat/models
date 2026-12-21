#!/usr/bin/env bash
# Usage: prepare_reference_accuracy.sh (from the reference workflow with MODEL_ID and MODE set)
# Select the same dataset pins as the DevKit before requesting read access.
set -euo pipefail

[[ "$MODEL_ID" =~ ^[a-z][a-z0-9_]*$ ]]
[[ "$MODE" =~ ^(datasets|validate|score)$ ]]
test -f "models/$MODEL_ID/scripts/baseline_accuracy.py"
if [[ "$MODE" != datasets ]]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv
fi

python -m venv "$RUNNER_TEMP/registry"
export PATH="$RUNNER_TEMP/registry/bin:$PATH"
python -m pip install . sima-cli==2.1.25
scripts/install_dataset_registry.sh "$RUNNER_TEMP/registry/bin/python" "$DATASET_REGISTRY_ENVIRONMENT"

python - "$MODEL_ID" >> "$GITHUB_OUTPUT" <<'PY'
import sys
from model_registry.benchmark_declarations import benchmarked_profiles
from model_registry.model import load_and_validate_model

model = load_and_validate_model("models/" + sys.argv[1])
profiles = benchmarked_profiles(model, "accuracy")
source = model["components"][0]["interface"]["format"]
if not profiles or source not in ("onnx", "huggingface"):
    raise SystemExit("Expected an ONNX or Hugging Face model with an accuracy dataset")
print(f"profile={profiles[0]}")
print(f"source={source}")
PY
