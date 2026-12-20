#!/usr/bin/env bash
# Usage: prepare_reference_graph.sh MODEL_DIR OUTPUT_DIR
# Reproduce the input to compile.py, whether the model converts a checkpoint or pins an ONNX file.
set -euo pipefail

if [[ -f "$1/scripts/convert.py" ]]; then
  exec scripts/run_model_conversion.sh "$1" default "$2"
fi

source_file=$("$RUNNER_TEMP/registry/bin/model-registry" fetch "$1" --json | jq -er .path)
mkdir -p "$2"
cp "$source_file" "$2/model.onnx"
