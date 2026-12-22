#!/usr/bin/env bash
# Usage: run_reference_accuracy.sh onnx|huggingface
# Run the model's host script with the verified datasets from the reference workflow.
set -euo pipefail

args=()
while IFS= read -r dataset; do
  args+=(--dataset "$dataset")
done < <(jq -r '.name + "=" + .directory' "$RUNNER_TEMP/pins.jsonl")
if [[ "$MODE" == validate ]]; then
  args+=(--validate-only)
fi

if [[ "$1" == onnx ]]; then
  args+=(--model-dir "$RUNNER_TEMP/onnx")
fi

script="models/$MODEL_ID/scripts/baseline_accuracy.py"
if [[ "$1" == onnx && "$MODE" == score ]]; then
  python "$script" "${args[@]}" --output reference --validate-only
fi
python "$script" "${args[@]}" --output reference
if [[ "$MODE" == score ]]; then
  test -s reference/reference.json
  test -s reference/reference-metrics.yaml
  {
    echo '~~~yaml'
    cat reference/reference-metrics.yaml
    echo '~~~'
  } >> "$GITHUB_STEP_SUMMARY"
fi
