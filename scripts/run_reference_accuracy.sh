#!/usr/bin/env bash
# Usage: run_reference_accuracy.sh (from the reference accuracy workflow)
set -euo pipefail

args=()
while IFS= read -r dataset; do
  args+=(--dataset "$dataset")
done < <(jq -r '.name + "=" + .directory' "$RUNNER_TEMP/pins.jsonl")
if [[ "$MODE" == validate ]]; then
  args+=(--validate-only)
fi
PYTHONPATH=tools python "models/$MODEL_ID/scripts/baseline_accuracy.py" "${args[@]}" --output reference
if [[ "$MODE" == score ]]; then
  test -s reference/reference.json
  test -s reference/reference-metrics.yaml
  {
    echo '~~~yaml'
    cat reference/reference-metrics.yaml
    echo '~~~'
  } >> "$GITHUB_STEP_SUMMARY"
fi
