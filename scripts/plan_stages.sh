#!/usr/bin/env bash
# Plan the run's compilations and benchmarks against the registry, and write the plan as the orchestrator plan job's
# outputs and summary.
#
# Usage: plan_stages.sh <compile-matrix-file>
#
# Writes the compile matrix to <compile-matrix-file>, which the plan job uploads as the artifact it names in the
# compile_matrix_artifact output. Needs REGISTRY_READ_API_URL, COMPILER_IDENTITY, BASE_BRANCHES, and MANUAL_BUILD,
# and reads the dispatch's REQUESTED_MODELS, REQUESTED_PROFILES, REQUESTED_COMPONENTS, and FORCE_REBUILD_ALL when
# set. plan-stages reads VULCAN_ARTIFACT_REGISTRY_API_URL and MODEL_REGISTRY_IAM_READ_API_URL itself. Run from
# the repository root in GitHub Actions, which sets GITHUB_REF_NAME, GITHUB_RUN_ATTEMPT, RUNNER_TEMP, GITHUB_OUTPUT,
# and GITHUB_STEP_SUMMARY.

set -euo pipefail

if [[ $# -ne 1 || -z "$1" ]]; then
  echo "usage: $0 <compile-matrix-file>" >&2
  exit 2
fi
compile_matrix_file="$1"
: "${REGISTRY_READ_API_URL:?VULCAN_ARTIFACT_REGISTRY_PUBLIC_READ_URL is required}"

scope_args=()
[[ -z "${REQUESTED_MODELS:-}" ]] || scope_args+=(--models "$REQUESTED_MODELS")
[[ -z "${REQUESTED_PROFILES:-}" ]] || scope_args+=(--profiles "$REQUESTED_PROFILES")
[[ -z "${REQUESTED_COMPONENTS:-}" ]] || scope_args+=(--components "$REQUESTED_COMPONENTS")
[[ "${FORCE_REBUILD_ALL:-false}" != "true" ]] || scope_args+=(--force-rebuild-all)
# Only a manual run that names its models builds the on-demand ones among them.
if [[ "$MANUAL_BUILD" == "true" && -n "${REQUESTED_MODELS:-}" ]]; then
  scope_args+=(--include-on-demand)
fi

plan_file="$RUNNER_TEMP/plan.json"
model-registry plan-stages --repository . \
  --read-api-url "$REGISTRY_READ_API_URL" \
  --compiler-version "$COMPILER_IDENTITY" \
  --branch "$GITHUB_REF_NAME" --base-branches "$BASE_BRANCHES" \
  "${scope_args[@]}" > "$plan_file"
echo "compile_matrix_artifact=compile-matrix-$GITHUB_RUN_ATTEMPT" >> "$GITHUB_OUTPUT"
model-registry plan-outputs --plan "$plan_file" --compile-matrix "$compile_matrix_file" \
  --outputs "$GITHUB_OUTPUT" --summary "$GITHUB_STEP_SUMMARY"
