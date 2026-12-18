#!/usr/bin/env bash
# Authorize the runner class of every planned compile invocation against the environment's Vulcan specification,
# and write the authorized matrix in batches as the orchestrator authorize-runner-classes job's outputs.
#
# Usage: authorize_compile_runners.sh <compile-matrix-file>
#
# Needs VULCAN_CONFIG_S3_URI and AWS credentials that can read it. Run in GitHub Actions, which sets
# GITHUB_REPOSITORY, RUNNER_TEMP, GITHUB_OUTPUT, and GITHUB_STEP_SUMMARY.

set -euo pipefail

if [[ $# -ne 1 || -z "$1" ]]; then
  echo "usage: $0 <compile-matrix-file>" >&2
  exit 2
fi
matrix_file="$1"
: "${VULCAN_CONFIG_S3_URI:?VULCAN_CONFIG_S3_URI is required}"

spec_file="$RUNNER_TEMP/vulcan-environment.json"
authorized_file="$RUNNER_TEMP/authorized-matrix.json"
aws s3 cp "$VULCAN_CONFIG_S3_URI" "$spec_file" --only-show-errors
model-registry authorize-runner-matrix \
  --matrix "$matrix_file" \
  --vulcan-spec "$spec_file" \
  --repository-name "$GITHUB_REPOSITORY" > "$authorized_file"
model-registry authorization-outputs --matrix "$authorized_file" \
  --outputs "$GITHUB_OUTPUT" --summary "$GITHUB_STEP_SUMMARY"
