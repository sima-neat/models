#!/usr/bin/env bash
# List this run's model builds that did not publish in the step summary, and fail when there is one.
#
# Usage: report_unpublished_builds.sh <selected-build-count>
#
# <selected-build-count> is how many builds the compile job starts. A build that did not publish is one whose
# Compile or Publish job failed or was cancelled, or one that never started. Needs GH_TOKEN with actions: read.
# Run in GitHub Actions, which sets GITHUB_REPOSITORY, GITHUB_RUN_ID, RUNNER_TEMP, and GITHUB_STEP_SUMMARY.

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "usage: $0 <selected-build-count>" >&2
  exit 2
fi
build_count="$1"

jobs="$RUNNER_TEMP/run-jobs.json"
failed="$RUNNER_TEMP/failed-model-jobs.json"
# GitHub answers HTTP 502 for 100 jobs per page on a run with about 100 jobs; 50 succeeds.
# filter=latest lists this attempt's jobs. Re-run failed jobs copies each job it does not rerun into the new
# attempt with its conclusion, so every build appears once, and an earlier attempt's failure is not listed.
for attempt in 1 2 3; do
  if gh api --paginate --slurp \
    "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs?per_page=50&filter=latest" > "$jobs"; then
    break
  fi
  if (( attempt == 3 )); then
    echo "::error::Could not list this run's jobs, so the builds that did not publish are unknown."
    exit 1
  fi
  sleep $(( attempt * 15 ))
done
# A build's own jobs end in / Compile or / Publish; its nested benchmark jobs report their own failures.
# Compile is never legitimately skipped; Publish skips when Compile fails or for non-LLiMa on-demand builds.
jq '[.[].jobs[] | select(
      ((.name | test(" / Compile$")) and .conclusion != "success") or
      ((.name | test(" / Publish$")) and .conclusion != "success" and .conclusion != "skipped")
    ) | {name, conclusion, html_url}]' "$jobs" > "$failed"
count="$(jq 'length' "$failed")"
# A compile batch that fails before its builds start lists no job, only a run annotation.
started="$(jq '[.[].jobs[] | select(.name | test(" / Compile$"))] | length' "$jobs")"
missing=$(( build_count - started ))
if (( count == 0 && missing <= 0 )); then
  echo "All selected model builds published." >> "$GITHUB_STEP_SUMMARY"
  exit 0
fi
{
  echo "## Partial model publication"
  echo
  if (( count > 0 )); then
    echo "Every other build published on its own. These jobs failed or were cancelled; their catalog entries stay pending:"
    jq -r '.[] | "- [\(.name)](\(.html_url)) — \(.conclusion)"' "$failed"
  fi
  if (( missing > 0 )); then
    echo "$missing build(s) never started; see the run's annotations."
  fi
} >> "$GITHUB_STEP_SUMMARY"
if (( count > 0 )); then
  echo "::error::$count model build job(s) did not publish."
fi
if (( missing > 0 )); then
  echo "::error::$missing build(s) never started; see the run's annotations."
fi
exit 1
