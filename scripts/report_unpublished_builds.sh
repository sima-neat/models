#!/usr/bin/env bash
# List this run's unpublished model builds in the step summary, and fail if any failed or never started.
#
# Usage: report_unpublished_builds.sh <selected-build-count>
#
# Needs GH_TOKEN with actions: read. Run in GitHub Actions (GITHUB_REPOSITORY, GITHUB_RUN_ID,
# RUNNER_TEMP, and GITHUB_STEP_SUMMARY).

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "usage: $0 <selected-build-count>" >&2
  exit 2
fi
build_count="$1"

jobs="$RUNNER_TEMP/run-jobs.json"
# GitHub answers HTTP 502 for 100 jobs per page on a run with about 100 jobs, so request 50.
# filter=latest returns only this attempt's jobs (including jobs copied forward by Re-run failed jobs).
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

# Compile is never legitimately skipped. Publish skips when Compile fails or for non-LLiMa on-demand builds.
failed_lines="$(jq -r '.[].jobs[] | select(
      ((.name | test(" / Compile$")) and .conclusion != "success") or
      ((.name | test(" / Publish$")) and .conclusion != "success" and .conclusion != "skipped")
    ) | "- [\(.name)](\(.html_url)) — \(.conclusion)"' "$jobs")"
if [[ -n "$failed_lines" ]]; then
  count="$(wc -l <<< "$failed_lines" | tr -d ' ')"
else
  count=0
fi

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
    printf '%s\n' "$failed_lines"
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
