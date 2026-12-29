#!/usr/bin/env python3
"""Generate a self-contained HTML CI log report (< 4 MiB) for Vulcan Model Orchestrator runs.
Combines the branch's current Vulcan catalog and /resolve metadata with fresh compile and benchmark logs."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi
from model_registry import stage_plan
from model_registry.errors import ModelRegistryError
from model_registry.fingerprints import BENCHMARK_RUN_TYPES
from model_registry.registry_http import read_registry_json_authenticated

JsonObject = dict[str, Any]
ReadJson = Callable[[str], JsonObject]
ReadText = Callable[[str], str | None]

# NeatOps isolated viewer enforces a 4 MiB ceiling on standalone HTML reports.
MAX_REPORT_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_BYTES = 3_900_000
MAX_FETCH_LOG_BYTES = 256 * 1024
HEAD_RATIO = 0.35

ARTIFACT_PATTERNS = (
    ("compile", "compile-log-", "compile.log"),
    ("performance", "performance-", "performance.log"),
    ("accuracy", "accuracy-", "accuracy.log"),
)
JOB_NAME_RE = re.compile(
    r"(?:^| / )(?P<model>[a-z][a-z0-9]*(?:_[a-z0-9]+)*)"
    r"/(?P<invocation>[a-z][a-z0-9]*(?:_[a-z0-9]+)*)"
    r" \((?P<profile>[a-z][a-z0-9]*(?:_[a-z0-9]+)*)\) / (?P<tail>.+)$"
)


@dataclass
class StageEntry:
    stage: str
    fresh: bool = False
    status: str = "not_run"
    run_id: str | None = None
    ci_run_url: str | None = None
    job_url: str | None = None
    commit_sha: str | None = None
    log_ref: str | None = None
    log_name: str | None = None
    log_text: str | None = None
    test_status: str | None = None


@dataclass
class ProfileReport:
    model_id: str
    profile_id: str
    stages: dict[str, StageEntry] = field(default_factory=dict)

    @property
    def is_fresh(self) -> bool:
        return any(entry.fresh for entry in self.stages.values())

    @property
    def has_failure(self) -> bool:
        return any(entry.status in {"failed", "cancelled", "pending"} for entry in self.stages.values())


def read_registry_text(url: str, *, timeout: int = 15, max_bytes: int = MAX_FETCH_LOG_BYTES) -> str | None:
    """Fetch a plain-text log artifact from the registry, returning None when absent or unreadable."""
    context = ssl.create_default_context(cafile=certifi.where())
    request = urllib.request.Request(url, headers={"Accept": "text/plain, */*"})
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
            data = response.read(max_bytes + 1)
    except (urllib.error.URLError, OSError, TimeoutError):
        return None
    truncated = len(data) > max_bytes
    text = data[:max_bytes].decode("utf-8", errors="replace")
    if truncated:
        text += f"\n... [truncated after {max_bytes} bytes from registry] ...\n"
    return text


def _parse_artifact_identity(name: str, prefix: str) -> tuple[str, str, str, int] | None:
    if not name.startswith(prefix):
        return None
    parts = name.removeprefix(prefix).split("-")
    if len(parts) == 3 and all(parts):
        return parts[0], parts[1], parts[2], 1
    if len(parts) == 4 and all(parts[:3]) and parts[3].isdigit():
        return parts[0], parts[1], parts[2], int(parts[3])
    return None


def collect_local_artifacts(artifacts_dir: Path | None) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Scan downloaded GitHub Actions log artifacts indexed by (model_id, profile_id, stage).

    When multiple run attempts exist for the same invocation (from Re-run failed jobs), keep the latest attempt.
    """
    collected: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not artifacts_dir or not artifacts_dir.is_dir():
        return collected
    for entry in sorted(artifacts_dir.iterdir()):
        if not entry.is_dir():
            continue
        for stage, prefix, log_filename in ARTIFACT_PATTERNS:
            identity = _parse_artifact_identity(entry.name, prefix)
            if not identity:
                continue
            model_id, profile_id, invocation_id, attempt = identity
            log_file = entry / log_filename
            test_status_file = entry / "test-status.txt"
            log_text = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else None
            test_status = test_status_file.read_text(encoding="utf-8").strip() if test_status_file.is_file() else None
            key = (model_id, profile_id, stage)
            existing = collected.get(key)
            if existing is None:
                collected[key] = {
                    "invocations": {invocation_id: (attempt, log_text)},
                    "test_status": test_status,
                    "log_name": log_filename,
                }
            else:
                prior = existing["invocations"].get(invocation_id)
                if prior is None or attempt >= prior[0]:
                    existing["invocations"][invocation_id] = (attempt, log_text)
                if test_status and not existing["test_status"]:
                    existing["test_status"] = test_status
            break
    for item in collected.values():
        item["invocations"] = [
            (invocation_id, text) for invocation_id, (_, text) in sorted(item["invocations"].items())
        ]
    return collected


def _join_invocation_logs(invocations: list[tuple[str, str | None]]) -> str | None:
    present = [(invocation_id, text) for invocation_id, text in invocations if text is not None]
    if not present:
        return None
    if len(present) == 1:
        return present[0][1]
    sections = [f"=== invocation: {invocation_id} ===\n{text}" for invocation_id, text in present]
    return "\n\n".join(sections)


def parse_jobs_json(jobs_json: Path | None) -> dict[tuple[str, str, str], dict[str, str]]:
    """Extract per-(model_id, profile_id, stage) job conclusions and URLs from GitHub Actions jobs JSON."""
    if not jobs_json or not jobs_json.is_file():
        return {}
    raw = json.loads(jobs_json.read_text(encoding="utf-8"))
    pages = raw if isinstance(raw, list) else [raw]
    jobs = [job for page in pages if isinstance(page, dict) for job in page.get("jobs", []) if isinstance(job, dict)]
    summary: dict[tuple[str, str, str], dict[str, str]] = {}
    for job in jobs:
        name = str(job.get("name", ""))
        match = JOB_NAME_RE.search(name)
        if not match:
            continue
        model_id = match.group("model")
        profile_id = match.group("profile")
        tail = match.group("tail")
        conclusion = str(job.get("conclusion") or job.get("status") or "unknown")
        html_url = str(job.get("html_url") or "")
        if tail in {"Compile", "Publish"}:
            key = (model_id, profile_id, "compile")
            prior = summary.get(key)
            # Keep a failure over a success or skip when combining Compile and Publish jobs.
            if prior is None or conclusion in {"failure", "cancelled", "timed_out"}:
                if tail == "Publish" and conclusion == "skipped" and prior is not None:
                    continue
                summary[key] = {"conclusion": conclusion, "html_url": html_url}
        elif tail.endswith("Benchmark on DevKit") or tail.endswith("Check model tests and clean up"):
            for stage in ("performance", "accuracy"):
                key = (model_id, profile_id, stage)
                prior = summary.get(key)
                if prior is None or conclusion in {"failure", "cancelled", "timed_out"}:
                    summary[key] = {"conclusion": conclusion, "html_url": html_url}
    return summary


def _status_from_conclusion(conclusion: str) -> str:
    if conclusion == "success":
        return "passed"
    if conclusion in {"failure", "timed_out"}:
        return "failed"
    if conclusion == "cancelled":
        return "cancelled"
    if conclusion == "skipped":
        return "skipped"
    return conclusion


def _is_current_run_url(ci_run_url: str | None, run_url: str | None, run_id: str | None) -> bool:
    if not ci_run_url:
        return False
    normalized = ci_run_url.rstrip("/")
    if run_url and normalized == run_url.rstrip("/"):
        return True
    if run_id and normalized.endswith(f"/actions/runs/{run_id}"):
        return True
    return False


def _resolve_cached(
    cache: dict[tuple[str, str], JsonObject | None],
    read_json: ReadJson,
    api_url: str,
    run_type: str,
    fingerprint: str,
) -> JsonObject | None:
    key = (run_type, fingerprint)
    if key not in cache:
        try:
            cache[key] = stage_plan.resolve_stage_run(read_json, api_url, run_type, fingerprint)
        except ModelRegistryError:
            cache[key] = None
    return cache[key]


def build_report_data(
    *,
    branch: str,
    run_id: str,
    run_url: str,
    api_url: str | None,
    artifacts_dir: Path | None,
    jobs_json: Path | None,
    read_json: ReadJson = read_registry_json_authenticated,
    read_text: ReadText = read_registry_text,
) -> tuple[list[ProfileReport], list[str]]:
    """Combine catalog/resolve metadata with fresh local logs and job statuses."""
    notes: list[str] = []
    local_artifacts = collect_local_artifacts(artifacts_dir)
    job_statuses = parse_jobs_json(jobs_json)

    catalog_doc: JsonObject | None = None
    api = api_url.rstrip("/") if api_url else ""
    if api and branch:
        try:
            _, catalog_doc = stage_plan.read_current_catalog(read_json, api, branch)
            if catalog_doc is None:
                notes.append(f"No published catalog found for branch '{branch}'.")
        except ModelRegistryError as exc:
            notes.append(f"Could not read branch catalog from registry: {exc}")
    elif not api:
        notes.append("Registry read API URL was not configured; showing fresh run artifacts only.")

    catalog_profiles = stage_plan.catalog_profiles(catalog_doc) if catalog_doc else {}
    pending = stage_plan.pending_fingerprints(catalog_doc) if catalog_doc else {}
    resolve_cache: dict[tuple[str, str], JsonObject | None] = {}

    all_keys = sorted(
        set(catalog_profiles)
        | set(pending)
        | {(model_id, profile_id) for model_id, profile_id, _ in local_artifacts}
        | {(model_id, profile_id) for model_id, profile_id, _ in job_statuses}
    )

    reports: list[ProfileReport] = []
    for model_id, profile_id in all_keys:
        profile_report = ProfileReport(model_id=model_id, profile_id=profile_id)
        catalog_entry = catalog_profiles.get((model_id, profile_id), {})
        is_pending = (model_id, profile_id) in pending

        # Compile stage
        compile_entry = StageEntry(stage="compile", log_name="compile.log")
        builds = catalog_entry.get("builds", [])
        if builds:
            first_build = builds[0]
            compile_entry.run_id = first_build.get("run_id")
            fp = first_build.get("compile_fingerprint")
            resolved = _resolve_cached(resolve_cache, read_json, api, "model_compile", fp) if (api and fp) else None
            if resolved:
                compile_entry.run_id = resolved.get("id") or compile_entry.run_id
                compile_entry.ci_run_url = resolved.get("ci_run_url")
                compile_entry.commit_sha = resolved.get("commit_sha")
                status = str(resolved.get("status") or "unknown")
                compile_entry.status = "passed" if status == "completed" else status
            else:
                compile_entry.status = "passed"
        if is_pending:
            compile_entry.status = "pending"

        compile_artifact = local_artifacts.get((model_id, profile_id, "compile"))
        compile_job = job_statuses.get((model_id, profile_id, "compile"))
        if compile_artifact or compile_job or _is_current_run_url(compile_entry.ci_run_url, run_url, run_id):
            compile_entry.fresh = True
        if compile_job:
            compile_entry.job_url = compile_job.get("html_url") or None
            compile_entry.status = _status_from_conclusion(compile_job["conclusion"])
        if compile_artifact:
            compile_entry.log_text = _join_invocation_logs(compile_artifact["invocations"])
            if compile_entry.status == "not_run":
                compile_entry.status = "failed" if is_pending else "passed"
        if compile_entry.fresh or compile_entry.run_id or is_pending:
            profile_report.stages["compile"] = compile_entry

        # Benchmark stages (performance, accuracy)
        bench_fps = catalog_entry.get("benchmark_fingerprints") or {}
        for stage in ("performance", "accuracy"):
            stage_entry = StageEntry(stage=stage, log_name=f"{stage}.log")
            fp = bench_fps.get(stage)
            resolved = (
                _resolve_cached(resolve_cache, read_json, api, BENCHMARK_RUN_TYPES[stage], fp) if (api and fp) else None
            )
            if resolved:
                stage_entry.run_id = resolved.get("id")
                stage_entry.ci_run_url = resolved.get("ci_run_url")
                stage_entry.commit_sha = resolved.get("commit_sha")
                stage_entry.status = "passed" if resolved.get("status") == "completed" else str(resolved.get("status"))
                if stage_entry.run_id and api:
                    stage_entry.log_ref = f"{api}/v1/runs/{stage_entry.run_id}/artifacts/{stage}-log/content"

            local_bench = local_artifacts.get((model_id, profile_id, stage))
            bench_job = job_statuses.get((model_id, profile_id, stage))
            is_this_run = _is_current_run_url(stage_entry.ci_run_url, run_url, run_id)
            if local_bench or is_this_run:
                stage_entry.fresh = True
            elif bench_job and fp and not resolved:
                stage_entry.fresh = True
            if bench_job and stage_entry.fresh:
                stage_entry.job_url = bench_job.get("html_url") or None
                if not resolved:
                    stage_entry.status = _status_from_conclusion(bench_job["conclusion"])
            if local_bench:
                stage_entry.log_text = _join_invocation_logs(local_bench["invocations"])
                stage_entry.test_status = local_bench.get("test_status")
                if stage_entry.test_status == "failed":
                    stage_entry.status = "failed"
                elif not resolved and stage_entry.status == "not_run":
                    stage_entry.status = "failed" if not stage_entry.test_status else stage_entry.test_status
            elif stage_entry.fresh and stage_entry.log_ref:
                # Passing benchmarks delete their GitHub artifact in `check`, so inline the published registry log.
                stage_entry.log_text = read_text(stage_entry.log_ref)

            if stage_entry.fresh or stage_entry.run_id or fp:
                if stage_entry.status == "not_run" and fp:
                    stage_entry.status = "pending"
                profile_report.stages[stage] = stage_entry

        reports.append(profile_report)

    return reports, notes


def truncate_log(text: str, max_chars: int) -> str:
    """Keep head and tail of a log within max_chars so failure tracebacks stay visible."""
    if max_chars <= 0:
        return "[inline log omitted to stay within the 4 MiB report budget]"
    if len(text) <= max_chars:
        return text
    marker_reserve = 96
    usable = max(max_chars - marker_reserve, 0)
    head_len = int(usable * HEAD_RATIO)
    tail_len = usable - head_len
    omitted = len(text) - head_len - tail_len
    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{head}\n\n... [truncated {omitted:,} characters; see full log in CI or registry] ...\n\n{tail}"


def _badge(status: str) -> str:
    css = {
        "passed": "ok",
        "failed": "fail",
        "cancelled": "warn",
        "pending": "warn",
        "skipped": "muted",
    }.get(status, "muted")
    return f'<span class="badge {css}">{html.escape(status)}</span>'


def _render_link(url: str | None, label: str) -> str:
    if not url:
        return '<span class="muted">-</span>'
    return f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noreferrer">{html.escape(label)}</a>'


def _render_html_document(
    *,
    branch: str,
    sha: str,
    run_id: str,
    run_url: str,
    generated_at: str,
    reports: list[ProfileReport],
    notes: list[str],
    pass_log_chars: int,
    fail_log_chars: int,
) -> str:
    fresh_reports = sorted(
        (report for report in reports if report.is_fresh),
        key=lambda item: (not item.has_failure, item.model_id, item.profile_id),
    )
    reused_reports = sorted(
        (report for report in reports if not report.is_fresh),
        key=lambda item: (item.model_id, item.profile_id),
    )
    failed_count = sum(1 for report in reports if report.has_failure)
    passed_count = len(reports) - failed_count

    notes_html = ""
    if notes:
        items = "".join(f"<li>{html.escape(note)}</li>" for note in notes)
        notes_html = f'<div class="notice"><strong>Notes</strong><ul>{items}</ul></div>'

    fresh_cards: list[str] = []
    for report in fresh_reports:
        stage_blocks: list[str] = []
        for stage in ("compile", "performance", "accuracy"):
            entry = report.stages.get(stage)
            if not entry:
                continue
            origin = "fresh" if entry.fresh else "reused"
            meta_parts = [f"status: {_badge(entry.status)}", f"origin: <code>{origin}</code>"]
            if entry.run_id:
                meta_parts.append(f"run_id: <code>{html.escape(entry.run_id)}</code>")
            if entry.job_url:
                meta_parts.append(_render_link(entry.job_url, "GitHub job"))
            elif entry.ci_run_url:
                meta_parts.append(_render_link(entry.ci_run_url, "CI run"))
            if entry.log_ref:
                meta_parts.append(_render_link(entry.log_ref, f"{stage}-log"))
            meta_line = " &middot; ".join(meta_parts)

            if entry.log_text is not None:
                budget = fail_log_chars if entry.status in {"failed", "cancelled", "pending"} else pass_log_chars
                snippet = truncate_log(entry.log_text, budget)
                open_attr = " open" if entry.status in {"failed", "cancelled", "pending"} else ""
                log_html = (
                    f"<details{open_attr}><summary>{html.escape(entry.log_name or f'{stage}.log')} "
                    f"({len(entry.log_text):,} chars)</summary>"
                    f"<pre>{html.escape(snippet)}</pre></details>"
                )
            else:
                log_html = '<div class="muted">No inline log captured for this stage.</div>'

            stage_blocks.append(
                f'<div class="stage"><h4>{html.escape(stage)}</h4><div class="meta">{meta_line}</div>{log_html}</div>'
            )

        state = "failed" if report.has_failure else "passed"
        fresh_cards.append(
            f'<section class="card" data-origin="fresh" data-state="{state}" '
            f'data-search="{html.escape(f"{report.model_id} {report.profile_id}".lower(), quote=True)}">'
            f"<h3>{html.escape(report.model_id)} / <code>{html.escape(report.profile_id)}</code> "
            f"{_badge(state)}</h3>"
            f"{''.join(stage_blocks)}</section>"
        )

    reused_rows: list[str] = []
    for report in reused_reports:
        cells = [
            f"<td><strong>{html.escape(report.model_id)}</strong></td>",
            f"<td><code>{html.escape(report.profile_id)}</code></td>",
        ]
        for stage in ("compile", "performance", "accuracy"):
            entry = report.stages.get(stage)
            if not entry:
                cells.append('<td class="muted">-</td>')
                continue
            parts = [_badge(entry.status)]
            if entry.run_id:
                parts.append(f"<code>{html.escape(entry.run_id[:12])}</code>")
            if entry.commit_sha:
                parts.append(f"<code>{html.escape(entry.commit_sha[:7])}</code>")
            if entry.ci_run_url:
                parts.append(_render_link(entry.ci_run_url, "CI run"))
            if entry.log_ref:
                parts.append(_render_link(entry.log_ref, f"{stage}-log"))
            cells.append(f"<td>{' '.join(parts)}</td>")
        state = "failed" if report.has_failure else "passed"
        reused_rows.append(
            f'<tr data-origin="reused" data-state="{state}" '
            f'data-search="{html.escape(f"{report.model_id} {report.profile_id}".lower(), quote=True)}">'
            f"{''.join(cells)}</tr>"
        )

    fresh_section = (
        "".join(fresh_cards)
        if fresh_cards
        else '<p class="muted">No builds or benchmarks ran freshly in this orchestrator run.</p>'
    )
    reused_section = (
        "<table><thead><tr><th>Model</th><th>Profile</th><th>Compile</th><th>Performance</th>"
        f"<th>Accuracy</th></tr></thead><tbody>{''.join(reused_rows)}</tbody></table>"
        if reused_rows
        else '<p class="muted">No reused builds from earlier commits.</p>'
    )

    run_link = _render_link(run_url, f"Run {run_id or 'link'}") if run_url else html.escape(run_id or "-")
    short_sha = html.escape(sha[:12] if sha else "-")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Models CI Report &mdash; {html.escape(branch or "unknown")}</title>
<style>
  :root {{ --bg: #0f1419; --panel: #171f26; --border: #2a3642; --text: #e6edf3; --muted: #8b949e;
           --ok: #238636; --fail: #da3633; --warn: #9e6a03; --link: #58a6ff; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 24px; font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          background: var(--bg); color: var(--text); }}
  a {{ color: var(--link); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  header {{ border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }}
  h1 {{ margin: 0 0 8px; font-size: 20px; }}
  h2 {{ margin: 24px 0 12px; font-size: 16px; }}
  h3 {{ margin: 0 0 10px; font-size: 15px; }}
  h4 {{ margin: 0 0 4px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 14px 0; }}
  .stat {{ background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 8px 14px; }}
  .stat strong {{ display: block; font-size: 18px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }}
  .controls input {{ background: var(--panel); color: var(--text); border: 1px solid var(--border);
                     border-radius: 6px; padding: 6px 10px; min-width: 240px; }}
  .controls button {{ background: var(--panel); color: var(--text); border: 1px solid var(--border);
                      border-radius: 6px; padding: 6px 12px; cursor: pointer; }}
  .controls button.active {{ border-color: var(--link); color: var(--link); }}
  .notice {{ background: #1e242c; border-left: 3px solid var(--warn); padding: 10px 14px; margin: 12px 0; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px;
           margin-bottom: 12px; }}
  .stage {{ border-top: 1px solid var(--border); padding-top: 10px; margin-top: 10px; }}
  .meta {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
  .badge {{ display: inline-block; padding: 1px 7px; border-radius: 10px; font-size: 11px; font-weight: 600; }}
  .badge.ok {{ background: var(--ok); color: #fff; }}
  .badge.fail {{ background: var(--fail); color: #fff; }}
  .badge.warn {{ background: var(--warn); color: #fff; }}
  .badge.muted {{ background: #30363d; color: var(--muted); }}
  .muted {{ color: var(--muted); }}
  details summary {{ cursor: pointer; font-size: 12px; color: var(--link); margin-bottom: 6px; }}
  pre {{ margin: 0; padding: 10px; background: #0a0e12; border: 1px solid var(--border); border-radius: 6px;
         overflow-x: auto; white-space: pre-wrap; word-break: break-word; font-size: 12px; max-height: 420px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); font-size: 13px; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<header>
  <h1>Models CI Log Report</h1>
  <div class="meta">
    Branch: <code>{html.escape(branch or "-")}</code> &middot;
    Commit: <code>{short_sha}</code> &middot;
    Workflow: {run_link} &middot;
    Generated: <code>{html.escape(generated_at)}</code>
  </div>
  <div class="stats">
    <div class="stat"><strong>{len(reports)}</strong>Total profiles</div>
    <div class="stat"><strong>{len(fresh_reports)}</strong>Fresh in this run</div>
    <div class="stat"><strong>{len(reused_reports)}</strong>Reused / cached</div>
    <div class="stat"><strong>{passed_count}</strong>Passed</div>
    <div class="stat"><strong>{failed_count}</strong>Failed / pending</div>
  </div>
  {notes_html}
</header>
<div class="controls">
  <input id="search" type="search" placeholder="Filter by model or profile..." aria-label="Filter models">
  <button type="button" class="active" data-filter="all">All</button>
  <button type="button" data-filter="fresh">Fresh</button>
  <button type="button" data-filter="reused">Reused</button>
  <button type="button" data-filter="failed">Failed</button>
</div>
<h2>Fresh in this run ({len(fresh_reports)})</h2>
{fresh_section}
<h2>Reused / cached from earlier commits ({len(reused_reports)})</h2>
{reused_section}
<script>
(() => {{
  const search = document.getElementById("search");
  const buttons = Array.from(document.querySelectorAll(".controls button"));
  const items = Array.from(document.querySelectorAll("[data-search]"));
  let active = "all";
  function apply() {{
    const q = (search.value || "").trim().toLowerCase();
    for (const el of items) {{
      const origin = el.getAttribute("data-origin");
      const state = el.getAttribute("data-state");
      const text = el.getAttribute("data-search") || "";
      const matchFilter = active === "all" || (active === "failed" ? state === "failed" : origin === active);
      const matchQuery = !q || text.includes(q);
      el.classList.toggle("hidden", !(matchFilter && matchQuery));
    }}
  }}
  buttons.forEach((btn) => btn.addEventListener("click", () => {{
    active = btn.getAttribute("data-filter") || "all";
    buttons.forEach((other) => other.classList.toggle("active", other === btn));
    apply();
  }}));
  search.addEventListener("input", apply);
}})();
</script>
</body>
</html>
"""


def render_report(
    *,
    branch: str,
    sha: str,
    run_id: str,
    run_url: str,
    reports: list[ProfileReport],
    notes: list[str],
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> str:
    """Render the self-contained HTML report, shrinking inline log budgets until it fits max_bytes."""
    if max_bytes <= 0 or max_bytes > MAX_REPORT_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {MAX_REPORT_BYTES}, got {max_bytes}")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    inline_logs = [
        entry for report in reports if report.is_fresh for entry in report.stages.values() if entry.log_text is not None
    ]
    log_count = max(len(inline_logs), 1)
    # Reserve space for HTML chrome and catalog table before sizing individual inline logs.
    usable_for_logs = max(max_bytes - 200_000, 32_000)
    pass_limit = min(64_000, usable_for_logs // log_count)
    fail_limit = min(128_000, pass_limit * 2)

    while True:
        document = _render_html_document(
            branch=branch,
            sha=sha,
            run_id=run_id,
            run_url=run_url,
            generated_at=generated_at,
            reports=reports,
            notes=notes,
            pass_log_chars=pass_limit,
            fail_log_chars=fail_limit,
        )
        if len(document.encode("utf-8")) <= max_bytes:
            return document
        if pass_limit == 0 and fail_limit == 0:
            raise ValueError(
                f"Rendered report ({len(document.encode('utf-8'))} bytes) exceeds max_bytes ({max_bytes}) "
                "even with inline logs omitted"
            )
        pass_limit = pass_limit // 2
        fail_limit = fail_limit // 2
        if pass_limit < 256:
            pass_limit = 0
        if fail_limit < 256:
            fail_limit = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_run_url = ""
    if os.environ.get("GITHUB_SERVER_URL") and os.environ.get("GITHUB_REPOSITORY") and os.environ.get("GITHUB_RUN_ID"):
        default_run_url = (
            f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
            f"/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Path to write the self-contained HTML report.")
    parser.add_argument("--branch", default=os.environ.get("GITHUB_REF_NAME", ""), help="Branch name.")
    parser.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""), help="Commit SHA.")
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""), help="GitHub Actions run ID.")
    parser.add_argument("--run-url", default=default_run_url, help="GitHub Actions run URL.")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("REGISTRY_READ_API_URL") or os.environ.get("REGISTRY_API_URL") or "",
        help="Public Vulcan registry read API URL.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Directory holding downloaded compile-log-*, performance-*, and accuracy-* artifacts.",
    )
    parser.add_argument(
        "--jobs-json",
        type=Path,
        default=None,
        help="Optional GitHub Actions run jobs JSON for per-job conclusions and links.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help=f"Maximum HTML output size in bytes (default {DEFAULT_MAX_BYTES}, hard cap {MAX_REPORT_BYTES}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    reports, notes = build_report_data(
        branch=args.branch,
        run_id=args.run_id,
        run_url=args.run_url,
        api_url=args.api_url or None,
        artifacts_dir=args.artifacts_dir,
        jobs_json=args.jobs_json,
    )
    document = render_report(
        branch=args.branch,
        sha=args.sha,
        run_id=args.run_id,
        run_url=args.run_url,
        reports=reports,
        notes=notes,
        max_bytes=args.max_bytes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8")
    size = args.output.stat().st_size
    print(f"Wrote CI report to {args.output} ({size:,} bytes, {len(reports)} profile(s)).")


if __name__ == "__main__":
    main()
