"""Plan and summarize the throwaway closed-loop accuracy run of the compiled policies in models.json.

Usage:
    python3 closed_loop_eval/runs.py plan <models> <limit>
        Print the GitHub outputs `matrix` (one entry per selected model) and `limit`. <models> is "all" or a
        comma-separated list of model IDs from models.json; <limit> is "all" or a whole number of episodes.
    python3 closed_loop_eval/runs.py summary <matrix json> <limit> <gpu artifacts> <devkit artifacts>
        Print one Markdown table: per model, the episodes scored, the success rate, the DevKit reference, the
        DevKit's answer time, how busy the DevKit was, and what went wrong. Each artifact folder holds one
        folder per downloaded artifact, named as the link names it.

Python 3 standard library only, so that it runs on a GitHub-hosted runner without an installation.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MATRIX_FIELDS = ("model", "profile", "name", "host", "catalog_branch", "catalog_revision",
                 "deployment_manifest_sha256")


def load_table() -> dict[str, Any]:
    return json.loads((HERE / "models.json").read_text(encoding="utf-8"))


def plan(models: str, limit: str) -> list[str]:
    """The GitHub output lines for the selected models and episode limit.

    Raises:
        SystemExit: a model is not in models.json, or the limit is not "all" or a positive whole number.
    """
    table = load_table()
    known = [entry["model"] for entry in table["models"]]
    requested = known if models.strip() in ("", "all") else [item.strip() for item in models.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(known))
    if unknown:
        raise SystemExit(f"unknown models: {', '.join(unknown)}; choose from {', '.join(known)}")
    limit = limit.strip()
    if limit in ("", "all"):
        limit = ""
    elif not re.fullmatch(r"[1-9][0-9]{0,3}", limit):
        raise SystemExit(f"limit must be 'all' or a whole number of episodes from 1 to 9999, not {limit!r}")
    matrix = []
    for entry in table["models"]:
        if entry["model"] in requested:
            host = table["hosts"][entry["host"]]
            matrix.append({**{field: entry[field] for field in MATRIX_FIELDS}, "image": host["image"]})
    return [f"matrix={json.dumps(matrix, separators=(',', ':'))}", f"limit={limit}"]


def latest(folder: Path, prefix: str) -> Path | None:
    """The downloaded artifact `<prefix><attempt>` of the highest attempt, or None."""
    attempts = [(int(path.name[len(prefix):]), path) for path in folder.glob(f"{prefix}*")
                if path.is_dir() and path.name[len(prefix):].isdigit()]
    return max(attempts)[1] if attempts else None


def read_json(path: Path | None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path else None
    except (OSError, ValueError):
        return None


def row(entry: dict[str, Any], reference: str, gpu_root: Path, devkit_root: Path) -> list[str]:
    """One table row for a model from its GPU and DevKit artifacts."""
    gpu = latest(gpu_root, f"devkit-link-{entry['name']}-result-")
    devkit = latest(devkit_root, f"devkit-link-{entry['name']}-devkit-")
    summary = read_json(gpu / "summary.json") if gpu else None
    report = read_json(gpu / "devkit" / "model-report.json") if gpu else None
    setup = read_json(devkit / "devkit-setup.json") if devkit else None
    problems = []
    if gpu is None:
        problems.append("no GPU artifact")
    if summary is None and gpu is not None:
        problems.append("no summary.json")
    if report is None and gpu is not None:
        problems.append("no DevKit report")
    episodes = success = answer = busy = "-"
    if summary:
        episodes = f"{summary.get('recorded', 0)} of {summary.get('episodes', 0)}"
        if summary.get("errored"):
            problems.append(f"{summary['errored']} episodes errored")
        if summary.get("failure"):
            problems.append(str(summary["failure"]))
        devkit_ms = summary.get("devkit_ms") or {}
        if devkit_ms:
            answer = f"{devkit_ms.get('p50', 0):.0f} ms (p90 {devkit_ms.get('p90', 0):.0f})"
        per_request = summary.get("per_request") or []
        wall_s = summary.get("wall_s") or 0
        if per_request and wall_s:
            busy = f"{sum(item.get('devkit_ms', 0) for item in per_request) / (wall_s * 1e3):.0%}"
    if report:
        for result in report.get("datasets", {}).values():
            successes = result.get("details", {}).get("successes")
            rate = result.get("metrics", {}).get("libero_success_rate")
            if rate is not None:
                success = f"{successes} of {result.get('evaluated_samples')} ({rate:.1%})"
    core = (setup or {}).get("core", {}).get("pyneat", "-")
    return [entry["model"], episodes, success, reference, answer, busy, core, "; ".join(problems) or "none"]


def summary(matrix_json: str, limit: str, gpu_root: str, devkit_root: str) -> str:
    references = {entry["model"]: entry["reference"] for entry in load_table()["models"]}
    header = ["Model", "Episodes", "Succeeded", "DevKit reference (all episodes)", "DevKit answer (p50)",
              "DevKit busy", "PyNeat", "Errors"]
    rows = [row(entry, references[entry["model"]], Path(gpu_root), Path(devkit_root))
            for entry in json.loads(matrix_json)]
    lines = [f"Closed-loop accuracy, {'all episodes' if not limit else f'seeded sample of {limit} episodes'}", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "plan":
        print("\n".join(plan(argv[1], argv[2])))
        return 0
    if len(argv) == 5 and argv[0] == "summary":
        print(summary(*argv[1:]), end="")
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
