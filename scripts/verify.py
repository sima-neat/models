#!/usr/bin/env python3
"""Check and capture the Model Browser pages a change affects, then hold their review to the acceptance bar.

agents/skills/models-verify/SKILL.md gives the steps. Nothing here compiles, benchmarks, or writes to a registry.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from model_registry.benchmark_declarations import benchmarked_profiles, dataset_names  # noqa: E402
from model_registry.model import load_models  # noqa: E402
from model_report import METRICS  # noqa: E402

AUDIENCES = ("customer", "developer")
# The criteria of agents/references/verification.md step 4, which defines each one.
CRITERIA = ("names", "values", "meaning", "layout", "design", "audience")
# One model for each kind of model page, captured when a change can reach every page.
REPRESENTATIVE_MODELS = (
    "resnet_50",  # one component, one dataset
    "rf_detr_nano",  # two components
    "nemotron_3_5_asr_streaming_0_6b_320ms",  # several datasets that report different metrics
    "qwen3_5_0_8b",  # generated text and images
    "superpoint",  # a license that forbids the download
)
REPRESENTATIVE_COMPARE_TASKS = ("object_detection", "text_generation")
# Paths no page reads. A path that is in neither this list nor affected_pages counts as reaching every page.
NOT_SHOWN = re.compile(
    r"(agents|skills|tests|packaging|config|\.github|\.claude|\.agents|tools/model_inputs|tools/model_utils)/"
    r"|scripts/|website/scripts/(smoke-portal|capture-portal|portal-checks)\.mjs$"
    r"|models/[^/]+/(scripts|tests|deps|assets)/|artifact-browser/[A-Z]+\.md$"
    r"|(AGENTS|CLAUDE|README)\.md$|conftest\.py$|\.gitignore$|representative-models\.yaml$|website/README\.md$"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    browser = commands.add_parser("browser", help="check and capture the affected pages")
    selection = browser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--base", help="target branch or commit to compare the working tree with")
    selection.add_argument("--model", action="append", help="check this model's pages instead; repeat for more")
    browser.add_argument("--plan", action="store_true", help="print the affected pages as JSON and stop")
    browser.add_argument("--output", type=Path, help="new directory for the evidence (default: a temporary one)")
    review = commands.add_parser("review", help="fail unless the recorded review meets every criterion")
    review.add_argument("evidence", type=Path, help="the directory the browser command printed")
    args = parser.parse_args()

    if args.command == "review":
        return check_review(args.evidence)

    plan = plan_models(args.model) if args.model else plan_change(args.base)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return 0
    return capture(plan, args.output)


def plan_models(model_ids: list[str]) -> dict[str, Any]:
    """Every build profile page of the named models."""
    models = load_models(ROOT)
    unknown = sorted(set(model_ids) - models.keys())
    if unknown:
        raise SystemExit(f"models/ declares no model {', '.join(unknown)}")
    names = dataset_names(ROOT)
    pages = [page for model_id in model_ids for page in model_pages(models[model_id], names, "named with --model")]
    return {"base": None, "pages": choose_captures(pages), "removals": []}


def plan_change(base: str) -> dict[str, Any]:
    """The pages the working tree changes since it split from base, and the names and baselines it removes."""
    merge_base = git("merge-base", base, "HEAD").strip()
    changed = changed_paths(merge_base)
    models = load_models(ROOT)
    pages = affected_pages(changed, models, dataset_names(ROOT), lambda name: base_consumers(merge_base, name))
    return {"base": merge_base, "pages": choose_captures(pages), "removals": removed_baselines(merge_base, changed)}


def changed_paths(merge_base: str) -> list[str]:
    """Committed, staged, unstaged, and untracked paths. A rename counts as both of its paths."""
    tracked = git("diff", "--name-only", "--no-renames", "-z", merge_base)
    untracked = git("ls-files", "--others", "--exclude-standard", "-z")
    return sorted({path for path in (tracked + untracked).split("\0") if path})


def affected_pages(
    changed: Iterable[str], models: dict[str, dict], names: dict[str, str], consumers_at_base
) -> list[dict[str, Any]]:
    """Each page a changed path reaches, with the reason. A path nobody mapped reaches every page."""
    pages: dict[str, dict[str, Any]] = {}

    def add(new_pages: Iterable[dict[str, Any]]) -> None:
        for page in new_pages:
            known = pages.setdefault(page["url"], page)
            known["reasons"] = list(dict.fromkeys([*known["reasons"], *page["reasons"]]))
            known["own_content"] |= page["own_content"]

    for path in changed:
        folder, _, rest = path.partition("/")
        if folder == "models" and re.fullmatch(r"[^/]+/(model\.yaml|README\.md|hero\.\w+)", rest):
            model_id = rest.split("/")[0]
            if model_id in models:
                add(model_pages(models[model_id], names, path, own_content=True))
                add([catalog_page(path, models[model_id])])
            else:
                add([catalog_page(f"{path} (model removed)")])
        elif folder == "datasets" and path.endswith(".yaml"):
            dataset_id = Path(path).stem
            current = {model_id for model_id, model in models.items() if dataset_id in evaluated_datasets(model)}
            for model_id in sorted(current):
                add(model_pages(models[model_id], names, path))
            for model_id in sorted(consumers_at_base(dataset_id) - current):
                reason = f"{path} (no longer evaluated by {model_id})"
                add(model_pages(models[model_id], names, reason) if model_id in models else [catalog_page(reason)])
            for task in sorted({task for model_id in current for task in models[model_id]["tasks"]}):
                add([compare_page(task, path)])
        elif folder == "docs":
            exists = path.endswith(".md") and (ROOT / path).is_file()
            add([docs_page(path if exists else "docs/README.md")])
        elif not NOT_SHOWN.match(path):
            add([catalog_page(path)])
            add(compare_page(task, path) for task in REPRESENTATIVE_COMPARE_TASKS)
            for model_id in REPRESENTATIVE_MODELS:
                if model_id in models:
                    add(model_pages(models[model_id], names, path)[:1])
    return list(pages.values())


def page(url: str, ready: str, reason: str, **fields: Any) -> dict[str, Any]:
    slug = re.sub(r"[^a-z0-9]+", "-", url.lower()).strip("-") or "catalog"
    return {"url": url, "slug": slug, "ready": ready, "reasons": [reason], "own_content": False, "shape": url, **fields}


def catalog_page(reason: str, model: dict | None = None) -> dict[str, Any]:
    if model is None:
        return page("/", ".model-card", reason)
    query = urlencode({"q": model["display_name"]}, quote_via=quote)
    return page(f"/?{query}", f'[data-model-card="{model["id"]}"]', reason)


def compare_page(task: str, reason: str) -> dict[str, Any]:
    # The task control renders before the measurements do, and "Add model" after them.
    return page(f"/?view=compare&compare_task={task}", "[data-compare-add]", reason)


def docs_page(path: str) -> dict[str, Any]:
    stem = Path(path).stem
    # The developer view alone links the guides, and both builds hold the same pages.
    return page(f"/docs/{'' if stem == 'README' else f'{stem}/'}", "article h1", path, audiences=["developer"])


def model_pages(model: dict, names: dict[str, str], reason: str, own_content: bool = False) -> list[dict[str, Any]]:
    """The model's page for each build profile, with the accuracy table model.yaml promises there."""
    pages = []
    for profile in model["build_profiles"]:
        query = urlencode({"model": model["id"], "variant": profile["id"]})
        accuracy = expected_accuracy(model, profile["id"], names)
        # Pages with the same datasets and metrics differ in numbers alone, so one capture shows them all.
        shape = json.dumps([model["tasks"], accuracy and [accuracy["measured"], sorted(accuracy["datasets"])]])
        pages.append(
            page(
                f"/?{query}",
                ".detail-title",
                reason,
                title=model["display_name"],
                accuracy=accuracy,
                own_content=own_content,
                model=model["id"],
                shape=shape,
            )
        )
    return pages


def evaluated_datasets(model: dict) -> set[str]:
    return {dataset["id"] for dataset in model.get("accuracy", {}).get("datasets", {}).values()}


def expected_accuracy(model: dict, profile_id: str, names: dict[str, str]) -> dict[str, Any] | None:
    """What the accuracy table must show: each dataset's row label and required metrics, and each baseline score."""
    if profile_id not in benchmarked_profiles(model, "accuracy"):
        return None
    datasets = model["accuracy"]["datasets"]
    labels = [names[dataset["id"]] for dataset in datasets.values()]
    rows = {}
    for key, dataset in datasets.items():
        label = names[dataset["id"]]
        baselines = {
            metric
            for entry in model.get("reference_metrics", [])
            if entry.get("origin") == "baseline" and entry["dataset"]["id"] == dataset["id"]
            for metric in entry["metrics"]
        }
        rows[key] = {
            "label": label if labels.count(label) == 1 else key,
            "required": [metric_heading(metric) for metric in dataset["required_metrics"]],
            "baselines": sorted(metric_heading(metric) for metric in baselines),
        }
    metrics = {metric_heading(name): metric_unit(name) for name, m in METRICS.items() if m["stage"] == "accuracy"}
    # The preview publishes no benchmark for an on-demand deployment folder, so its page has no accuracy table.
    folder = any(component["interface"]["format"] == "huggingface" for component in model["components"])
    return {"measured": not (folder and model.get("build-on-demand")), "datasets": rows, "units": metrics}


def metric_heading(name: str) -> str:
    return f"{METRICS[name]['label']} {'↓' if METRICS[name]['direction'] == 'lower' else '↑'}"


def metric_unit(name: str) -> str:
    metric = METRICS[name]
    default = "%" if metric["unit"] == "ratio" else metric["unit"]
    return metric.get("display", {}).get("unit", default)


def choose_captures(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the pages a reviewer must see. Every page is checked, but pages of one shape share one capture."""
    captured: dict[Any, str] = {}
    for entry in pages:
        key = (entry["shape"], entry.get("model") if entry["own_content"] else None)
        entry["same_as"] = captured.get(key)
        captured.setdefault(key, entry["url"])
    return pages


def base_consumers(merge_base: str, dataset_id: str) -> set[str]:
    """The models whose model.yaml named the dataset at the merge base."""
    pattern = rf"id: *{re.escape(dataset_id)}([,}} ]|$)"
    command = ["git", "grep", "-lE", pattern, merge_base, "--", "models/*/model.yaml"]
    found = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if found.returncode > 1:  # 1 means no match
        raise SystemExit(found.stderr.strip())
    return {line.split(":", 1)[1].split("/")[1] for line in found.stdout.splitlines()}


def removed_baselines(merge_base: str, changed: list[str]) -> list[str]:
    """Measured baselines the change deletes. The page then loses a difference without looking broken."""
    import yaml

    removals = []
    for path in changed:
        if not re.fullmatch(r"models/[^/]+/model\.yaml", path) or not (ROOT / path).is_file():
            continue
        before = subprocess.run(["git", "show", f"{merge_base}:{path}"], cwd=ROOT, capture_output=True, text=True)
        if before.returncode:
            continue  # a new model
        current = baseline_scores(yaml.safe_load((ROOT / path).read_text(encoding="utf-8")))
        lost = sorted(baseline_scores(yaml.safe_load(before.stdout)) - current)
        removals += [f"{path}: baseline {metric} on {dataset}" for dataset, metric in lost]
    return removals


def baseline_scores(document: dict) -> set[tuple[str, str]]:
    # fp32_baseline is the earlier name of the baseline origin.
    return {
        (entry["dataset"]["id"], metric)
        for entry in document.get("reference_metrics") or []
        if entry.get("origin") in ("baseline", "fp32_baseline")
        for metric in entry["metrics"]
    }


def capture(plan: dict[str, Any], output: Path | None) -> int:
    """Build the portal for each audience, check every page, and leave the captures to review."""
    if not plan["pages"]:
        print("No page changes: no changed path reaches the Model Browser or the guides.")
        return 0
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="models-verify-"))
    elif output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} already holds files; name a new directory so runs stay separate")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for entry in plan["pages"]:
        print(f"{'check  ' if entry['same_as'] else 'capture'} {entry['url']}  ({', '.join(entry['reasons'])})")

    evidence = {**plan, "revision": git("rev-parse", "HEAD").strip(), "tree": working_tree(), "results": []}
    completed = True
    # The developer build runs last, so website/portal-build ends as the default audience.
    for audience in AUDIENCES:
        pages = [entry for entry in plan["pages"] if audience in entry.get("audiences", AUDIENCES)]
        if not pages:
            continue
        request, results = output / f"{audience}-pages.json", output / f"{audience}-results.json"
        request.write_text(json.dumps(pages), encoding="utf-8")
        environment = {**os.environ, "MODEL_BROWSER_UI_MODE": audience, "PYTHON": sys.executable}
        with (output / f"{audience}.log").open("w", encoding="utf-8") as log:
            for command in (
                ["npm", "run", "build:portal"],
                ["node", "scripts/capture-portal.mjs", str(request), str(output), str(results)],
            ):
                status = subprocess.run(command, cwd=ROOT / "website", env=environment, stdout=log, stderr=log)
                if status.returncode:
                    completed = False
                    print(f"FAIL {audience}: {' '.join(command[:3])} stopped; read {log.name}")
                    break
        if results.is_file():
            evidence["results"] += json.loads(results.read_text(encoding="utf-8"))

    expected = sum(len(entry.get("audiences", AUDIENCES)) for entry in plan["pages"])
    evidence["complete"] = completed and len(evidence["results"]) == expected
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    (output / "review.json").write_text(json.dumps(blank_review(plan["removals"]), indent=2), encoding="utf-8")
    return report(evidence, output)


def report(evidence: dict[str, Any], output: Path) -> int:
    failed = [result for result in evidence["results"] if result["problems"]]
    for result in failed:
        print(f"FAIL {result['audience']} {result['url']}")
        for problem in result["problems"]:
            print(f"     {problem}")
    for note in sorted({f"{r['url']}: {note}" for r in evidence["results"] for note in r["notes"]}):
        print(f"NOTE {note}")
    for removal in evidence["removals"]:
        print(f"REMOVED {removal}")
    images = sum(len(result["captures"]) for result in evidence["results"])
    print(f"{len(evidence['results'])} page checks, {len(failed)} failed, {images} captures in {output}")
    if failed or not evidence["complete"]:
        return 1
    print(f"Automated checks passed. The visual review is pending: fill in {output / 'review.json'}")
    return 0


def blank_review(removals: list[str]) -> dict[str, Any]:
    return {
        "criteria": {name: {"result": "not verified", "observation": ""} for name in CRITERIA},
        "removals": {removal: "" for removal in removals},
    }


def check_review(evidence_dir: Path) -> int:
    evidence = json.loads((evidence_dir / "evidence.json").read_text(encoding="utf-8"))
    review = json.loads((evidence_dir / "review.json").read_text(encoding="utf-8"))
    problems = review_problems(evidence, review)
    if stale := stale_paths(evidence["tree"]):
        problems.append(f"the captures predate a change to {', '.join(stale)}; run the browser command again")
    for problem in problems:
        print(f"FAIL {problem}")
    if not problems:
        print("The review meets every criterion.")
    return 1 if problems else 0


def review_problems(evidence: dict[str, Any], review: dict[str, Any]) -> list[str]:
    """Why the review does not meet the bar. Only a pass, or a reasoned "not applicable", meets a criterion."""
    problems = []
    if not evidence["complete"] or any(result["problems"] for result in evidence["results"]):
        problems.append("the automated checks did not pass")
    seen: dict[str, str] = {}
    for name in CRITERIA:
        entry = review.get("criteria", {}).get(name, {})
        result, observation = entry.get("result", "not verified"), str(entry.get("observation", "")).strip()
        if result not in ("pass", "not applicable"):
            problems.append(f"{name}: {result}")
        elif not observation:
            problems.append(f"{name}: {result} without what you saw")
        elif observation in seen:
            problems.append(f"{name}: repeats the observation of {seen[observation]}")
        seen.setdefault(observation, name)
    for removal in evidence["removals"]:
        if not str(review.get("removals", {}).get(removal, "")).strip():
            problems.append(f"no reason for removing {removal}")
    return problems


def stale_paths(tree: str) -> list[str]:
    """Paths a page reads that differ from the captured tree."""
    changed = git("diff", "--name-only", "--no-renames", "-z", tree, working_tree()).split("\0")
    return [path for path in changed if path and not NOT_SHOWN.match(path)]


def working_tree() -> str:
    """The Git tree of the files as they are now, so committing them unchanged keeps the evidence valid."""
    with tempfile.TemporaryDirectory() as directory:
        environment = {**os.environ, "GIT_INDEX_FILE": str(Path(directory) / "index")}
        git("read-tree", "HEAD", env=environment)
        git("add", "--all", env=environment)
        return git("write-tree", env=environment).strip()


def git(*args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"git {args[0]} failed: {result.stderr.strip()}")
    return result.stdout


if __name__ == "__main__":
    sys.exit(main())
