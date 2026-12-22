"""scripts/verify.py: which pages a change reaches, what each page must show, and what a review must hold."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify", ROOT / "scripts" / "verify.py")
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)

NAMES = {"fleurs": "FLEURS English", "fleurs-ja-jp": "FLEURS Japanese", "coco-2017": "COCO 2017"}


def speech_model(model_id: str, *dataset_ids: str, **fields) -> dict:
    return {
        "id": model_id,
        "display_name": model_id.title(),
        "model_type": "audio",
        "tasks": ["automatic_speech_recognition"],
        "components": [{"interface": {"format": "onnx"}}],
        "build_profiles": [{"id": "w8a16"}, {"id": "w16a16"}],
        "performance": {},
        "accuracy": {
            "datasets": {f"{name}-test": {"id": name, "required_metrics": ["cer"]} for name in dataset_ids},
        },
        **fields,
    }


def affected(changed: list[str], models: dict[str, dict], consumers=frozenset(), tasks=frozenset()) -> list[dict]:
    """The pages, when the base had these consumers of a changed dataset and these tasks of a changed model."""
    return verify.affected_pages(changed, models, NAMES, lambda _: set(consumers), lambda _: set(tasks))


def urls(changed: list[str], models: dict[str, dict], **at_base) -> dict[str, list[str]]:
    pages = affected(changed, models, **at_base)
    return {page["url"]: page["reasons"] for page in pages}


MODELS = {
    "whisper": speech_model("whisper", "fleurs", "fleurs-ja-jp"),
    "wav2vec": speech_model("wav2vec", "fleurs"),
}


def test_a_dataset_edit_reaches_every_profile_of_the_models_that_evaluate_it() -> None:
    assert set(urls(["datasets/fleurs-ja-jp.yaml"], MODELS)) == {
        "/?model=whisper&variant=w8a16",
        "/?model=whisper&variant=w16a16",
    }


def vision_model(model_id: str, task: str) -> dict:
    return speech_model(model_id, "coco-2017", model_type="vision", tasks=[task])


def test_compare_is_planned_only_for_a_task_it_offers() -> None:
    models = {**MODELS, "resnet": vision_model("resnet", "image_classification")}
    models["qwen"] = speech_model("qwen", "fleurs", model_type="llm", tasks=["text_generation"])
    unmeasured = {**vision_model("sam", "video_object_segmentation"), "performance": None}

    assert verify.comparable_tasks({**models, "sam": unmeasured}) == {"image_classification", "text_generation"}
    assert "/?view=compare&compare_task=image_classification" in urls(["datasets/coco-2017.yaml"], models)


def test_the_rules_copied_from_the_browser_match_it() -> None:
    compare = (ROOT / "artifact-browser/compare-view.js").read_text(encoding="utf-8")
    preview = (ROOT / "artifact-browser/preview.py").read_text(encoding="utf-8")

    assert f"const GENERATIVE_TASKS = {json.dumps(verify.GENERATIVE_TASKS)};" in compare
    assert 'model.model_type === "vision"' in compare
    assert f"_UNBENCHMARKED = {verify.UNBENCHMARKED_IN_PREVIEW}".replace("'", '"') in preview


def test_a_build_the_preview_never_measured_expects_no_accuracy_table() -> None:
    model = vision_model("yolo26n", "object_detection")

    assert not verify.expected_accuracy(model, "w16a16", NAMES)["measured"]
    assert verify.expected_accuracy(model, "w8a16", NAMES)["measured"]


def test_a_model_that_stopped_evaluating_a_dataset_is_still_inspected() -> None:
    pages = urls(["datasets/fleurs-ja-jp.yaml"], MODELS, consumers={"whisper", "wav2vec", "removed"})

    assert "no longer evaluated by wav2vec" in pages["/?model=wav2vec&variant=w8a16"][0]
    assert "no longer evaluated by removed" in pages["/"][0]


def test_a_model_edit_reaches_compare_for_the_tasks_it_has_and_the_tasks_it_left() -> None:
    compare = "/?view=compare&compare_task="
    models = {**MODELS, "resnet": vision_model("resnet", "image_classification")}

    assert f"{compare}image_classification" in urls(["models/resnet/model.yaml"], models)
    moved = urls(["models/whisper/model.yaml"], models, tasks={"image_classification", "task_nobody_has"})
    assert f"{compare}image_classification" in moved
    assert f"{compare}task_nobody_has" not in moved
    assert f"{compare}image_classification" in urls(
        ["models/removed/model.yaml"], models, tasks={"image_classification"}
    )
    assert not any(compare in url for url in urls(["models/whisper/README.md"], models))


def test_a_file_a_guide_shows_reaches_that_guide() -> None:
    assert set(urls(["docs/assets/illustration-guide/palette.svg"], MODELS)) == {"/docs/illustration-guide/"}
    assert "/docs/illustration-guide/" in urls(["models/rf_detr_nano/hero.png"], MODELS)


@pytest.mark.parametrize(
    "path",
    ["agents/rules.md", "tests/test_docs.py", "models/whisper/scripts/compile.py", "models/whisper/tests/tests.yaml"],
)
def test_a_path_no_page_reads_reaches_no_page(path: str) -> None:
    assert urls([path], MODELS) == {}


@pytest.mark.parametrize(
    "path", ["artifact-browser/styles.css", "tools/model_report/metrics.json", "new-folder/file.txt"]
)
def test_shared_and_unknown_paths_reach_every_kind_of_page(path: str) -> None:
    models = {name: speech_model(name, "fleurs") for name in verify.REPRESENTATIVE_MODELS}
    pages = urls([path], models)

    assert "/" in pages
    assert sum(url.startswith("/?model=") for url in pages) == len(verify.REPRESENTATIVE_MODELS)
    assert sum("view=compare" in url for url in pages) == len(verify.REPRESENTATIVE_COMPARE_TASKS)


@pytest.mark.parametrize(
    ("path", "reaches_guides"),
    [
        ("website/src/css/custom.css", True),
        ("website/docusaurus.config.ts", True),
        ("new-folder/file.txt", True),
        ("artifact-browser/brand.css", True),
        ("artifact-browser/styles.css", False),
    ],
)
def test_only_files_the_guides_load_reach_the_representative_guides(path: str, reaches_guides: bool) -> None:
    guides = {url for url in urls([path], MODELS) if url.startswith("/docs/")}

    expected = {"/docs/", "/docs/metadata-schema/", "/docs/illustration-guide/"}
    assert guides == (expected if reaches_guides else set())


def test_the_browser_files_the_guides_import_are_listed() -> None:
    sources = [path for path in (ROOT / "website/src").rglob("*") if path.suffix in (".css", ".js", ".ts", ".tsx")]
    imports = [
        name
        for source in sources
        for name in re.findall(r"(?:from|@import) '[./]*(artifact-browser/[^']+)'", source.read_text(encoding="utf-8"))
    ]
    assert set(imports) == verify.GUIDE_BROWSER_FILES


def test_the_representative_guides_exist() -> None:
    assert [guide for guide in verify.REPRESENTATIVE_GUIDES if not (ROOT / guide).is_file()] == []


def test_the_representative_models_exist() -> None:
    assert [
        name for name in verify.REPRESENTATIVE_MODELS if not (ROOT / "models" / name / "model.yaml").is_file()
    ] == []


def test_pages_with_the_same_rows_share_one_capture_unless_their_own_content_changed() -> None:
    dataset_edit = affected(["datasets/fleurs.yaml"], MODELS)
    readme_edits = affected(["models/whisper/README.md", "models/wav2vec/README.md"], MODELS)

    def captured(pages):
        return [page["url"] for page in verify.choose_captures(pages) if page.get("model") and not page["same_as"]]

    assert captured(dataset_edit) == ["/?model=wav2vec&variant=w8a16", "/?model=whisper&variant=w8a16"]
    assert captured(readme_edits) == ["/?model=whisper&variant=w8a16", "/?model=wav2vec&variant=w8a16"]


def test_the_expected_table_names_its_rows_metrics_and_measured_baselines() -> None:
    references = [
        {"origin": "baseline", "dataset": {"id": "fleurs-ja-jp"}, "metrics": {"cer": 0.12}},
        {"origin": "published", "dataset": {"id": "fleurs"}, "metrics": {"cer": 0.04}},
    ]
    model = speech_model("whisper", "fleurs", "fleurs-ja-jp", reference_metrics=references)
    accuracy = verify.expected_accuracy(model, "w8a16", NAMES)

    assert accuracy["measured"]
    assert accuracy["datasets"] == {
        "fleurs-test": {"label": "FLEURS English", "required": ["CER ↓"], "baselines": []},
        "fleurs-ja-jp-test": {"label": "FLEURS Japanese", "required": ["CER ↓"], "baselines": ["CER ↓"]},
    }
    assert accuracy["units"]["CER ↓"] == "%"
    assert accuracy["units"]["EPE ↓"] == "px"


def test_removing_a_measured_baseline_is_noticed_but_renaming_its_origin_is_not() -> None:
    entry = {"dataset": {"id": "fleurs"}, "metrics": {"cer": 0.04}}
    old = {"reference_metrics": [{"origin": "fp32_baseline", **entry}]}

    assert verify.baseline_scores(old) == verify.baseline_scores(
        {"reference_metrics": [{"origin": "baseline", **entry}]}
    )
    assert verify.baseline_scores(old) - verify.baseline_scores({}) == {("fleurs", "cer")}


def evidence(**fields) -> dict:
    return {"base": "abc", "complete": True, "results": [], "removals": [], **fields}


def accepted_review() -> dict:
    criteria = {name: {"result": "pass", "observation": f"what {name} showed"} for name in verify.CRITERIA}
    return {"criteria": criteria, "removals": {}}


def test_a_review_with_an_observation_for_every_criterion_is_accepted() -> None:
    assert verify.review_problems(evidence(), accepted_review()) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"result": "fail"}, "names: fail"),
        ({"result": "mostly pass"}, "names: mostly pass"),
        ({"result": "not verified"}, "names: not verified"),
        ({"observation": " "}, "names: pass without what you saw"),
        ({"result": "not applicable", "observation": ""}, "names: not applicable without what you saw"),
        ({"observation": "what values showed"}, "values: repeats the observation of names"),
    ],
)
def test_nothing_short_of_the_bar_is_accepted(change: dict, problem: str) -> None:
    review = accepted_review()
    review["criteria"]["names"].update(change)

    assert verify.review_problems(evidence(), review) == [problem]


OVERFLOW = {"audience": "customer", "url": "/", "problems": ["the page is 87px wider than the screen"]}
OVERFLOW_CHECK = "customer /: the page is 87px wider than the screen"


def test_a_blank_review_an_unfinished_run_and_an_unexplained_removal_are_rejected() -> None:
    with_removal = evidence(removals=["models/whisper/model.yaml: baseline cer on fleurs"])

    blank = verify.review_problems(with_removal, verify.blank_review(with_removal))
    assert len(blank) == len(verify.CRITERIA) + 1
    assert verify.review_problems(evidence(complete=False), accepted_review()) == [
        "the automated checks did not finish"
    ]


def test_a_fault_is_accepted_only_with_what_the_target_branch_showed() -> None:
    failed = evidence(results=[OVERFLOW])
    review = {**verify.blank_review(failed), "criteria": accepted_review()["criteria"]}
    review["criteria"]["names"]["result"] = "fail"
    assert verify.review_problems(failed, review) == [OVERFLOW_CHECK, "names: fail"]

    review["criteria"]["names"]["on_target"] = "the same raw ID"
    review["failed_checks_on_target"][OVERFLOW_CHECK] = "the same overflow"
    assert verify.review_problems(failed, review) == []
    assert verify.faults_on_target(review) == [
        "names: what names showed Seen on the target: the same raw ID",
        f"{OVERFLOW_CHECK}. Seen on the target: the same overflow",
    ]


def test_a_review_cannot_skip_the_change_or_a_criterion_every_page_has() -> None:
    review = accepted_review()
    review["criteria"]["layout"]["result"] = "not applicable"

    problems = verify.review_problems(evidence(base=None), review)
    assert ["--model" in problems[0], problems[1:]] == [True, ["layout: applies to every page"]]


def test_evidence_cannot_be_kept_inside_the_repository(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(verify, "ROOT", tmp_path)

    with pytest.raises(SystemExit, match="inside the repository"):
        verify.capture({"pages": [verify.catalog_page("styles.css")], "removals": []}, tmp_path / "evidence")
    assert not (tmp_path / "evidence").exists()


def test_a_page_edited_after_the_captures_makes_the_review_stale(tmp_path: Path, monkeypatch, capsys) -> None:
    repository, output = tmp_path / "repository", tmp_path / "evidence"
    (repository / "datasets").mkdir(parents=True)
    output.mkdir()
    dataset, note = repository / "datasets" / "fleurs.yaml", repository / "AGENTS.md"
    dataset.write_text("name: FLEURS\n")
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(["git", *identity, "commit", "-q", "--allow-empty", "-m", "base"], cwd=repository, check=True)
    monkeypatch.setattr(verify, "ROOT", repository)
    captured = evidence(pages=[], tree=verify.working_tree())
    review = {**verify.blank_review(captured), **accepted_review()}
    (output / "evidence.json").write_text(json.dumps(captured))
    (output / "review.json").write_text(json.dumps(review))

    note.write_text("no page reads this\n")
    assert verify.check_review(output) == 0
    dataset.write_text("name: FLEURS English\n")
    assert verify.check_review(output) == 1
    assert "datasets/fleurs.yaml; run the browser command again" in capsys.readouterr().out


def test_the_review_uses_the_criteria_the_guide_defines() -> None:
    guide = (ROOT / "agents/references/verification.md").read_text(encoding="utf-8")
    section = guide.partition("\n## 4. ")[2].partition("\n## 5. ")[0]

    assert tuple(re.findall(r"^\| `(\w+)` \|", section, re.MULTILINE)) == verify.CRITERIA
