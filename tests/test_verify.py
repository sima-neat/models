"""scripts/verify.py: which pages a change reaches, what each page must show, and what a review must hold."""

from __future__ import annotations

import importlib.util
import re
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
        "tasks": ["automatic_speech_recognition"],
        "components": [{"interface": {"format": "onnx"}}],
        "build_profiles": [{"id": "w8a16"}, {"id": "w16a16"}],
        "accuracy": {
            "datasets": {f"{name}-test": {"id": name, "required_metrics": ["cer"]} for name in dataset_ids},
        },
        **fields,
    }


def urls(changed: list[str], models: dict[str, dict], at_base: set[str] = frozenset()) -> dict[str, list[str]]:
    pages = verify.affected_pages(changed, models, NAMES, lambda dataset_id: set(at_base))
    return {page["url"]: page["reasons"] for page in pages}


MODELS = {
    "whisper": speech_model("whisper", "fleurs", "fleurs-ja-jp"),
    "wav2vec": speech_model("wav2vec", "fleurs"),
}


def test_a_dataset_edit_reaches_every_profile_of_the_models_that_evaluate_it() -> None:
    assert set(urls(["datasets/fleurs-ja-jp.yaml"], MODELS)) == {
        "/?model=whisper&variant=w8a16",
        "/?model=whisper&variant=w16a16",
        "/?view=compare&compare_task=automatic_speech_recognition",
    }


def test_a_model_that_stopped_evaluating_a_dataset_is_still_inspected() -> None:
    pages = urls(["datasets/fleurs-ja-jp.yaml"], MODELS, at_base={"whisper", "wav2vec", "removed"})

    assert "no longer evaluated by wav2vec" in pages["/?model=wav2vec&variant=w8a16"][0]
    assert "no longer evaluated by removed" in pages["/"][0]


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


def test_the_representative_models_exist() -> None:
    assert [
        name for name in verify.REPRESENTATIVE_MODELS if not (ROOT / "models" / name / "model.yaml").is_file()
    ] == []


def test_pages_with_the_same_rows_share_one_capture_unless_their_own_content_changed() -> None:
    dataset_edit = verify.affected_pages(["datasets/fleurs.yaml"], MODELS, NAMES, lambda _: set())
    readme_edits = verify.affected_pages(
        ["models/whisper/README.md", "models/wav2vec/README.md"], MODELS, NAMES, lambda _: set()
    )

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
    return {"complete": True, "results": [{"problems": []}], "removals": [], **fields}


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


def test_a_blank_review_a_failed_check_and_an_unexplained_removal_are_rejected() -> None:
    removal = "models/whisper/model.yaml: baseline cer on fleurs"
    blank = verify.blank_review([removal])

    assert len(verify.review_problems(evidence(removals=[removal]), blank)) == len(verify.CRITERIA) + 1
    assert verify.review_problems(evidence(complete=False), accepted_review()) == ["the automated checks did not pass"]
    failed = evidence(results=[{"problems": ["the page is 87px wider than the screen"]}])
    assert verify.review_problems(failed, accepted_review()) == ["the automated checks did not pass"]


def test_the_review_uses_the_criteria_the_guide_defines() -> None:
    guide = (ROOT / "agents/references/verification.md").read_text(encoding="utf-8")
    section = guide.partition("\n## 4. ")[2].partition("\n## 5. ")[0]

    assert tuple(re.findall(r"^\| `(\w+)` \|", section, re.MULTILINE)) == verify.CRITERIA
