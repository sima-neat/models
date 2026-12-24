from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
import yaml
from model_registry import fingerprints
from model_registry.compile_matrix import build_matrix
from model_registry.dependencies import resolve_model_compiler
from model_registry.errors import ValidationError
from model_registry.fingerprints import (
    ACCURACY_HELPER_TOOLING,
    ACCURACY_TOOLING,
    BENCHMARK_RUN_TYPES,
    BOARD_STAGE_TOOLING,
    COMPILE_TOOLING,
    FIDELITY_TOOLING,
    FRAME_TOOLING,
    PACKAGE_INPUT_TOOLING,
    PERFORMANCE_HELPER_TOOLING,
    PERFORMANCE_TOOLING,
    benchmark_fingerprint,
    compile_fingerprint,
)
from model_registry.model import load_models
from model_registry.registry import RegistryPublicationError, build_catalog_snapshot
from model_registry.stage_plan import (
    REPRESENTATIVE_MODELS_FILE,
    find_main_merge_blockers,
    is_long_lived,
    load_representative_models,
    merge_catalog_sources,
    models_changed_since,
    plan_promoted_benchmarks,
    plan_stages,
    read_default_branch_builds,
    resolve_base_branches,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "fixture_model"
SCHEMA = ROOT / "schemas" / "model.schema.json"
TAXONOMY = ROOT / "taxonomies" / "model-taxonomy.yaml"
COMPILER_VERSION = resolve_model_compiler(ROOT)["identity"]


@pytest.mark.parametrize("branch", ["develop", "main"])
def test_promoted_batch_queues_only_missing_stages_and_excludes_generative_tasks(branch):
    def model(name, kind="vision", approved=True, fingerprints=None, tasks=None):
        return {
            "id": name,
            "categories": {"model_type": kind, "tasks": tasks or ["image_classification"]},
            "build_on_demand": True,
            "approved_deployments": {"w8a8": {"deployment_id": name}} if approved else {},
            "benchmark_fingerprints": {"w8a8": fingerprints or {"performance": "a" * 64, "accuracy": "b" * 64}},
        }

    document = {
        "catalog_revision": "c" * 40,
        "models": [
            model("missing_accuracy"),
            model("measured", fingerprints={"performance": "a" * 64}),
            model("unapproved", approved=False),
            model("language", "llm", tasks=["text_generation"]),
            model("vision_language", "vlm", tasks=["visual_question_answering"]),
            model("clip_vit_b_16", "vlm", tasks=["image_text_embedding"]),
            model("siglip2_vit_b_16", "vlm", tasks=["image_text_embedding"]),
            model("yolo_world_l", "vlm", tasks=["object_detection"]),
            model("yolo_world_m", "vlm", tasks=["object_detection"]),
            model("no_reference", fingerprints={"other": "d" * 64}),
        ],
    }
    queried = []

    def read(url):
        if "/catalogs/current?" in url:
            return {"catalog": {"document": document}}
        queried.append(url)
        if "fingerprint=" + "b" * 64 in url:
            raise RegistryPublicationError("HTTP 404 fingerprint_not_found")
        return {"run": {"id": "completed"}}

    result = plan_promoted_benchmarks(
        branch=branch, stages=["performance", "accuracy"], read=read, read_api_url="https://registry.example.invalid"
    )
    assert result["source_branch"] == branch and result["source_sha"] == "c" * 40
    assert result["include"] == [
        {"model_id": name, "build_profile_id": "w8a8", "compile_invocation_id": "w8a8", "stages": ["accuracy"]}
        for name in ("missing_accuracy", "clip_vit_b_16", "siglip2_vit_b_16", "yolo_world_l", "yolo_world_m")
    ]
    assert {row["model_id"]: row["reason"] for row in result["skipped"]} == {
        "measured": "already measured",
        "no_reference": "no requested benchmark references",
    }
    assert len(queried) == 11
    result = plan_promoted_benchmarks(
        branch=branch, stages=["performance"], read=read, read_api_url="https://registry.example.invalid"
    )
    assert result["include"] == []


def test_promoted_batch_rejects_wrong_scope_before_reading_registry():
    def read(url):
        pytest.fail("Invalid batch scope must fail before querying the registry")

    for branch, stages in [("feature/test", ["performance"]), ("develop", ["compile"]), ("main", [])]:
        with pytest.raises(ValidationError):
            plan_promoted_benchmarks(
                branch=branch, stages=stages, read=read, read_api_url="https://registry.example.invalid"
            )


def _develop_reader(document: dict, reads: list[str] | None = None):
    def read(url: str) -> dict:
        if reads is not None:
            reads.append(url)
        assert url.endswith("git_ref=refs%2Fheads%2Fdevelop")
        return {"catalog": {"document": document}}

    return read


def test_main_takes_only_the_builds_develop_finished_at_the_head_fingerprints() -> None:
    develop = _source(("p1", "k1", "develop"), ("p2", "stale", "develop"), ("gone", "k3", "develop"))
    develop["models"][0]["benchmark_fingerprints"] = {"p1": {"accuracy": "a" * 64}, "p2": {"accuracy": "b" * 64}}

    sources = read_default_branch_builds(
        _develop_reader(develop), "https://registry.example.invalid", "main", MERGE_MATRIX
    )

    assert _origins(sources[0]) == {("builds", "p1"): "develop", ("packages", "p1"): "develop"}
    assert sources[0]["models"][0]["benchmark_fingerprints"] == {"p1": {"accuracy": "a" * 64}}


@pytest.mark.parametrize("replacement", ["k2", "newer"])
def test_main_keeps_a_finished_build_while_develop_compiles_its_replacement(replacement: str) -> None:
    """A push to develop between main's plan and its publication must not take away a build the plan reused."""
    develop = _source(("p1", "k1", "develop"), ("p2", "k2", "develop"))
    develop["pending_builds"] = [
        {"model_id": "x", "build_profile_id": "p2", "component_ids": ["model"], "compile_fingerprint": replacement}
    ]

    sources = read_default_branch_builds(
        _develop_reader(develop), "https://registry.example.invalid", "main", MERGE_MATRIX
    )

    assert set(_origins(sources[0])) == {("builds", "p1"), ("packages", "p1"), ("builds", "p2"), ("packages", "p2")}


def test_main_keeps_its_own_entries_for_on_demand_models() -> None:
    """Shaped like production: develop holds the raw builds of a promoted on-demand profile, and main does not."""
    develop = _source(("p1", "k1", "develop"), ("p2", "k2", "develop"))
    develop["models"][0].update(build_on_demand=True, approved_deployments={"p1": {"deployment_id": "d"}})
    develop["models"].extend(_source(("p1", "k1", "develop"), model_id="y")["models"])
    matrix = [{**entry, "build_on_demand": True} for entry in MERGE_MATRIX]
    matrix.append({**MERGE_MATRIX[0], "model_id": "y"})

    sources = read_default_branch_builds(_develop_reader(develop), "https://registry.example.invalid", "main", matrix)

    assert [model["id"] for model in sources[0]["models"]] == ["y"]
    assert "approved_deployments" not in sources[0]["models"][0]


@pytest.mark.parametrize("branch", ["develop", "release-1.0", "integration/vision", "feat/a"])
def test_only_main_takes_builds_from_develop(branch: str) -> None:
    reads: list[str] = []

    assert (
        read_default_branch_builds(_develop_reader({}, reads), "https://registry.example.invalid", branch, MERGE_MATRIX)
        == []
    )
    assert reads == []


def test_main_without_a_develop_catalog_takes_nothing() -> None:
    def read(url: str) -> dict:
        raise RegistryPublicationError("public artifact registry HTTP 404 catalog_not_found")

    assert read_default_branch_builds(read, "https://registry.example.invalid", "main", MERGE_MATRIX) == []


@pytest.fixture
def branch_repository(tmp_path: Path):
    """A clone whose origin has develop, a release branch, and feature branches cut from each."""
    remote = tmp_path / "remote.git"
    repository = tmp_path / "repository"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "clone", "-q", str(remote), str(repository)], check=True)
    subprocess.run(["git", "config", "user.email", "models-test@example.invalid"], cwd=repository, check=True)
    subprocess.run(["git", "config", "user.name", "Models Test"], cwd=repository, check=True)

    def commit(branch: str, name: str, start: str | None = None) -> str:
        subprocess.run(["git", "switch", "-qC", branch, *([start] if start else [])], cwd=repository, check=True)
        (repository / f"{name}.txt").write_text(f"{name}\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repository, check=True)
        subprocess.run(["git", "commit", "-qm", name], cwd=repository, check=True)
        subprocess.run(["git", "push", "-q", "origin", branch], cwd=repository, check=True)
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, check=True, capture_output=True, text=True
        ).stdout.strip()

    heads = {"develop": commit("develop", "base")}
    shared = commit("feat/a", "shared")
    commit("feat/a", "a")
    heads["feat/a"] = commit("feat/a", "a-fix")
    heads["feat/b"] = commit("feat/b", "b", shared)
    heads["develop"] = commit("develop", "develop-moved", "origin/develop")
    heads["release-1.0"] = commit("release-1.0", "release", "origin/develop")
    heads["feat/r"] = commit("feat/r", "r")
    return repository, heads


def test_resolve_base_branches_orders_base_branches_by_distance(branch_repository) -> None:
    repository, heads = branch_repository

    def bases(branch: str) -> list[str]:
        return resolve_base_branches(repository, current_branch=branch, head=heads[branch])

    # feat/b shares a commit with feat/a but is a sibling feature branch, never a base.
    assert bases("feat/a") == ["develop", "release-1.0"]
    assert bases("feat/r") == ["release-1.0", "develop"]
    # A base branch is not its own base; its own catalog is read separately.
    assert bases("develop") == ["release-1.0"]
    assert bases("release-1.0") == ["develop"]


def test_resolve_base_branches_without_other_base_branches_is_empty(tmp_path: Path) -> None:
    remote = tmp_path / "remote.git"
    repository = tmp_path / "repository"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "clone", "-q", str(remote), str(repository)], check=True)
    subprocess.run(["git", "config", "user.email", "models-test@example.invalid"], cwd=repository, check=True)
    subprocess.run(["git", "config", "user.name", "Models Test"], cwd=repository, check=True)
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", "base"], cwd=repository, check=True)
    subprocess.run(["git", "branch", "-M", "develop"], cwd=repository, check=True)
    subprocess.run(["git", "push", "-q", "origin", "develop"], cwd=repository, check=True)

    assert resolve_base_branches(repository, current_branch="develop", head="HEAD") == []


def test_resolve_base_branches_uses_an_explicit_base(branch_repository) -> None:
    repository, heads = branch_repository

    def bases(branch: str, preferred: str) -> list[str]:
        return resolve_base_branches(repository, current_branch=branch, head=heads[branch], preferred_branch=preferred)

    assert bases("feat/r", "feat/a") == ["feat/a"]
    assert bases("develop", "develop") == []
    with pytest.raises(ValidationError, match="'feat/missing' was not fetched"):
        bases("feat/a", "feat/missing")


@pytest.mark.parametrize(
    ("branch", "long_lived"),
    [
        ("develop", True),
        ("main", True),
        ("release-1.0", True),
        ("integration/vision", True),
        ("feat/a", False),
        ("fix/develop", False),
    ],
)
def test_long_lived_branches(branch: str, long_lived: bool) -> None:
    assert is_long_lived(branch) is long_lived


def _source(*profiles: tuple[str, str, str], model_id: str = "x") -> dict:
    """A catalog document with one build and one package per (profile, compile fingerprint, origin)."""
    return {
        "models": [
            {
                "id": model_id,
                "builds": [
                    {"build_profile_id": profile, "component_id": "model", "compile_fingerprint": key, "run_id": origin}
                    for profile, key, origin in profiles
                ],
                "packages": [
                    {"build_profile_id": profile, "package_id": "default", "run_id": origin}
                    for profile, _, origin in profiles
                ],
            }
        ]
    }


MERGE_MATRIX = [
    {"model_id": "x", "build_profile_id": profile, "component_ids": ["model"], "compile_fingerprint": key}
    for profile, key in (("p1", "k1"), ("p2", "k2"))
]


def _origins(document: dict) -> dict[tuple[str, str], str]:
    return {
        (kind, item["build_profile_id"]): item["run_id"]
        for model in document["models"]
        for kind in ("builds", "packages")
        for item in model[kind]
    }


def test_merge_takes_each_profile_from_the_first_source_carrying_its_fingerprints() -> None:
    # The branch compiled p1, then merged a develop that recompiled p2.
    own = _source(("p1", "k1", "own"), ("p2", "old", "own"))
    develop = _source(("p1", "old", "develop"), ("p2", "k2", "develop"))

    merged = merge_catalog_sources([own, develop], MERGE_MATRIX)

    assert _origins(merged) == {
        ("builds", "p1"): "own",
        ("packages", "p1"): "own",
        ("builds", "p2"): "develop",
        ("packages", "p2"): "develop",
    }


def test_merge_takes_benchmark_fingerprints_with_their_profile_builds() -> None:
    own = _source(("p1", "k1", "own"), ("p2", "old", "own"))
    own["models"][0]["benchmark_fingerprints"] = {"p1": {"performance": "a" * 64}, "p2": {"performance": "b" * 64}}
    develop = _source(("p2", "k2", "develop"))
    develop["models"][0]["benchmark_fingerprints"] = {"p2": {"accuracy": "c" * 64}}

    merged = merge_catalog_sources([own, develop], MERGE_MATRIX)

    # A carried profile keeps its benchmark fingerprints, so build_catalog_snapshot can keep its results visible.
    assert merged["models"][0]["benchmark_fingerprints"] == {
        "p1": {"performance": "a" * 64},
        "p2": {"accuracy": "c" * 64},
    }


def test_merge_prefers_earlier_sources_when_several_match() -> None:
    merged = merge_catalog_sources(
        [_source(("p1", "k1", "own")), _source(("p1", "k1", "develop"), ("p2", "k2", "develop"))], MERGE_MATRIX
    )

    assert _origins(merged)[("builds", "p1")] == "own"
    assert _origins(merged)[("builds", "p2")] == "develop"


def test_merge_keeps_the_first_unmatched_profile_and_drops_models_outside_head() -> None:
    own = _source(("p1", "stale", "own"))
    develop = _source(("p1", "older", "develop"))
    removed = _source(("p1", "k1", "removed"), model_id="removed")

    merged = merge_catalog_sources([own, develop, removed], MERGE_MATRIX)

    # The planner still sees p1's prior build, at a compile fingerprint that no longer matches, and compiles it.
    assert [model["id"] for model in merged["models"]] == ["x"]
    assert _origins(merged) == {("builds", "p1"): "own", ("packages", "p1"): "own"}
    assert merge_catalog_sources([], MERGE_MATRIX) is None


def test_merge_preserves_matching_approved_deployments():
    selection = {"requirements": {"invocations": [{"component_ids": ["model"], "compile_fingerprint": "k1"}]}}
    own = {
        "models": [
            {
                "id": "x",
                "builds": [],
                "packages": [],
                "approved_deployments": {"p1": selection},
                "benchmark_fingerprints": {"p1": {"performance": "selected-benchmark"}},
            }
        ]
    }
    base = _source(("p1", "k1", "base"))

    merged = merge_catalog_sources([own, base], MERGE_MATRIX)["models"][0]

    assert merged["approved_deployments"] == {"p1": selection}
    assert merged["benchmark_fingerprints"] == {"p1": {"performance": "selected-benchmark"}}
    assert merged["builds"] == merged["packages"] == []
    selection["requirements"]["invocations"][0]["compile_fingerprint"] = "stale"
    merged = merge_catalog_sources([own, base], MERGE_MATRIX)["models"][0]
    assert "approved_deployments" not in merged
    assert merged["builds"][0]["run_id"] == "base"


def test_merge_requires_every_component_fingerprint_of_a_profile() -> None:
    matrix = [{"model_id": "x", "build_profile_id": "p1", "component_ids": ["a", "b"], "compile_fingerprint": "k1"}]
    partial = {
        "models": [
            {
                "id": "x",
                "builds": [
                    {"build_profile_id": "p1", "component_id": "a", "compile_fingerprint": "k1", "run_id": "own"},
                ],
            }
        ]
    }
    complete = {
        "models": [
            {
                "id": "x",
                "builds": [
                    {
                        "build_profile_id": "p1",
                        "component_id": component,
                        "compile_fingerprint": "k1",
                        "run_id": "develop",
                    }
                    for component in ("a", "b")
                ],
            }
        ]
    }

    merged = merge_catalog_sources([partial, complete], matrix)

    assert [build["run_id"] for build in merged["models"][0]["builds"]] == ["develop", "develop"]


def _write_representative_models(repository: Path, *model_ids: str, scope: str = "representative") -> None:
    (repository / REPRESENTATIVE_MODELS_FILE).write_text(
        yaml.safe_dump({"scope": scope, "models": list(model_ids)}), encoding="utf-8"
    )


def repository_without_w16a16_accuracy(tmp_path: Path) -> Path:
    """A repository holding resnet_50 with accuracy measured on w8a8 and w8a16 only, so w16a16 measures performance.

    resnet_50 is its one representative model.
    """
    repository = tmp_path / "repository"
    for relative in ("schemas", "taxonomies", "datasets", "models/resnet_50"):
        shutil.copytree(ROOT / relative, repository / relative, ignore=shutil.ignore_patterns("__pycache__"))
    model_yaml = repository / "models" / "resnet_50" / "model.yaml"
    model = yaml.safe_load(model_yaml.read_text(encoding="utf-8"))
    model["accuracy"]["build_profiles"] = ["w8a8", "w8a16"]
    model_yaml.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    tests_yaml = repository / "models" / "resnet_50" / "tests" / "tests.yaml"
    tests = yaml.safe_load(tests_yaml.read_text(encoding="utf-8"))
    del tests["accuracy"]["expected"]["w16a16"]
    tests_yaml.write_text(yaml.safe_dump(tests, sort_keys=False), encoding="utf-8")
    _write_representative_models(repository, "resnet_50")
    return repository


# Stage planning runs against that copy: w16a16 measures only performance,
# w8a16 and w8a8 measure performance and accuracy of the whole model.
PLAN_MODEL = "resnet_50"
BRANCH = "feat/stages"
READ_API = "https://reader.example.invalid"


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=models-test@example.invalid", "-c", "user.name=Models Test", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repository: Path) -> str:
    """Commit the working tree and return the new revision."""
    _git(repository, "add", ".")
    _git(repository, "commit", "-qm", "change")
    return _git(repository, "rev-parse", "HEAD")


@pytest.fixture
def stage_repository(tmp_path: Path) -> Path:
    """A clone of a feature branch at the commit its base branches point to."""
    repository = repository_without_w16a16_accuracy(tmp_path)
    for relative in (
        "deps/manifest.json",
        "artifact-browser/licenses.json",
        *COMPILE_TOOLING,
        FIDELITY_TOOLING,
        *PERFORMANCE_TOOLING,
        FRAME_TOOLING,
        PACKAGE_INPUT_TOOLING,
        ACCURACY_HELPER_TOOLING,
        PERFORMANCE_HELPER_TOOLING,
        *ACCURACY_TOOLING,
    ):
        destination = repository / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    _git(repository, "init", "-q", "-b", BRANCH)
    _commit(repository)
    for base in ("develop", "release-1.0"):
        _git(repository, "update-ref", f"refs/remotes/origin/{base}", "HEAD")
    return repository


def _published_catalog(repository: Path) -> dict:
    """The catalog a publisher writes after compiling every invocation of the repository."""
    models = load_models(repository)
    matrix = build_matrix(models, sorted(models), repository=repository, compiler_version=COMPILER_VERSION)
    prior = {
        "models": [
            {
                "id": model_id,
                "builds": [
                    {
                        "build_profile_id": entry["build_profile_id"],
                        "component_id": component_id,
                        "compile_fingerprint": entry["compile_fingerprint"],
                        "artifact_sha256": f"{index:x}" * 64,
                        "run_id": f"00000000-0000-4000-8000-{index:012d}",
                    }
                    for index, entry in enumerate(matrix["include"], 1)
                    if entry["model_id"] == model_id
                    for component_id in entry["component_ids"]
                ],
            }
            for model_id in models
        ]
    }
    return build_catalog_snapshot(repository=repository, branch="develop", git_sha="a" * 40, previous=prior)


def _published_runs(document: dict) -> set[tuple[str, str]]:
    """Registry runs that carry the benchmark fingerprints the catalog records."""
    return {
        (BENCHMARK_RUN_TYPES[stage], fingerprint)
        for model in document["models"]
        for fingerprints in model.get("benchmark_fingerprints", {}).values()
        for stage, fingerprint in fingerprints.items()
    }


class FakeRegistry:
    def __init__(
        self,
        catalogs: dict[str, dict],
        runs: set[tuple[str, str]],
        revisions: dict[str, str] | None = None,
    ) -> None:
        self.catalogs = catalogs
        self.runs = runs
        # The Git revision each branch's catalog was published at, for the branches a test needs it of.
        self.revisions = revisions or {}
        self.urls: list[str] = []

    def read(self, url: str) -> dict:
        self.urls.append(url)
        parsed = urlsplit(url)
        query = parse_qs(parsed.query)
        if parsed.path.endswith("/catalogs/current"):
            branch = query["git_ref"][0].removeprefix("refs/heads/")
            if branch not in self.catalogs:
                raise RegistryPublicationError("public artifact registry HTTP 404 catalog_not_found")
            record = {"canonical_sha256": "c" * 64, "document": self.catalogs[branch]}
            if branch in self.revisions:
                record["catalog_revision"] = self.revisions[branch]
            return {"catalog": record}
        if parsed.path.endswith("/resolve"):
            run = (query["run_type"][0], query["fingerprint"][0])
            if run not in self.runs:
                raise RegistryPublicationError("public artifact registry HTTP 404 fingerprint_not_found")
            return {"run": {"run_id": "00000000-0000-4000-8000-000000000099"}}
        raise AssertionError(url)

    def resolved(self) -> list[str]:
        return [
            query["run_type"][0] for query in (parse_qs(urlsplit(url).query) for url in self.urls if "/resolve?" in url)
        ]


def _plan(repository: Path, registry: FakeRegistry | None, branch: str = BRANCH, **kwargs) -> dict:
    return plan_stages(
        repository,
        compiler_version=COMPILER_VERSION,
        read=registry.read if registry is not None else None,
        read_api_url=READ_API,
        branch=branch,
        **kwargs,
    )


def _catalog_reads(registry: FakeRegistry) -> list[str]:
    return [
        unquote(url.rsplit("git_ref=", 1)[1]).removeprefix("refs/heads/")
        for url in registry.urls
        if "/catalogs/current?" in url
    ]


def _stale(document: dict, profile_id: str) -> dict:
    """The catalog as published before the profile's compile fingerprint changed."""
    stale = copy.deepcopy(document)
    for build in stale["models"][0]["builds"]:
        if build["build_profile_id"] == profile_id:
            build["compile_fingerprint"] = "0" * 64
    return stale


def _compiling(document: dict, profile_id: str) -> dict:
    """The catalog while it compiles the profile at its head compile fingerprint, keeping the prior build."""
    compiling = _stale(document, profile_id)
    build = next(build for build in document["models"][0]["builds"] if build["build_profile_id"] == profile_id)
    compiling["pending_builds"] = [
        {
            "model_id": PLAN_MODEL,
            "build_profile_id": profile_id,
            "compile_invocation_id": profile_id,
            "component_ids": [build["component_id"]],
            "compile_fingerprint": build["compile_fingerprint"],
        }
    ]
    return compiling


def _selected(plan: dict, stage: str) -> list[tuple[str, list[str]]]:
    return [(entry["build_profile_id"], entry["stages"]) for entry in plan[stage]["include"]]


def _edit(repository: Path, relative: str) -> None:
    path = repository / "models" / PLAN_MODEL / relative
    path.write_text(path.read_text(encoding="utf-8") + "\n# revised\n", encoding="utf-8")


def test_stage_repository_declares_both_stage_shapes(stage_repository: Path) -> None:
    entries = build_matrix(load_models(stage_repository), [PLAN_MODEL])["include"]
    assert [(entry["build_profile_id"], entry["stages"]) for entry in entries] == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


@pytest.mark.parametrize(
    ("relative", "changes_compile_fingerprint"),
    [("scripts/performance.py", False), ("scripts/accuracy.py", False), ("scripts/compile.py", True)],
)
def test_only_compile_inputs_change_the_compile_fingerprint(
    stage_repository: Path, relative: str, changes_compile_fingerprint: bool
) -> None:
    def fingerprints() -> list[str]:
        return [
            compile_fingerprint(stage_repository, PLAN_MODEL, profile, profile, COMPILER_VERSION)
            for profile in ("w16a16", "w8a8")
        ]

    before = fingerprints()
    _edit(stage_repository, relative)
    after = fingerprints()

    assert all((first != second) is changes_compile_fingerprint for first, second in zip(before, after, strict=True))


def test_everything_published_plans_nothing(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))

    plan = _plan(stage_repository, registry)

    assert plan == {
        "regression_profiles": [("resnet_50", p) for p in ("w16a16", "w8a16", "w8a8")],
        "compile": {"include": []},
        "benchmark": {"include": []},
        "catalog_found": True,
        "conversion_sources": {},
    }


def test_resolve_requests_carry_each_stage_run_type(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))

    _plan(stage_repository, registry)

    # One performance lookup per profile, one accuracy lookup per profile that declares it.
    assert sorted(registry.resolved()) == [
        "model_accuracy",
        "model_accuracy",
        "model_performance",
        "model_performance",
        "model_performance",
    ]
    # Each lookup carries the benchmark fingerprint of the profile's whole-model run over its catalog builds.
    model = load_models(stage_repository)[PLAN_MODEL]
    builds = {build["build_profile_id"]: {"model": build} for build in document["models"][0]["builds"]}
    expected = {
        (profile_id, stage): benchmark_fingerprint(stage_repository, model, profile_id, builds[profile_id], stage)
        for profile_id, stage in (
            ("w16a16", "performance"),
            ("w8a16", "performance"),
            ("w8a16", "accuracy"),
            ("w8a8", "performance"),
            ("w8a8", "accuracy"),
        )
    }
    assert {
        (profile_id, stage): fingerprint
        for profile_id, fingerprints in document["models"][0]["benchmark_fingerprints"].items()
        for stage, fingerprint in fingerprints.items()
    } == expected
    for fingerprint in expected.values():
        assert any(url.endswith(f"fingerprint={fingerprint}") for url in registry.urls)


def test_compile_fingerprint_change_compiles_with_every_applicable_stage(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, "scripts/compile.py")

    plan = _plan(stage_repository, registry)

    assert _selected(plan, "compile") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]
    assert plan["benchmark"]["include"] == []
    assert all(len(entry["compile_fingerprint"]) == 64 for entry in plan["compile"]["include"])
    # A compiled build is measured by its own workflow; no published stage run is consulted.
    assert registry.resolved() == []


def test_performance_script_change_measures_performance_only(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, "scripts/performance.py")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance"]),
        ("w8a8", ["performance"]),
    ]


def test_benchmark_fingerprint_follows_the_stage_declaration_but_not_its_profile_list() -> None:
    model = load_models(ROOT)["resnet_50"]
    builds = {"model": {"run_id": "00000000-0000-4000-8000-000000000001", "artifact_sha256": "e" * 64}}

    def fingerprint(**accuracy: object) -> str:
        declared = {**model, "accuracy": {**model["accuracy"], **accuracy}}
        return benchmark_fingerprint(ROOT, declared, "w8a8", builds, "accuracy")

    # Benchmarking another profile leaves this profile's benchmark in place; a stricter declaration reruns it.
    assert fingerprint(build_profiles=["w8a8", "w16a16"]) == fingerprint()
    assert fingerprint(required_metrics=["top1_accuracy", "top5_accuracy"]) != fingerprint()


def test_accuracy_script_change_measures_accuracy_only(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, "scripts/accuracy.py")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [("w8a16", ["accuracy"]), ("w8a8", ["accuracy"])]


@pytest.mark.parametrize(
    "relative", sorted(set(ACCURACY_TOOLING) - set(PERFORMANCE_TOOLING) - {"scripts/run_model_accuracy.sh"})
)
def test_shared_accuracy_tooling_change_measures_accuracy_only(stage_repository: Path, relative: str) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, f"../../{relative}")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [("w8a16", ["accuracy"]), ("w8a8", ["accuracy"])]


def test_shared_dataset_unpack_change_measures_both_stages(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, "../../scripts/unpack_benchmark_datasets.sh")

    plan = _plan(stage_repository, registry)

    # Both stages read the datasets that one script unpacks for the job.
    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


def _set_accuracy_samples(repository: Path, samples: int) -> None:
    model_yaml = repository / "models" / PLAN_MODEL / "model.yaml"
    model = yaml.safe_load(model_yaml.read_text(encoding="utf-8"))
    model["accuracy"]["datasets"][0]["samples"] = samples
    model_yaml.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")


def test_accuracy_sample_cap_measures_accuracy_only(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _set_accuracy_samples(stage_repository, 500)

    plan = _plan(stage_repository, registry)

    # A capped evaluation is another measurement, so the accuracy results rerun and performance stays.
    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [("w8a16", ["accuracy"]), ("w8a8", ["accuracy"])]


def test_accuracy_sample_cap_must_be_positive(stage_repository: Path) -> None:
    _set_accuracy_samples(stage_repository, 0)

    with pytest.raises(ValidationError, match="samples"):
        load_models(stage_repository)


def test_artifact_verification_change_reruns_nothing(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    artifact = stage_repository / "tools/model_registry/artifact.py"
    artifact.write_text((ROOT / "tools/model_registry/artifact.py").read_text() + "\n# revised\n")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert plan["benchmark"]["include"] == []


def test_runtime_file_validation_change_measures_accuracy_only(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, "../../tools/model_registry/runtime_files.py")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [("w8a16", ["accuracy"]), ("w8a8", ["accuracy"])]


def test_shared_compile_runner_change_compiles_every_build(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, "../../scripts/run_model_compilation.sh")

    plan = _plan(stage_repository, registry)

    assert [entry["build_profile_id"] for entry in plan["compile"]["include"]] == ["w16a16", "w8a16", "w8a8"]


@pytest.mark.parametrize("relative", BOARD_STAGE_TOOLING)
def test_board_stage_tooling_change_measures_both_stages(stage_repository: Path, relative: str) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, f"../../{relative}")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


@pytest.mark.parametrize(
    "relative",
    [".github/workflows/vulcan-model-benchmarking.yml", "tools/model_registry/neat_core.py"],
)
def test_benchmark_workflow_and_core_installer_changes_do_not_remeasure(stage_repository: Path, relative: str) -> None:
    target = stage_repository / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# original\n", encoding="utf-8")
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, f"../../{relative}")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == []


def test_bumping_benchmark_fingerprint_version_measures_both_stages(stage_repository: Path, monkeypatch) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    monkeypatch.setattr(fingerprints, "BENCHMARK_FINGERPRINT_VERSION", fingerprints.BENCHMARK_FINGERPRINT_VERSION + 1)

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


def test_performance_requirements_change_measures_performance_only(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    (stage_repository / "models" / PLAN_MODEL / "scripts/requirements-performance.txt").write_text(
        "onnxruntime==1.22.1\n", encoding="utf-8"
    )

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance"]),
        ("w8a8", ["performance"]),
    ]


def test_metric_vocabulary_change_reruns_nothing(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    metrics = stage_repository / "tools/model_report/metrics.json"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    vocabulary = json.loads((ROOT / "tools/model_report/metrics.json").read_text(encoding="utf-8"))
    vocabulary.pop(next(iter(vocabulary)))
    metrics.write_text(json.dumps(vocabulary), encoding="utf-8")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert plan["benchmark"]["include"] == []


@pytest.mark.parametrize("relative", ["scripts/run_model_performance.sh", FRAME_TOOLING])
def test_shared_performance_tooling_change_measures_performance_only(stage_repository: Path, relative: str) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, f"../../{relative}")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance"]),
        ("w8a8", ["performance"]),
    ]


def test_frame_reader_change_measures_accuracy_of_the_scripts_that_import_it(stage_repository: Path) -> None:
    script = stage_repository / "models" / PLAN_MODEL / "scripts/accuracy.py"
    source = script.read_text(encoding="utf-8")
    package_import = "from model_inputs.package import model_package\n"
    assert package_import in source
    revised = source.replace(package_import, f"from model_inputs.frame import read_rgb\n{package_import}")
    script.write_text(revised, encoding="utf-8")
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    _edit(stage_repository, f"../../{FRAME_TOOLING}")

    plan = _plan(stage_repository, registry)

    # A script without the import keeps its accuracy: test_shared_performance_tooling_change_measures_performance_only.
    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


def test_board_runtime_change_measures_both_stages(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    manifest_path = stage_repository / "deps" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["neat-core"]["install_target"] = "core@release/9.9"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    plan = _plan(stage_repository, registry)

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


def test_pending_or_missing_build_compiles_its_invocation(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    runs = _published_runs(document)
    model = document["models"][0]
    int8 = next(build for build in model["builds"] if build["build_profile_id"] == "w8a8")
    # A cancelled run leaves its invocation in pending_builds rather than builds.
    model["builds"].remove(int8)
    document["pending_builds"] = [
        {
            "model_id": PLAN_MODEL,
            "build_profile_id": "w8a8",
            "compile_invocation_id": "w8a8",
            "component_ids": ["model"],
            "compile_fingerprint": int8["compile_fingerprint"],
        }
    ]
    registry = FakeRegistry({BRANCH: document}, runs)

    plan = _plan(stage_repository, registry)

    assert _selected(plan, "compile") == [("w8a8", ["performance", "accuracy"])]
    assert plan["benchmark"]["include"] == []


def test_force_rebuild_compiles_published_invocations(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))

    plan = _plan(stage_repository, registry, force_rebuild_all=True)

    assert [entry["build_profile_id"] for entry in plan["compile"]["include"]] == ["w16a16", "w8a16", "w8a8"]
    assert plan["benchmark"]["include"] == []


def test_branch_without_catalog_plans_against_base_branch_catalog(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({"develop": document}, _published_runs(document))
    _edit(stage_repository, "scripts/accuracy.py")

    plan = _plan(stage_repository, registry, base_branches=["develop"])

    assert plan["catalog_found"] is True
    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [("w8a16", ["accuracy"]), ("w8a8", ["accuracy"])]
    assert _catalog_reads(registry) == [BRANCH, "develop"]
    assert all(url.startswith(f"{READ_API}/v1/repositories/sima-neat/models/") for url in registry.urls)


def test_feature_branch_reuses_its_own_and_base_builds(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    # The branch compiled bf16, then merged a develop that recompiled int8.
    registry = FakeRegistry(
        {BRANCH: _stale(document, "w8a8"), "develop": _stale(document, "w16a16")},
        _published_runs(document),
    )

    plan = _plan(stage_repository, registry, base_branches=["develop", "release-1.0"])

    assert plan["compile"]["include"] == []
    assert plan["benchmark"]["include"] == []
    assert _catalog_reads(registry) == [BRANCH, "develop", "release-1.0"]


def test_feature_branch_leaves_a_compile_its_base_branch_runs_to_it(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    develop = _compiling(document, "w8a8")
    # The branch compiled w8a8 before merging a develop that recompiles it.
    branch = _stale(document, "w8a8")
    for build in branch["models"][0]["builds"]:
        if build["build_profile_id"] == "w8a8":
            build["run_id"] = build["run_id"].replace("-4000-", "-4111-")
    registry = FakeRegistry({BRANCH: branch, "develop": develop}, _published_runs(document))

    plan = _plan(stage_repository, registry, base_branches=["develop"])

    assert plan["compile"]["include"] == []
    assert plan["benchmark"]["include"] == []
    assert ("resnet_50", "w8a8") not in plan["regression_profiles"]
    assert ("resnet_50", "w16a16") in plan["regression_profiles"]
    models = load_models(stage_repository)
    head = build_matrix(models, [PLAN_MODEL], repository=stage_repository, compiler_version=COMPILER_VERSION)["include"]
    prior = merge_catalog_sources([branch, develop], head)
    prior_int8 = [build for build in prior["models"][0]["builds"] if build["build_profile_id"] == "w8a8"]
    develop_int8 = [build for build in develop["models"][0]["builds"] if build["build_profile_id"] == "w8a8"]
    assert prior_int8 == develop_int8


def test_feature_branch_leaves_a_profile_its_base_branch_is_compiling_to_it(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    # The branch already compiled w8a8 at the fingerprint develop is compiling, and never measured it.
    int8 = set(document["models"][0]["benchmark_fingerprints"]["w8a8"].values())
    runs = {run for run in _published_runs(document) if run[1] not in int8}
    registry = FakeRegistry({BRANCH: document, "develop": _compiling(document, "w8a8")}, runs)

    plan = _plan(stage_repository, registry, base_branches=["develop"])

    assert plan["compile"]["include"] == []
    assert plan["benchmark"]["include"] == []


def test_feature_branch_leaves_benchmarks_its_base_branch_runs_to_it(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    # develop published its builds and is still measuring them.
    registry = FakeRegistry({"develop": document}, set())

    plan = _plan(stage_repository, registry, base_branches=["develop"])

    assert plan["compile"]["include"] == []
    assert plan["benchmark"]["include"] == []
    assert plan["regression_profiles"] == []


def test_feature_branch_measures_its_own_benchmark_change(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({"develop": document}, set())
    _edit(stage_repository, "scripts/accuracy.py")

    plan = _plan(stage_repository, registry, base_branches=["develop"])

    assert _selected(plan, "benchmark") == [("w8a16", ["accuracy"]), ("w8a8", ["accuracy"])]


def test_only_the_closest_base_branch_takes_over_a_compile(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry(
        {"develop": _stale(document, "w8a8"), "release-1.0": _compiling(document, "w8a8")},
        _published_runs(document),
    )

    plan = _plan(stage_repository, registry, base_branches=["develop", "release-1.0"])

    assert _selected(plan, "compile") == [("w8a8", ["performance", "accuracy"])]


def test_force_rebuild_compiles_what_the_base_branch_is_compiling(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({"develop": _compiling(document, "w8a8")}, _published_runs(document))

    plan = _plan(stage_repository, registry, base_branches=["develop"], force_rebuild_all=True)

    assert [entry["build_profile_id"] for entry in plan["compile"]["include"]] == ["w16a16", "w8a16", "w8a8"]


def test_long_lived_branch_reuses_only_its_own_catalog(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({"develop": _stale(document, "w8a8"), "release-1.0": document}, _published_runs(document))

    plan = _plan(stage_repository, registry, branch="develop", base_branches=["release-1.0"])

    assert _selected(plan, "compile") == [("w8a8", ["performance", "accuracy"])]
    assert _catalog_reads(registry) == ["develop"]


def test_long_lived_branch_first_push_inherits_from_the_closest_base(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry(
        {"develop": _stale(document, "w8a8"), "integration/vision": document}, _published_runs(document)
    )

    plan = _plan(stage_repository, registry, branch="release-1.0", base_branches=["develop", "integration/vision"])

    assert _selected(plan, "compile") == [("w8a8", ["performance", "accuracy"])]
    assert _catalog_reads(registry) == ["release-1.0", "develop"]


def _rebuilt(document: dict) -> dict:
    """The catalog of a branch that compiled the same fingerprints itself, so its runs and results differ."""
    rebuilt = copy.deepcopy(document)
    for build in rebuilt["models"][0]["builds"]:
        build["run_id"] = build["run_id"].replace("-4000-", "-4001-")
        build["artifact_sha256"] = build["artifact_sha256"][::-1].replace("0", "f")
    return rebuilt


def test_main_takes_the_builds_develop_measured_instead_of_its_own(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({"develop": document, "main": _rebuilt(document)}, _published_runs(document))

    plan = _plan(stage_repository, registry, branch="main")

    assert plan["compile"]["include"] == []
    assert plan["benchmark"]["include"] == []
    assert _catalog_reads(registry) == ["main", "develop"]


@pytest.mark.parametrize("develop", [_stale, _compiling])
def test_main_compiles_a_profile_develop_has_not_finished(stage_repository: Path, develop) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry(
        {"develop": develop(document, "w8a8"), "main": _stale(document, "w8a8")}, _published_runs(document)
    )

    plan = _plan(stage_repository, registry, branch="main")

    assert _selected(plan, "compile") == [("w8a8", ["performance", "accuracy"])]
    assert plan["benchmark"]["include"] == []


def test_main_plans_a_second_run_of_a_revision_against_its_own_catalog(stage_repository: Path) -> None:
    """publish_catalog keeps the builds a revision's first snapshot listed, so the plan must measure those."""
    document = _published_catalog(stage_repository)
    registry = FakeRegistry(
        {"develop": document, "main": _rebuilt(document)},
        _published_runs(document),
        revisions={"main": _git(stage_repository, "rev-parse", "HEAD")},
    )

    plan = _plan(stage_repository, registry, branch="main")

    assert plan["compile"]["include"] == []
    assert _selected(plan, "benchmark") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


def test_main_publishes_the_builds_and_benchmark_fingerprints_develop_measured(stage_repository: Path) -> None:
    develop = _published_catalog(stage_repository)
    main = _rebuilt(develop)
    models = load_models(stage_repository)
    matrix = build_matrix(models, sorted(models), repository=stage_repository, compiler_version=COMPILER_VERSION)[
        "include"
    ]
    registry = FakeRegistry({"develop": develop}, set())
    previous = merge_catalog_sources(
        [*read_default_branch_builds(registry.read, READ_API, "main", matrix), main], matrix
    )

    published = build_catalog_snapshot(repository=stage_repository, branch="main", git_sha="b" * 40, previous=previous)[
        "models"
    ][0]

    assert published["builds"] == develop["models"][0]["builds"]
    assert published["benchmark_fingerprints"] == develop["models"][0]["benchmark_fingerprints"]
    own = build_catalog_snapshot(repository=stage_repository, branch="main", git_sha="b" * 40, previous=main)
    assert published["benchmark_fingerprints"] != own["models"][0]["benchmark_fingerprints"]


def test_main_keeps_its_own_on_demand_builds(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    _mark_on_demand(stage_repository)
    main = _rebuilt(document)
    registry = FakeRegistry({"develop": document, "main": main}, set())
    models = load_models(stage_repository)
    matrix = build_matrix(models, sorted(models), repository=stage_repository, compiler_version=COMPILER_VERSION)[
        "include"
    ]

    sources = [*read_default_branch_builds(registry.read, READ_API, "main", matrix), main]

    assert merge_catalog_sources(sources, matrix)["models"][0]["builds"] == main["models"][0]["builds"]


@pytest.fixture
def merge_repository(tmp_path: Path, monkeypatch):
    """A checkout of the result of merging develop into main, and the develop commit. Its two models declare
    the build profiles the merge catalogs name."""
    monkeypatch.setattr(
        "model_registry.stage_plan.load_models",
        lambda root: {
            "automatic": {"build_profiles": [{"id": "w8a8"}, {"id": "w16a16"}]},
            "on_demand": {"build-on-demand": True, "build_profiles": [{"id": "w8a8"}, {"id": "unpromoted"}]},
        },
    )

    def git(*arguments: str) -> str:
        return subprocess.run(["git", *arguments], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    def commit(name: str) -> None:
        (tmp_path / f"{name}.txt").write_text(f"{name}\n", encoding="utf-8")
        git("add", ".")
        git("commit", "-qm", name)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "models-test@example.invalid")
    git("config", "user.name", "Models Test")
    commit("released")
    git("switch", "-qc", "develop")
    commit("change")
    head = git("rev-parse", "HEAD").strip()
    git("switch", "-q", "main")
    git("merge", "-q", "--no-ff", "-m", "merge", "develop")
    return tmp_path, head, commit


def _merge_catalog(head: str, **entries) -> dict:
    """A catalog at `head` with a measured automatic model and a promoted, measured on-demand model."""
    return {
        "catalog_revision": head,
        "models": [
            {"id": "automatic", "benchmark_fingerprints": {"w8a8": {"performance": "1" * 64, "accuracy": "2" * 64}}},
            {
                "id": "on_demand",
                "build_on_demand": True,
                "approved_deployments": {"w8a8": {"deployment_id": "d1"}},
                "benchmark_fingerprints": {"w8a8": {"performance": "3" * 64}, "unpromoted": {"accuracy": "4" * 64}},
            },
        ],
        **entries,
    }


MERGE_RUNS = {("model_performance", "1" * 64), ("model_accuracy", "2" * 64), ("model_performance", "3" * 64)}


def _merge_check(repository: Path, head: str, registry: FakeRegistry) -> dict:
    return find_main_merge_blockers(repository, head=head, read=registry.read, read_api_url=READ_API)


def test_merge_check_passes_when_develop_holds_every_result_main_shows(merge_repository) -> None:
    repository, head, _ = merge_repository
    catalog = _merge_catalog(head)
    registry = FakeRegistry({"develop": catalog, "main": catalog}, MERGE_RUNS)

    assert _merge_check(repository, head, registry) == {"blockers": [], "warnings": []}


def test_merge_check_blocks_a_change_made_only_on_main(merge_repository) -> None:
    repository, head, commit = merge_repository
    commit("hotfix")
    catalog = _merge_catalog(head)
    registry = FakeRegistry({"develop": catalog, "main": catalog}, MERGE_RUNS)

    assert _merge_check(repository, head, registry)["blockers"] == [
        "the merge result differs from develop: merge main into develop first",
    ]


def test_merge_check_blocks_until_develop_has_published_the_merged_commit(merge_repository) -> None:
    repository, head, _ = merge_repository
    registry = FakeRegistry({"develop": _merge_catalog("b" * 40), "main": _merge_catalog(head)}, MERGE_RUNS)

    assert _merge_check(repository, head, registry)["blockers"] == [
        f"the develop catalog is at {'b' * 40}, not at {head}: wait for the develop run of this commit",
    ]
    assert _merge_check(repository, head, FakeRegistry({}, set()))["blockers"] == ["develop has no catalog"]


def test_merge_check_blocks_while_develop_compiles(merge_repository) -> None:
    repository, head, _ = merge_repository
    catalog = _merge_catalog(head, pending_builds=[{"model_id": "automatic", "build_profile_id": "w16a16"}])
    registry = FakeRegistry({"develop": catalog, "main": catalog}, MERGE_RUNS)

    assert _merge_check(repository, head, registry)["blockers"] == [
        "automatic/w16a16 has no build of this commit on develop: wait for its compile, or merge a commit that "
        "sets scope `all` in representative-models.yaml",
    ]


@pytest.mark.parametrize(
    ("missing", "blocker"),
    [
        (("model_accuracy", "2" * 64), "automatic/w8a8 has no accuracy result on develop"),
        (("model_performance", "3" * 64), "on_demand/w8a8 has no performance result on develop"),
    ],
)
def test_merge_check_blocks_a_result_main_would_lose(merge_repository, missing, blocker) -> None:
    repository, head, _ = merge_repository
    catalog = _merge_catalog(head)
    registry = FakeRegistry({"develop": catalog, "main": catalog}, MERGE_RUNS - {missing})

    assert _merge_check(repository, head, registry) == {"blockers": [blocker], "warnings": []}


def test_merge_check_passes_a_develop_promotion_main_does_not_show_yet_when_it_has_results(
    merge_repository,
) -> None:
    repository, head, _ = merge_repository
    main = _merge_catalog(head)
    main["models"][1]["approved_deployments"] = {}
    registry = FakeRegistry({"develop": _merge_catalog(head), "main": main}, MERGE_RUNS)

    assert _merge_check(repository, head, registry) == {"blockers": [], "warnings": []}
    assert _merge_check(repository, head, FakeRegistry({"develop": _merge_catalog(head)}, MERGE_RUNS)) == {
        "blockers": [],
        "warnings": [],
    }


def test_merge_check_blocks_a_develop_promotion_without_results(merge_repository) -> None:
    repository, head, _ = merge_repository
    main = _merge_catalog(head)
    main["models"][1]["approved_deployments"] = {}
    registry = FakeRegistry(
        {"develop": _merge_catalog(head), "main": main},
        MERGE_RUNS
        - {
            ("model_performance", "3" * 64),
        },
    )

    assert _merge_check(repository, head, registry) == {
        "blockers": [
            "on_demand/w8a8 is promoted on develop without a performance result: measure it or withdraw the "
            "promotion on develop",
        ],
        "warnings": [],
    }


def test_merge_check_warns_about_a_build_promoted_differently_on_develop(merge_repository) -> None:
    repository, head, _ = merge_repository
    main = _merge_catalog(head)
    main["models"][1]["approved_deployments"] = {"w8a8": {"deployment_id": "older"}}
    registry = FakeRegistry(
        {"develop": _merge_catalog(head), "main": main},
        MERGE_RUNS
        - {
            ("model_performance", "3" * 64),
        },
    )

    assert _merge_check(repository, head, registry) == {
        "blockers": [
            "on_demand/w8a8 is promoted on develop without a performance result: measure it or withdraw the "
            "promotion on develop",
        ],
        "warnings": [
            "on_demand/w8a8 is promoted to another build on develop: promote it on main after the merge, "
            "until then it has no results there",
        ],
    }


def test_merge_check_blocks_a_promoted_build_whose_profile_the_merge_no_longer_declares(merge_repository) -> None:
    repository, head, _ = merge_repository
    develop, main = _merge_catalog(head), _merge_catalog(head)
    main["models"][1]["approved_deployments"]["commented_out"] = {"deployment_id": "d2"}
    develop["models"].append(
        {"id": "removed", "build_on_demand": True, "approved_deployments": {"w8a8": {"deployment_id": "d3"}}}
    )
    registry = FakeRegistry({"develop": develop, "main": main}, MERGE_RUNS)

    assert _merge_check(repository, head, registry)["blockers"] == [
        "removed/w8a8 is promoted on develop, and model.yaml no longer declares it as an on-demand build: "
        "withdraw the promotion on develop",
        "on_demand/commented_out is promoted on main, and model.yaml no longer declares it as an on-demand build: "
        "withdraw the promotion on main",
    ]


def test_merge_check_blocks_a_promoted_build_of_a_model_that_now_builds_on_every_push(merge_repository) -> None:
    repository, head, _ = merge_repository
    develop, main = _merge_catalog(head), _merge_catalog(head)
    # main promoted this build while the model was on-demand. develop has since built and measured it.
    main["models"][0].update(build_on_demand=True, approved_deployments={"w8a8": {"deployment_id": "d4"}})
    registry = FakeRegistry({"develop": develop, "main": main}, MERGE_RUNS)

    assert _merge_check(repository, head, registry)["blockers"] == [
        "automatic/w8a8 is promoted on main, and model.yaml no longer declares it as an on-demand build: "
        "withdraw the promotion on main",
    ]


@pytest.mark.parametrize("base_branches", [None, [], ["develop"]])
def test_no_catalog_compiles_everything(stage_repository: Path, base_branches: list[str] | None) -> None:
    registry = FakeRegistry({}, set())

    plan = _plan(stage_repository, registry, base_branches=base_branches)

    assert plan["catalog_found"] is False
    assert [entry["build_profile_id"] for entry in plan["compile"]["include"]] == ["w16a16", "w8a16", "w8a8"]
    assert plan["benchmark"]["include"] == []


def test_offline_plan_compiles_everything(stage_repository: Path) -> None:
    plan = _plan(stage_repository, None)

    assert plan["catalog_found"] is False
    assert _selected(plan, "compile") == [
        ("w16a16", ["performance"]),
        ("w8a16", ["performance", "accuracy"]),
        ("w8a8", ["performance", "accuracy"]),
    ]


def _mark_on_demand(repository: Path) -> None:
    definition = repository / "models" / PLAN_MODEL / "model.yaml"
    definition.write_text(definition.read_text(encoding="utf-8") + "\nbuild-on-demand: true\n", encoding="utf-8")
    # An on-demand model cannot be representative.
    _write_representative_models(repository)


@pytest.mark.parametrize("force_rebuild_all", [False, True])
@pytest.mark.parametrize("published", [False, True])
def test_on_demand_models_never_compile_or_measure_automatically(
    stage_repository: Path,
    force_rebuild_all: bool,
    published: bool,
) -> None:
    document = _published_catalog(stage_repository)
    _mark_on_demand(stage_repository)
    _edit(stage_repository, "scripts/compile.py")
    registry = FakeRegistry({BRANCH: document} if published else {}, set())

    plan = _plan(stage_repository, registry, force_rebuild_all=force_rebuild_all)

    assert plan["compile"] == {"include": []}
    assert plan["benchmark"] == {"include": []}
    assert registry.resolved() == []


def test_manual_model_only_selection_keeps_ordinary_builds(stage_repository: Path) -> None:
    plan = _plan(stage_repository, None, model_ids=[PLAN_MODEL], include_on_demand=True)

    assert [entry["build_profile_id"] for entry in plan["compile"]["include"]] == ["w16a16", "w8a16", "w8a8"]
    assert all("build_on_demand" not in entry for entry in plan["compile"]["include"])


@pytest.mark.parametrize("scope", [{}, {"model_ids": [PLAN_MODEL]}, {"profile_ids": ["w16a16"]}])
def test_manual_on_demand_build_requires_explicit_model_and_profile(stage_repository: Path, scope: dict) -> None:
    _mark_on_demand(stage_repository)

    with pytest.raises(ValidationError, match="explicit --models and --profiles"):
        _plan(stage_repository, None, include_on_demand=True, **scope)


def test_manual_on_demand_build_selects_only_requested_model_and_profile(stage_repository: Path) -> None:
    _mark_on_demand(stage_repository)
    shutil.copytree(FIXTURE, stage_repository / "models" / "fixture_model")

    plan = _plan(
        stage_repository,
        None,
        model_ids=[PLAN_MODEL],
        profile_ids=["w16a16"],
        include_on_demand=True,
    )

    assert len(plan["compile"]["include"]) == 1
    entry = plan["compile"]["include"][0]
    assert (entry["model_id"], entry["build_profile_id"], entry["build_on_demand"]) == (
        PLAN_MODEL,
        "w16a16",
        True,
    )


def test_manual_on_demand_build_does_not_schedule_missing_benchmarks(stage_repository: Path) -> None:
    document = _published_catalog(stage_repository)
    _mark_on_demand(stage_repository)
    _edit(stage_repository, "scripts/performance.py")
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    plan = _plan(stage_repository, registry, model_ids=[PLAN_MODEL], profile_ids=["w16a16"], include_on_demand=True)
    assert plan["compile"] == {"include": []}
    assert plan["benchmark"] == {"include": []}


@pytest.mark.parametrize("incremental", [False, True])
def test_catalog_lists_unbuilt_on_demand_models_without_pending_builds(
    stage_repository: Path,
    incremental: bool,
) -> None:
    _mark_on_demand(stage_repository)

    document = build_catalog_snapshot(
        repository=stage_repository,
        branch=BRANCH,
        git_sha="b" * 40,
        incremental=incremental,
    )

    assert document["models"][0]["build_on_demand"] is True
    assert document["models"][0]["builds"] == []
    assert document["models"][0]["packages"] == []
    assert document.get("pending_builds", []) == []
    requirements = document["models"][0]["build_requirements"]
    matrix = build_matrix(
        load_models(stage_repository), [PLAN_MODEL], repository=stage_repository, compiler_version=COMPILER_VERSION
    )["include"]
    for entry in matrix:
        profile = requirements[entry["build_profile_id"]]
        invocation = next(item for item in profile["invocations"] if item["id"] == entry["compile_invocation_id"])
        assert invocation["compile_fingerprint"] == entry["compile_fingerprint"]
        assert invocation["component_ids"] == sorted(entry["component_ids"])
        assert profile["compiler_version"] == resolve_model_compiler(stage_repository)["version"]


@pytest.mark.parametrize("candidate_receipts", [False, True])
def test_catalog_keeps_approved_on_demand_builds_and_packages_after_input_changes(
    stage_repository: Path,
    tmp_path: Path,
    candidate_receipts: bool,
) -> None:
    previous = _published_catalog(stage_repository)
    approved = previous["models"][0]
    approved["builds"][0]["compiler_identity"] = "approved-compiler"
    approved["packages"] = [
        {
            "package_id": "default",
            "build_profile_id": "w16a16",
            "run_id": "approved-package",
            "artifact_sha256": "c" * 64,
            "size_bytes": 20,
            "package_fingerprint": "d" * 64,
            "component_run_ids": {"model": approved["builds"][0]["run_id"]},
            "layout": "deployment_files",
            "storage_backend": "huggingface",
            "deployment_size_bytes": 200,
            "file_count": 5,
        }
    ]
    _mark_on_demand(stage_repository)
    _edit(stage_repository, "scripts/compile.py")
    invocation = build_matrix(
        load_models(stage_repository),
        [PLAN_MODEL],
        ["w16a16"],
        repository=stage_repository,
        compiler_version=COMPILER_VERSION,
    )["include"][0]
    assert approved["builds"][0]["compile_fingerprint"] != invocation["compile_fingerprint"]
    selected_matrix = tmp_path / "selected.json"
    selected_matrix.write_text(json.dumps({"include": [invocation]}), encoding="utf-8")
    compiled_dir, package_dir = tmp_path / "compiled", tmp_path / "packages"
    if candidate_receipts:
        component = compiled_dir / PLAN_MODEL / "w16a16" / "model"
        component.mkdir(parents=True)
        (component / "registry-publication.json").write_text(
            json.dumps(
                {
                    "runs": [
                        {
                            "model_id": PLAN_MODEL,
                            "build_profile_id": "w16a16",
                            "component_id": "model",
                            "run_id": "candidate-compile",
                            "artifact_sha256": "e" * 64,
                            "compile_fingerprint": invocation["compile_fingerprint"],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        package = package_dir / PLAN_MODEL / "w16a16" / "packages" / "default"
        package.mkdir(parents=True)
        (package / "registry-publication.json").write_text(
            json.dumps(
                {
                    "packages": [
                        {
                            **approved["packages"][0],
                            "model_id": PLAN_MODEL,
                            "run_id": "candidate-package",
                            "manifest_sha256": "d" * 64,
                            "component_run_ids": {"model": "candidate-compile"},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    document = build_catalog_snapshot(
        repository=stage_repository,
        branch=BRANCH,
        git_sha="b" * 40,
        previous=previous,
        selected_matrix=selected_matrix,
        compiled_dir=compiled_dir,
        package_dir=package_dir,
        incremental=True,
    )

    assert document["models"][0]["builds"] == approved["builds"]
    assert document["models"][0]["packages"] == approved["packages"]
    assert document["pending_builds"] == []


UNLISTED_MODEL = "resnet_50_unlisted"
BOTH_MODELS = [PLAN_MODEL, UNLISTED_MODEL]


@pytest.fixture
def scoped_repository(stage_repository: Path) -> Path:
    """The stage repository with a second model that representative-models.yaml does not list."""
    models = stage_repository / "models"
    shutil.copytree(models / PLAN_MODEL, models / UNLISTED_MODEL)
    head = _commit(stage_repository)
    for base in ("develop", "release-1.0"):
        _git(stage_repository, "update-ref", f"refs/remotes/origin/{base}", head)
    return stage_repository


def _change(repository: Path, model_id: str, relative: str) -> str:
    """Commit a change to one file of a model folder and return the new revision."""
    path = repository / "models" / model_id / relative
    path.write_bytes(path.read_bytes() + b"\n# revised\n")
    return _commit(repository)


def _push_without_model_changes(repository: Path) -> str:
    """Commit a change outside every model folder and return the new revision."""
    (repository / "notes.txt").write_text("unrelated\n", encoding="utf-8")
    return _commit(repository)


def _planned_models(plan: dict) -> list[str]:
    return sorted({entry["model_id"] for stage in ("compile", "benchmark") for entry in plan[stage]["include"]})


def test_feature_branch_plans_the_representative_models(scoped_repository: Path) -> None:
    plan = _plan(scoped_repository, FakeRegistry({}, set()), base_branches=["develop"])

    assert _planned_models(plan) == [PLAN_MODEL]


@pytest.mark.parametrize(
    ("relative", "planned"),
    [
        ("model.yaml", BOTH_MODELS),
        ("scripts/compile.py", BOTH_MODELS),
        ("scripts/accuracy.py", BOTH_MODELS),
        ("README.md", [PLAN_MODEL]),
        ("hero.png", [PLAN_MODEL]),
        ("tests/tests.yaml", [PLAN_MODEL]),
    ],
)
def test_feature_branch_also_plans_a_model_whose_built_files_it_changed(
    scoped_repository: Path,
    relative: str,
    planned: list[str],
) -> None:
    _change(scoped_repository, UNLISTED_MODEL, relative)

    plan = _plan(scoped_repository, FakeRegistry({}, set()), base_branches=["develop"])

    assert _planned_models(plan) == planned


def test_feature_branch_ignores_scope_all(scoped_repository: Path) -> None:
    _write_representative_models(scoped_repository, PLAN_MODEL, scope="all")

    plan = _plan(scoped_repository, FakeRegistry({}, set()), base_branches=["develop"])

    assert _planned_models(plan) == [PLAN_MODEL]


def test_long_lived_branch_plans_the_models_changed_since_its_catalog(scoped_repository: Path) -> None:
    published = _git(scoped_repository, "rev-parse", "HEAD")
    catalog = _published_catalog(scoped_repository)
    changed = _change(scoped_repository, UNLISTED_MODEL, "scripts/compile.py")

    def plan(catalog_revision: str) -> dict:
        registry = FakeRegistry({"develop": catalog}, set(), revisions={"develop": catalog_revision})
        return _plan(scoped_repository, registry, branch="develop")

    assert _planned_models(plan(published)) == BOTH_MODELS
    # The run moved the catalog to its own commit before it compiled, and a rerun plans the same models.
    assert _planned_models(plan(changed)) == BOTH_MODELS
    _push_without_model_changes(scoped_repository)
    # The next push no longer sees the change, and the model keeps its previous build until scope `all`.
    assert _planned_models(plan(changed)) == [PLAN_MODEL]


@pytest.mark.parametrize(
    ("branch", "base_branches", "planned"),
    [
        ("develop", [], BOTH_MODELS),
        # A feature branch leaves the model to its base branch, which also measures the representative model.
        (BRANCH, ["develop"], []),
    ],
)
def test_long_lived_branch_plans_a_model_its_catalog_has_no_build_of(
    scoped_repository: Path,
    branch: str,
    base_branches: list[str],
    planned: list[str],
) -> None:
    """A compile that failed left no build, so the next push to the long-lived branch plans the model again."""
    catalog = _published_catalog(scoped_repository)
    catalog["models"] = [model for model in catalog["models"] if model["id"] != UNLISTED_MODEL]
    published = _git(scoped_repository, "rev-parse", "HEAD")
    _push_without_model_changes(scoped_repository)
    registry = FakeRegistry({"develop": catalog}, set(), revisions={"develop": published})

    plan = _plan(scoped_repository, registry, branch=branch, base_branches=base_branches)

    assert _planned_models(plan) == planned


@pytest.mark.parametrize(
    ("branch", "scope", "planned"),
    [
        ("develop", "representative", [PLAN_MODEL]),
        ("develop", "all", BOTH_MODELS),
        ("release-1.0", "all", BOTH_MODELS),
        ("main", "representative", BOTH_MODELS),
    ],
)
def test_only_main_and_scope_all_plan_every_model(
    scoped_repository: Path,
    branch: str,
    scope: str,
    planned: list[str],
) -> None:
    _write_representative_models(scoped_repository, PLAN_MODEL, scope=scope)

    plan = _plan(scoped_repository, FakeRegistry({}, set()), branch=branch)

    assert _planned_models(plan) == planned


@pytest.mark.parametrize(
    ("selection", "planned"),
    [
        ({"model_ids": [UNLISTED_MODEL]}, [UNLISTED_MODEL]),
        ({"force_rebuild_all": True}, BOTH_MODELS),
    ],
)
def test_run_that_names_its_models_or_forces_a_rebuild_plans_outside_the_list(
    scoped_repository: Path,
    selection: dict,
    planned: list[str],
) -> None:
    plan = _plan(scoped_repository, FakeRegistry({}, set()), base_branches=["develop"], **selection)

    assert _planned_models(plan) == planned


def test_feature_branch_compiles_a_changed_model_its_base_branch_lists_as_pending(scoped_repository: Path) -> None:
    """The base branch lists the stale build of a model it does not plan as pending, and never compiles it."""
    _change(scoped_repository, UNLISTED_MODEL, "scripts/compile.py")
    document = _published_catalog(scoped_repository)
    develop = copy.deepcopy(document)
    unlisted = next(model for model in develop["models"] if model["id"] == UNLISTED_MODEL)
    develop["pending_builds"] = [
        {
            "model_id": UNLISTED_MODEL,
            "build_profile_id": build["build_profile_id"],
            "compile_invocation_id": build["build_profile_id"],
            "component_ids": [build["component_id"]],
            "compile_fingerprint": build["compile_fingerprint"],
        }
        for build in unlisted["builds"]
    ]
    for build in unlisted["builds"]:
        build["compile_fingerprint"] = "0" * 64
    registry = FakeRegistry({"develop": develop}, _published_runs(document))

    plan = _plan(scoped_repository, registry, base_branches=["develop"])

    assert [(entry["model_id"], entry["build_profile_id"]) for entry in plan["compile"]["include"]] == [
        (UNLISTED_MODEL, "w16a16"),
        (UNLISTED_MODEL, "w8a16"),
        (UNLISTED_MODEL, "w8a8"),
    ]


def test_feature_branch_compiles_a_model_it_adds_to_the_list(scoped_repository: Path) -> None:
    """The base branch does not list the model yet, so it never compiles the build its catalog lists as pending."""
    document = _published_catalog(scoped_repository)
    develop = copy.deepcopy(document)
    unlisted = next(model for model in develop["models"] if model["id"] == UNLISTED_MODEL)
    develop["pending_builds"] = [
        {
            "model_id": UNLISTED_MODEL,
            "build_profile_id": build["build_profile_id"],
            "compile_invocation_id": build["build_profile_id"],
            "component_ids": [build["component_id"]],
            "compile_fingerprint": build["compile_fingerprint"],
        }
        for build in unlisted["builds"]
    ]
    for build in unlisted["builds"]:
        build["compile_fingerprint"] = "0" * 64
    _write_representative_models(scoped_repository, PLAN_MODEL, UNLISTED_MODEL)
    _commit(scoped_repository)
    registry = FakeRegistry({"develop": develop}, _published_runs(document))

    plan = _plan(scoped_repository, registry, base_branches=["develop"])

    assert {entry["model_id"] for entry in plan["compile"]["include"]} == {UNLISTED_MODEL}


def test_feature_branch_measures_a_changed_model_its_base_branch_did_not_measure(scoped_repository: Path) -> None:
    """The base branch records the benchmark fingerprints of every build, and measures only the models it plans."""
    _change(scoped_repository, UNLISTED_MODEL, "scripts/compile.py")
    document = _published_catalog(scoped_repository)
    registry = FakeRegistry({"develop": document}, set())

    plan = _plan(scoped_repository, registry, base_branches=["develop"])

    assert plan["compile"]["include"] == []
    assert _planned_models(plan) == [UNLISTED_MODEL]


def test_changed_models_are_the_declared_models_with_a_changed_file_in_their_folder(scoped_repository: Path) -> None:
    base = _git(scoped_repository, "rev-parse", "HEAD")
    models = scoped_repository / "models"
    (models / "notes.txt").write_text("not a model\n", encoding="utf-8")
    shutil.copytree(models / PLAN_MODEL, models / "removed")
    _commit(scoped_repository)
    shutil.rmtree(models / "removed")
    _change(scoped_repository, UNLISTED_MODEL, "scripts/performance.py")

    assert models_changed_since(scoped_repository, base, load_models(scoped_repository)) == {UNLISTED_MODEL}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"models": [PLAN_MODEL]}, "must hold exactly `scope` and `models`"),
        ({"scope": "some", "models": []}, "scope must be one of representative, all"),
        ({"scope": "all", "models": PLAN_MODEL}, "models must be a list of model IDs"),
        ({"scope": "all", "models": [PLAN_MODEL, PLAN_MODEL]}, f"lists a model more than once: {PLAN_MODEL}"),
        ({"scope": "all", "models": ["missing"]}, "lists unknown model id\\(s\\): missing"),
    ],
)
def test_representative_models_file_is_validated(stage_repository: Path, content: dict, message: str) -> None:
    (stage_repository / REPRESENTATIVE_MODELS_FILE).write_text(yaml.safe_dump(content), encoding="utf-8")

    with pytest.raises(ValidationError, match=message):
        load_representative_models(stage_repository, load_models(stage_repository))


def test_representative_models_file_rejects_an_on_demand_model(stage_repository: Path) -> None:
    _mark_on_demand(stage_repository)
    _write_representative_models(stage_repository, PLAN_MODEL)

    with pytest.raises(ValidationError, match=f"lists on-demand model\\(s\\), which no push builds: {PLAN_MODEL}"):
        load_representative_models(stage_repository, load_models(stage_repository))


@pytest.mark.parametrize("failing", ["/catalogs/current?", "/resolve?"])
def test_registry_failures_other_than_not_found_propagate(stage_repository: Path, failing: str) -> None:
    document = _published_catalog(stage_repository)
    registry = FakeRegistry({BRANCH: document}, _published_runs(document))
    original = registry.read

    def read(url: str) -> dict:
        if failing in url:
            raise RegistryPublicationError("public artifact registry HTTP 403 forbidden")
        return original(url)

    registry.read = read
    with pytest.raises(RegistryPublicationError, match="403 forbidden"):
        _plan(stage_repository, registry, base_branches=["develop"])
