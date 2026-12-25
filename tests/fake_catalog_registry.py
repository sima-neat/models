"""A stand-in for the registry's catalog endpoints that rejects the snapshots the registry rejects.

A test that publishes through it fails when the publisher reorders the pending builds, drops an approved profile,
or changes a published build or package. A `request` that always answers "stored" hides each of those faults until
a run on GitHub.
"""

from __future__ import annotations

import copy
from typing import Any
from urllib.parse import parse_qs, urlsplit

from model_registry.registry import SERVER_OWNED_SELECTIONS, RegistryPublicationError, canonical_sha256

# What a progress snapshot may change in a model's entry. The rest belongs to the Git revision.
PROGRESS_FIELDS = {"builds", "packages", "benchmark_fingerprints"}


def rejection(code: str, message: str) -> RegistryPublicationError:
    return RegistryPublicationError(f"POST: artifact registry HTTP 409 {code}: {message}")


def by_profile(entry: dict[str, Any], field: str, name: str) -> dict[tuple[str, str], dict[str, Any]]:
    """An entry's builds or packages, by build profile and component or package."""
    return {(item["build_profile_id"], item[name]): item for item in entry.get(field, [])}


def profile_outputs(entry: dict[str, Any], profile_id: str) -> list[dict[str, Any]]:
    return [
        item
        for field in ("builds", "packages")
        for item in entry.get(field, [])
        if item["build_profile_id"] == profile_id
    ]


class FakeCatalogRegistry:
    """Holds one current catalog per branch. `catalogs` maps each branch to its catalog's revision and document.

    `read` and `request` have the signatures `publish_catalog` expects. `posts` lists the body and idempotency key
    of each snapshot a publisher sent, whether or not it was accepted.
    """

    def __init__(self, catalogs: dict[str, tuple[str, dict[str, Any]]] | None = None) -> None:
        self.records: dict[str, dict[str, Any]] = {}
        self.posts: list[tuple[dict[str, Any], str]] = []
        for branch, (revision, document) in (catalogs or {}).items():
            self.store(branch, revision, document)

    def store(self, branch: str, revision: str, document: dict[str, Any]) -> None:
        document = copy.deepcopy(document)
        self.records[f"refs/heads/{branch}"] = {
            "catalog_revision": revision,
            "canonical_sha256": canonical_sha256(document),
            "document": document,
        }

    def document(self, branch: str) -> dict[str, Any]:
        return self.records[f"refs/heads/{branch}"]["document"]

    def read(self, url: str) -> dict[str, Any]:
        (git_ref,) = parse_qs(urlsplit(url).query)["git_ref"]
        if git_ref not in self.records:
            raise RegistryPublicationError("public artifact registry HTTP 404 catalog_not_found")
        return {"catalog": copy.deepcopy(self.records[git_ref])}

    def request(self, method: str, path: str, body: dict[str, Any], key: str) -> dict[str, Any]:
        self.posts.append((copy.deepcopy(body), key))
        revision = path.split("/catalogs/")[1].removesuffix("/snapshots")
        document = copy.deepcopy(body["catalog"])
        current = self.records.get(document["git_ref"])
        if body["previous_snapshot"] != (current["canonical_sha256"] if current else None):
            raise rejection("catalog_snapshot_conflict", "the branch has a newer catalog")

        continuing = current is not None and current["catalog_revision"] == revision
        self._keep_approved_profiles(current["document"] if current else {"models": []}, document)
        if continuing:
            self._check_progress(current["document"], document)
        elif not body["initialize"]:
            raise rejection("catalog_plan_conflict", "this revision has no catalog yet")

        self.store(document["git_ref"].removeprefix("refs/heads/"), revision, document)
        return {"stored": True}

    @staticmethod
    def _keep_approved_profiles(prior: dict[str, Any], document: dict[str, Any]) -> None:
        """Only a promotion or a withdrawal changes a selected profile, so a snapshot leaves each one as it is."""
        previous = {entry["id"]: entry for entry in prior["models"]}
        entries = {entry["id"]: entry for entry in document["models"]}
        for model_id in previous.keys() | entries.keys():
            before, entry = previous.get(model_id, {}), entries.get(model_id, {})
            for field in SERVER_OWNED_SELECTIONS:
                selected = before.get(field, {})
                if entry.get(field, selected) != selected:
                    raise rejection("approved_selection_conflict", f"{model_id}: the registry owns its selections")
                for profile_id in selected:
                    if not entry.get("build_on_demand") or profile_id not in entry.get("build_requirements", {}):
                        raise rejection("approved_selection_conflict", f"{model_id}/{profile_id}: it is gone")
                    if profile_outputs(before, profile_id) != profile_outputs(entry, profile_id):
                        raise rejection("approved_selection_conflict", f"{model_id}/{profile_id}: its outputs changed")
                if selected:
                    entry[field] = selected

    @staticmethod
    def _check_progress(prior: dict[str, Any], document: dict[str, Any]) -> None:
        """Within a revision, a snapshot may only add the builds the revision planned and their packages."""
        before = {entry["id"]: entry for entry in prior["models"]}
        after = {entry["id"]: entry for entry in document["models"]}
        metadata = [
            {
                model_id: {key: value for key, value in entry.items() if key not in PROGRESS_FIELDS}
                for model_id, entry in entries.items()
            }
            for entries in (before, after)
        ]
        if metadata[0] != metadata[1]:
            raise rejection("catalog_plan_conflict", "Model metadata cannot change within a revision")

        for model_id, previous in before.items():
            packages = by_profile(after[model_id], "packages", "package_id")
            if any(packages.get(key) != item for key, item in by_profile(previous, "packages", "package_id").items()):
                raise rejection("catalog_plan_conflict", f"{model_id}: a published package changed")
            if by_profile(previous, "builds", "component_id").keys() - by_profile(
                after[model_id], "builds", "component_id"
            ):
                raise rejection("catalog_plan_conflict", f"{model_id}: a published build is gone")

        # The list is compared in order, so a publisher that sorts it is rejected.
        if "pending_builds" in prior:
            remaining = []
            for pending in prior["pending_builds"]:
                builds = by_profile(after[pending["model_id"]], "builds", "component_id")
                fingerprints = {
                    builds.get((pending["build_profile_id"], component), {}).get("compile_fingerprint")
                    for component in pending["component_ids"]
                }
                if fingerprints != {pending["compile_fingerprint"]}:
                    remaining.append(pending)
            if document["pending_builds"] != remaining:
                raise rejection("catalog_plan_conflict", "the pending list changed beyond the published builds")
