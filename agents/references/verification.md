# Pre-push and PR verification

Run this checklist before pushing a branch or opening a pull request so local tests pass,
critical Vulcan and Model Browser APIs stay intact, previous production releases keep
working, nothing blocks a `develop` to `main` merge, and every visible Model Browser change
looks clean and consistent. Report the outcome in the pull request description's
`Verification:` line
([`models-write-pr-description`](../skills/models-write-pr-description/SKILL.md)).

## Contents

1. [Local tests and validation](#1-local-tests-and-validation)
2. [Critical APIs and previous-production compatibility](#2-critical-apis-and-previous-production-compatibility)
3. [Production safety and `develop` to `main` merge impact](#3-production-safety-and-develop-to-main-merge-impact)
4. [Model Browser visual check](#4-model-browser-visual-check)
5. [Record verification in the pull request description](#5-record-verification-in-the-pull-request-description)

## 1. Local tests and validation

Run the repository checks that cover your change locally and confirm they pass:

- Ruff lint and Python formatting: `ruff check .` and `python scripts/check_python_format.py`
  ([check Python formatting](../../docs/local-development.md#check-python-formatting)).
- Host tests: `python -m pytest` (run targeted suites plus `tests/test_docs.py` and
  `tests/test_model_tests.py` while iterating, and the full suite before opening the PR).
- Metadata validation: `model-registry validate models/<model_id>` for changed models, and
  `model-registry validate-models --repository .` when datasets, taxonomies, or shared
  tooling change.
- Browser and portal checks: when editing `artifact-browser/` or `website/`, run the build
  and Chromium smoke checks in
  [checks before a push](../../artifact-browser/README.md#checks-before-a-push).
- Model stages: for a changed model or benchmark, follow the local compile and DevKit steps
  in [`models-add-model`](../skills/models-add-model/SKILL.md) and list any stage not run
  under `Not verified`.

## 2. Critical APIs and previous-production compatibility

Verify that the change does not break any critical API powering the Model Browser, CI, or
`sima-cli`, and does not break previous production releases (already-published `main`
catalogs, older run reports, the live customer browser, or installed `sima-cli` versions).
The full endpoint table lives in [registry API](registry-api.md#endpoints).

**Critical APIs to keep intact:**

| Layer | Critical endpoints or contracts | Primary consumers |
| --- | --- | --- |
| Vulcan public read API | `GET {repo}/catalogs/current?git_ref=`, `GET {repo}/catalogs/{revision}`, `GET {repo}/resolve?run_type=&fingerprint=`, `GET {repo}/runs`, `GET {repo}/branches`, `GET {repo}/models/filters` | `artifact-browser/api.js`, `plan-stages`, `check-main-merge`, `sima-cli` |
| Vulcan run and artifact read API | `GET /v1/runs/{id}`, `/provenance`, `/test-results`, `/artifacts/{name}`, `/artifacts/{name}/content` | `artifact-browser/api.js`, `stage-registry-build`, `download-build`, `publish-catalog` |
| Vulcan signed write and lifecycle API | `POST /v1/runs` (+ `PUT /parameters`, `/inputs/{name}`, `/artifacts/{name}`, `/test-results/{suite}/{name}`, `POST /measurements/batch`, `POST /finalize`), `POST {repo}/catalogs/{revision}/snapshots`, `POST {repo}/catalog-selections`, `POST {repo}/deployments` and `branch-deployments`, `POST {repo}/promotions` (`approve`, `reject`, `cancel`, `withdraw`), `POST {repo}/branches/{purge,restore}` | `registry.py`, `report_publication.py`, `candidates.py`, `scripts/model_promotion.py`, `model-branch-lifecycle.yml` |
| Static portal contracts | `dataset-names.json`, `reference-metrics.json`, `example-apps.json`, `artifact-browser/licenses.json`, `schemas/model-report.schema.json` (version 1) | `artifact-browser/api.js`, `artifact-browser/model-report.js`, `website/scripts/assemble-portal.mjs` |
| Customer download contract | Published catalog snapshot fields, package artifact layout, deployment manifest, and `license.downloadable` | `sima-cli` ([publication and approval](../rules.md#publication-and-approval)) |

`{repo}` is `/v1/repositories/sima-neat/models`.

Check every contract your diff touches:

- Confirm request paths, parameter names, idempotency step names, and response parsing still
  match the Vulcan API and have test coverage (`tests/test_registry.py`,
  `tests/test_browser_deploy_workflow.py`, `tests/test_artifact_browser.py`).
- Confirm the browser and tooling still read older `main` catalogs and older report versions
  (for example, `fp32_baseline` alongside `baseline`, or absent optional fields).
- If a change could break a previous production release, a deployed Model Browser, an
  installed `sima-cli`, or a critical Vulcan API, **flag it explicitly as `High risk` under
  `## Risk` in the pull request description**, naming what breaks, who is affected, and the
  rollout or migration plan.

## 3. Production safety and `develop` to `main` merge impact

Check the change against [the merge check for `main`](ci-flow.md#the-merge-check-for-main)
and [branch catalogs](branch-catalogs.md) so merging into `develop` will not block or put
production at risk:

- **Reruns and pending builds.** Trace every invalidated fingerprint with
  [`rules.md` "Stages and fingerprints"](../rules.md#stages-and-fingerprints) and
  [which models a push plans](branch-catalogs.md#which-models-a-push-plans). If a shared
  file invalidates unchanged non-representative models, note in the PR description that those
  builds stay pending until a `scope: all` run completes on `develop` before merging to
  `main`.
- **No `[skip ci]` on merged commits.** Do not carry `[skip ci]` into a commit or squash
  merge message on `develop`, because skipping `develop`'s orchestrator leaves its catalog
  behind head and fails `main-merge`.
- **Promoted on-demand profiles.** Confirm the change does not delete, rename, or remove
  `build-on-demand: true` from a promoted profile without planning the required withdrawal
  ([when a promoted profile leaves `model.yaml`](promotion-operations.md#when-a-promoted-profile-leaves-modelyaml)).
- **Accuracy reference gates.** Confirm no declared profile fails the 8% reference drop
  check. When `run_tests: false` disables automated checks, compare measured accuracy against
  its reference score by hand before merging.

## 4. Model Browser visual check

Run this check whenever a change affects anything the Model Browser displays. That includes
not only `artifact-browser/` and `website/`, but also `datasets/*.yaml` (dataset display
names and required metrics), `reference_metrics`, `model.yaml` (names, descriptions, build
profiles, datasets, licenses), `tools/model_report/metrics.json`, and a model's `README.md`
or `hero.png`:

1. Start the local preview from this checkout:

   ```bash
   python3 artifact-browser/preview.py
   ```

   The local preview serves this checkout's own `dataset-names.json`, `reference-metrics.json`,
   and catalog rather than `develop`'s published bundle, so it shows what the page will look
   like once merged.
2. Open every affected page (catalog, model detail page, Compare, or download dialog) and
   take screenshots.
3. Inspect each screenshot for:
   - **Consistency:** symmetric naming across sibling datasets, languages, and build profiles
     (for example, `FLEURS English` beside `FLEURS Japanese`), consistent units, and baseline
     diffs on every row that has a reference.
   - **Cleanliness:** no raw fallback IDs, broken alignment, clipped text, duplicate labels,
     or stray empty sections.
   - **Readability:** clear headings, scannable tables, sensible `—` placeholders for
     unavailable metrics, and legible numbers.
4. Fix any visual or naming issue you find and re-capture until clean. When editing
   `artifact-browser/` or `website/`, also check both `customer` and `developer` views as
   [model browser code](model-browser.md) and
   [checks before a push](../../artifact-browser/README.md#checks-before-a-push) require.

## 5. Record verification in the pull request description

In every pull request description, include a `Verification:` line confirming that this
checklist ran and stating what it verified:

- Which local tests and validations passed.
- That critical Vulcan and Model Browser APIs, previous-production compatibility, and
  `develop` to `main` merge safety were checked (with any breakage risk flagged as
  `High risk` under `## Risk`).
- That affected Model Browser pages were checked locally via `artifact-browser/preview.py`
  screenshots and confirmed consistent, clean, and readable (or `UI preview: not applicable`
  when nothing rendered by the browser changed).
