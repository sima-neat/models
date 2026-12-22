# Verify a change

What every change must meet before review, and how to show it. Read
[the acceptance bar](#the-acceptance-bar) and [check the impact](#1-check-the-impact) before
you edit. Work through the rest after the last edit and after any compile or DevKit run the
change needs.

## Contents

- [The acceptance bar](#the-acceptance-bar)
- [1. Check the impact](#1-check-the-impact)
- [2. Run the host checks](#2-run-the-host-checks)
- [3. Check readers of published data](#3-check-readers-of-published-data)
- [4. Inspect what the browser shows](#4-inspect-what-the-browser-shows)
- [5. Report the result](#5-report-the-result)

## The acceptance bar

The criteria are fixed before the work starts. Judgment decides whether the evidence meets a
criterion. It never decides whether the criterion counts. This holds for every repository
skill, in each step's "done when" and in the tables below.

- Give each criterion one result: **pass**, **fail**, **not verified**, or **not applicable**
  with the reason. "Mostly", "minor", and "good enough" are a fail.
- A pass names what you inspected and what you saw. "UI checked and consistent" is not
  evidence and counts as not verified.
- Fix a fail and repeat the check. Neither the author nor the reviewer can waive it. Only two
  fails may remain:
  - **On the target branch too.** You ran the same check on the unchanged target branch and saw
    the same fault. Name the fault, its cause, and that run under `Risk`.
  - **Accepted by the user.** The change cannot fix it, so you stopped and asked, and the user
    accepted it. Record the fault and that decision under `Risk`.
- A check you can run here is never left as not verified. Evidence that only CI, a DevKit, or
  the release can supply goes under `Not verified` with the venue that supplies it.
- When a criterion looks wrong, apply it as written and propose the correction with evidence.
  A change never lowers the bar it is judged by.

| Area | Passes only when |
|---|---|
| Impact | every changed file maps to the stages, models, and pages it affects, and the user approved each rerun of a model the change is not about |
| Host checks | every command in step 2 that applies exited 0. Each skipped or deselected test the change relies on is named |
| Published data | every reader of a changed field, endpoint, or file accepts both the new form and the form already published |
| Browser | every criterion in step 4 passes on every affected page |
| Report | every claim in the description names its evidence, and nothing unobserved reads as passed |

## 1. Check the impact

Do this before the first edit, and repeat it on the final diff.

1. List the files the change touches, with their [change map](../change-map.md) rows.
2. Find the stages they rerun with
   [what a change reruns](../../docs/adding-a-model.md#9-know-what-a-change-reruns). When a
   shared input reruns other models, follow
   [`rules.md` "Before a push"](../rules.md#before-a-push) before you edit it.
3. Keep three things apart: the fingerprints the change invalidates, the builds
   [this push plans](branch-catalogs.md#which-models-a-push-plans), and the builds that stay
   pending until `develop` runs with `scope: all`.
4. When the change removes, renames, or stops building an on-demand profile, check
   [whether it is promoted](promotion-operations.md#when-a-promoted-profile-leaves-modelyaml).

Separate a problem the change introduces from one the base already has. Name both, and
charge only the first to the change. A feature branch cannot prove that `develop` is ready
for `main`. [The merge check for main](ci-flow.md#the-merge-check-for-main) decides that on
the real merge result, so report it as not verified.

## 2. Run the host checks

Compare with the branch the pull request targets. These commands use `origin/develop`:

| When the change touches | Run |
|---|---|
| anything | `ruff check .`, `python scripts/check_python_format.py origin/develop`, and `python -m pytest` |
| one model | `model-registry validate models/<model_id>` |
| `datasets/`, the taxonomy, a schema, or shared tooling | `model-registry validate-models --repository .` |
| `artifact-browser/`, `website/`, or `docs/` | the build, module, and Chromium [checks before a push](../../artifact-browser/README.md#checks-before-a-push) |
| a model's stage | the local compile and DevKit steps of [`models-add-model`](../skills/models-add-model/SKILL.md) |

A green exit code can hide a check that did not run. Plain `pytest` deselects tests that need
stage outputs, and `scripts/run_model_tests.sh` exits 0 when `run_tests: false` skips the
stage. Keep host tests, a replay of a saved report, and a fresh DevKit run as separate results.
Some workflow tests need Linux tools, such as `flock`, and fail on macOS. Run a failing test on the
target branch too before you call it unrelated.

## 3. Check readers of published data

This applies when the change alters a registry request, a catalog or report field, a file the
portal ships, or a package's layout.

1. Find the readers in the [registry API endpoints](registry-api.md#endpoints), the
   [catalog tables](publication.md#catalog-snapshots), and the
   [`sima-cli` check](../rules.md#publication-and-approval).
2. Run each affected reader's tests against the published form and the new form. For example,
   the browser reads `fp32_baseline` from older catalogs and `baseline` from newer ones.
3. When a published release, the deployed browser, or an installed `sima-cli` would break,
   add a `High risk` line under `Risk`: what breaks, for whom, and the migration.

## 4. Inspect what the browser shows

This applies when a visitor could see a difference. Besides `artifact-browser/` and
`website/`, that covers `datasets/*.yaml`, a model's `model.yaml`, `README.md`, and
`hero.png`, the taxonomy, `tools/model_report/metrics.json`, and `docs/`. No fingerprint
reads most of these, so a change that reruns nothing can still break a page.

1. Start the preview with `python artifact-browser/preview.py`, and open every affected page.
   A model page is `/?model=<model_id>&variant=<build_profile>`. For a change to portal code,
   build the portal and add `--root website/portal-build`.
2. Capture each page at 390, 768, and 1440 pixels, in light and dark. When the change touches
   what an audience sees, also set `MODEL_BROWSER_UI_MODE=customer`.
3. Look at every capture and judge each criterion below.
4. Fix each fail, capture the page again, and repeat until every criterion passes.

| Criterion | Passes only when | Fails, for example |
|---|---|---|
| `names` | every model, dataset, metric, and profile shows its display name, and siblings are named the same way. Two variants that share a display name show their `model.yaml` names | `fleurs-ja-jp test` beside `FLEURS English` |
| `values` | every score has its unit, direction, and samples, and its difference when the model has a measured baseline for that dataset and metric. A value nobody measured reads `—` or says so in words | a score without its baseline difference, or an empty cell |
| `meaning` | a reader who sees only this page draws no wrong conclusion about what was measured, on what, or against what | a sampled score that reads as full coverage |
| `layout` | no text is cut off, overlapped, or split inside a number, and the page does not scroll sideways, at every width and in both themes | a table that fits at 1440 and overflows at 768 |
| `design` | the page follows [DESIGN.md](../../artifact-browser/DESIGN.md) and looks like its unchanged siblings | a second kind of expand control |
| `audience` | the customer view shows nothing [the developer view reserves](model-browser.md#customer-view-and-developer-view) | a rail reading in the customer view |

The preview generates its measurements, so it proves how a page renders and nothing about a
model's results or the live registry. Published scores are never shown, so a model with only
a published score correctly has no difference.

## 5. Report the result

Write these parts of the description with
[`models-write-pr-description`](../skills/models-write-pr-description/SKILL.md):

- **`Verification:`** what you inspected and what you saw. State the pages, widths, themes, and
  audiences, or why no page changed.
- **`Not verified`:** each criterion without evidence, the reason, and the venue that can
  supply it.
- **`High risk`:** only when step 3 found a break.

| Verdict | `Verification:` line |
|---|---|
| Rejected | UI checked and confirmed consistent. |
| Accepted | Inspected the Nemotron 320 ms accuracy table at 390, 768, and 1440 pixels in both themes. The English and Japanese FLEURS rows are named alike, Japanese shows CER with its baseline difference and `—` for WER, and nothing is clipped. |
