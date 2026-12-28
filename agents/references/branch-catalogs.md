# Branch catalogs

How a branch's catalog is built from its own and its base branches' catalogs, which models
a push plans, what it compiles and benchmarks as a result, what a merge does, and how
concurrent pushes resolve.
Read it before you change `tools/model_registry/stage_plan.py` or `publish_catalog`, or
when a push compiled more or less than you expected. The catalog document itself is in
[publication](publication.md#catalog-snapshots).

## The model

Each environment has one registry. In it, every branch has its own catalog, keyed by Git
ref, and every run is shared by all branches. A catalog lists the builds a branch delivers
at one revision. It may list builds that another branch compiled.

`is_long_lived` in `stage_plan.py` splits branches in two kinds:

| Kind | Branches | Catalog sources |
| --- | --- | --- |
| long-lived | `develop`, `main`, `release-*`, `integration/*` | its own catalog only. On its first push, the closest base branch that has a catalog. |
| feature | every other branch | its own catalog, then each base branch's catalog, closest first |

`main` is the one exception. Customers read its catalog, so a new revision of `main` first
takes the builds `develop` finished ([merge into main](#merge-into-main)).

## Base branches

Git does not record which branch another was cut from. The `select` job therefore runs
`resolve-base` (`resolve_base_branches`), which works as follows:

- A `base_branch` dispatch input wins. The list is that one branch, which must exist on
  `origin`.
- Otherwise the candidates are `develop` and every `release-*` and `integration/*` branch
  on `origin` that shares history with the head. `main` keeps its own catalog but is never
  a resolved base.
- Candidates are ordered by distance from the merge base: the head's commits plus the
  candidate's commits, then fewer candidate commits, then `develop` first.
- A feature branch is never a candidate. A sibling that shares a commit would otherwise
  look closer than the branch both were cut from.

The list can be empty, for example on a push to `develop` with no release branch.

## The prior catalog

`read_catalog_sources` returns the source catalogs in priority order.
`merge_catalog_sources` combines them into one prior catalog. Each model build profile
takes its builds, packages, approved deployments, and benchmark fingerprints from one
source:

1. the first source whose builds carry every compile fingerprint the head declares for
   that profile
2. else the first source that lists the profile as pending at exactly those fingerprints
3. else the first source that has the profile at all

For a profile with an approved deployment, rule 1 compares the fingerprints in that
deployment's requirements, not the builds (`_carries_fingerprints`).

Rule 1 lets a feature branch that merged `develop` reuse both its own builds and the builds
`develop` recompiled. Rule 2 gives the branch the base branch's entry while the base branch
compiles, so the branch shows the base branch's previous build until its next push. Rule 3
keeps a profile's previous build and its benchmarks visible while the replacement compiles.

Two callers use the prior catalog. `plan_stages` decides against it, and `publish_catalog`
seeds a new catalog revision from it. Base branches seed a new revision only. Once the
branch's catalog is at the pushed revision, `publish_catalog` reads the branch's own
catalog alone.

## Which models a push plans

`representative-models.yaml` at the repository root names the models every push builds and
benchmarks. Each push therefore proves a change to shared code without rebuilding every
model. The file holds exactly two keys: `scope`, which is `representative` or `all`, and
`models`, a list of model IDs. No fingerprint reads it, so a change to it alone reruns no
stage. `load_representative_models` in `stage_plan.py` rejects any other key or scope, a
repeated ID, an unknown ID, and an on-demand model. `validate-models` and `plan-stages`
both call it.

`models_planned_by_push` selects the models of a run that names none:

| Branch | Models planned |
| --- | --- |
| `main` | Every model. It ignores the file. |
| `develop`, `release-*`, `integration/*`, with scope `all` | Every model. |
| the same branches, with scope `representative` | The listed models, plus the models changed since the commit of the branch's current catalog, plus each model with a build profile that catalog has no build of. A rerun of a commit the catalog is already at compares with the parent commit. Without a catalog, the listed models plus the models changed since the branch left its closest base branch. With neither, the listed models only. |
| feature | The listed models, plus the models changed since the branch left its closest base branch. It ignores scope `all`, because the commit that sets the scope reaches a long-lived branch through a pull request. |

- A changed model has a changed file under `models/<id>/` other than `README.md`,
  `hero.png`, and the entries of `tests/` (`models_changed_since`,
  `UNBUILT_MODEL_ENTRIES`). No compile or benchmark fingerprint reads those entries.
- A run that names `models` or sets `force_rebuild_all` plans what it selects, whatever
  the file says.
- No push plans an on-demand model ([on-demand builds](on-demand-builds.md)).
- Planning only selects models. A planned build compiles or benchmarks only as
  [the next section](#what-a-push-compiles-and-benchmarks) decides.

A model the run does not plan keeps its previous build and package in the branch catalog.
What the catalog shows for it depends on the input that changed (`build_catalog_snapshot`
in `registry.py`):

| Changed input | The catalog records | The browser shows |
| --- | --- | --- |
| a compile input | the build in `pending_builds`, with the previous build and its benchmark fingerprints | the previous build with its results |
| a benchmark input only | the current build with the head benchmark fingerprints, which no run carries | the current build and "Not measured at this revision" |

After a change to shared code, `develop` therefore lists pending builds that no job
compiles, or current builds without results, until a run plans those models.

A long-lived branch always plans a model its catalog has no build of, so a new model or a
compile that failed with no earlier build is built by the next push. Every automatic model
therefore has a build, which may be older than the head revision.

Four consequences follow:

- A pull request that changes a model outside the list still gets that model built on its
  branch, and again on `develop` after the merge. A pull request that changes only shared
  code builds only the listed models.
- On a long-lived branch, the next push compares with the new catalog revision and no
  longer sees an earlier change. A changed model outside the list whose compile failed
  keeps its earlier build, and is planned again only when its folder changes again or
  when the scope is `all`.
- To retry a failed or cancelled compile on a long-lived branch, re-run its run before
  another push moves the catalog. **Re-run failed jobs** reuses the first plan.
  **Re-run all jobs** plans again: `initialize-catalog` has moved the catalog to the run's
  commit, so `models_planned_by_push` compares with the parent commit and plans the models
  the first run planned. The parent is the previous push only for a push of one commit,
  which a squash merge is.
- A later run of a commit that already has a catalog cannot publish a build of a model
  the push did not plan, because a package cannot change within one catalog revision
  ([what is immutable](publication.md#what-is-immutable)). Building every model therefore
  takes a commit that sets `scope: all`, merged through a pull request. A release needs
  that step ([the merge check for main](ci-flow.md#the-merge-check-for-main)).

## What a push compiles and benchmarks

`plan_stages` walks every compile invocation of the models the run plans. It skips an
on-demand model unless the dispatch selected it ([on-demand builds](on-demand-builds.md)).

1. On a feature branch, it leaves a build to the closest base branch that has a catalog
   when that branch lists the model in its own `representative-models.yaml`
   (`_models_listed_on`) and its catalog lists the profile as pending at the head
   fingerprints. The base branch compiles and benchmarks it. The branch builds every other
   planned model itself, because the base branch may never plan that model. This includes a
   model the branch adds to the list.
2. It compiles a build when the prior catalog has no build of some component with the
   head compile fingerprint, or when the dispatch sets `force_rebuild_all`.
3. Otherwise the build is reused. For each stage the profile declares, the plan computes
   the benchmark fingerprint from the reused builds and queues the stage unless a result
   exists.

| Decision | Where it looks |
| --- | --- |
| compile | the builds in the prior catalog |
| benchmark | a completed run with the benchmark fingerprint, from any branch (`stage_run_exists`). For a model its closest base branch lists, a feature branch also accepts a fingerprint that the base branch's catalog records. |

A benchmark fingerprint names every component's compile run. It therefore matches only a
benchmark of the same build, and a lookup across branches is safe.

A forced rebuild ignores step 1 and the base branch's recorded fingerprints. Without a
registry reader (`plan-stages --offline`), every planned automatic build with a direct
source compiles. A selected model with a conversion source fails the plan, because
`plan_conversions` needs a reader and a registry client.

## Merge

A merge is a push to `develop`, which compares with its own catalog. Among the models the
push plans, builds whose compile fingerprint the merge changed compile again on `develop`,
and their benchmarks run again. The builds the feature branch compiled are not reused.

A feature branch that later merges `develop` does not repeat that work for a model
`develop` lists. It leaves to `develop` each such profile `develop` is compiling and
each such benchmark whose fingerprint `develop`'s catalog records.

## Merge into main

`main` ships what `develop` built and measured. On a push to `main`,
`read_default_branch_builds` reads `develop`'s catalog and returns each automatic build
profile that `develop` built at the head compile fingerprints. `plan_stages` and
`publish_catalog` put that source ahead of `main`'s own catalog, so:

- `main`'s catalog lists the compile runs `develop` measured. Its benchmark fingerprints
  equal `develop`'s, and the results `develop` published apply without a new measurement.
- `develop`'s builds win even when `main` holds its own builds of the same fingerprints.
  A benchmark fingerprint names the compile runs, so `main`'s own builds would have no
  results.
- `main` compiles a profile that `develop` has not built at the head fingerprints. It
  never waits for `develop`.
- An on-demand profile keeps `main`'s own entry. The registry rejects a snapshot that
  replaces the builds of a profile promoted on that branch, and `develop`'s catalog holds
  builds that `main`'s promotion does not name.
- Both callers take `develop`'s builds for a new revision only, like every base branch.
  A second run of the same commit keeps the builds its first snapshot listed.
- The plan and the publication each read `develop`'s catalog. A build stays in the
  source while `develop` compiles its replacement, so a push to `develop` between the
  two reads changes nothing. If `develop` finishes that replacement between them,
  `main`'s snapshot can list the profile as pending with no job compiling it. Re-run
  the orchestrator on `main` to compile it.

A merge therefore changes customers' view only when `develop` is complete at the merged
commit. The `main-merge` job of `Target Branch Checks` checks that on every pull request
into `main` ([CI flow](ci-flow.md#the-merge-check-for-main)).

## Concurrent pushes

[Concurrency and cancellation](ci-flow.md#concurrency-and-cancellation) says which run
waits, cancels, or runs beside another. This section owns what that does to the catalog.

- A push run that a newer push cancels, on a branch other than `develop` and `main`, leaves
  the builds and benchmark runs it published. The next run plans the builds left pending
  and the benchmarks without a completed run, for the models it plans.
- A manual dispatch runs beside a waiting or running push run of the same ref, and a
  dispatch that names no profile or component publishes the catalog at its commit. On
  `develop` it can do so only as the next item describes. A benchmark stage job that stages
  from its own branch's catalog requires that catalog's `catalog_revision` to equal the
  job's source commit (`stage_catalog_build` in `registry.py`). When the two runs are at
  different commits and either one publishes the catalog, the other run's later stage jobs
  therefore stop with `current catalog does not match the requested catalog revision`. The
  next run that plans the model plans each benchmark that still has no completed run.
- On `develop`, only a run at the branch's current tip can move the catalog to its commit
  (`require_catalog_head` in `registry.py`), whether a push, a dispatch, or a re-run started
  it. When `develop` advances before a run's `initialize-catalog` job, that job fails with
  `refusing to initialize the develop catalog` and the run compiles nothing. Do not re-run
  it. Use the orchestrator run of the latest `develop` commit, or dispatch the orchestrator
  on `develop` when that commit has no run. A run whose commit the catalog already holds
  skips the check, so it keeps publishing its builds and benchmarks after `develop`
  advances, until a newer run moves the catalog. Its later catalog writes are then refused
  too. Other branches have no such check.
- The builds of one run publish in parallel, each on its own. Every catalog write is a
  compare-and-swap that re-reads the catalog on a conflict
  ([catalog snapshots](publication.md#catalog-snapshots)).
- A base branch that changes during a run does not alter the branch's revision. After
  initialization the branch reads only its own catalog, and its pending list can only
  shrink (`_remaining_pending_builds`).

## What the model browser shows

The customer browser reads one branch's published snapshot once: Main's in production, or the
deployed branch's in a staging preview. The developer
browser renders the selected branch's snapshot while the branch's compile and
package lists load. Each browser saves the definitions and taxonomy locally for
repeat visits.

`branchModels` in `artifact-browser/branch-builds.js` assembles the view:

- It lists published builds, including inherited ones. A deployment selection
  replaces its profile's builds and packages
  (`deploymentCatalog`, [on-demand builds](on-demand-builds.md)).
- The developer view can overlay a newer completed build compiled on the
  selected branch when both builds' ages are known. It also shows completed
  builds for declared pending profiles. The customer view shows what the
  snapshot publishes.
- The developer view looks up missing exact run IDs in batches of up to 40.
  The run identifies its build's source branch, commit, and compiler. Without
  that data, the catalog can still show the published build, and a compiler
  filter only matches builds with a known compiler.
- A profile keeps its benchmark fingerprints only while the view shows the
  catalog's own build. A package must match every shown component's run ID.

## Design decisions

| Decision | Why |
| --- | --- |
| Catalogs are per branch and runs are shared. | A branch can deliver a build it did not compile, and a new branch needs no copy of anything. |
| The compile decision reads the catalog, and the benchmark decision reads runs. | The catalog pins which compile runs a branch delivers. A benchmark fingerprint already names those runs, so any matching run is a result for the same build. |
| A long-lived branch reads only its own catalog. | A merge recompiles what it changed, so every automatic build `develop` delivers comes from a `develop` run. |
| `main` takes `develop`'s finished automatic builds first. | Customers read `main`. Compiling and measuring every model again after each merge left it without results for about a day. |
| `main` never waits for a build `develop` is compiling. | A pending entry on `main` that only `develop` can finish would stay if `develop` moved on. |
| A push plans the representative models and the models its branch changed. | A change to shared code is proven on each push, and the commit that sets `scope: all` builds every other model once. |
| A long-lived branch plans a model its catalog has no build of. | Every automatic model has a build to show and download, even when a compile failed or the model is new. |
| A feature branch leaves the pending profiles and recorded benchmarks of the models its closest base branch lists to that branch. | The work a merge started on `develop` is not repeated on each branch that merges `develop`. The base branch may never plan another model, so the branch builds that one itself. |
| Feature branches are never base branches. | Graph distance cannot tell a sibling from the branch both were cut from. |
| Base branches seed a new revision only. | During a revision, a base branch could otherwise restore a package the revision withheld, or replace a published one when the base branch finishes rebuilding first. |
| A pending profile keeps its prior build. | The model stays visible, with its benchmarks, until a run builds the replacement. |
| Packages are immutable within a revision. | A forced rebuild of a published package needs a new commit ([forced rebuilds](publication.md#forced-rebuilds)). |
| Catalog writes are compare-and-swap with a re-read. | Each build publishes as soon as it is done. A publisher that loses adds its build to the winner's catalog. |
