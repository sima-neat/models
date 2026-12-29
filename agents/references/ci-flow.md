# CI flow

Every workflow in `.github/workflows/`, job by job: what triggers it, what each job runs,
which environment it targets, and which jobs hold credentials. Read it before you change a
workflow, diagnose a run, or reason about what a push will do. What the jobs write to the
registry is in [publication](publication.md). How a branch's catalog decides what compiles
is in [branch catalogs](branch-catalogs.md).

## Workflows

| Workflow | File | Trigger | Does |
| --- | --- | --- | --- |
| Target Branch Checks | `target-branch-checks.yml` | pull request | Lints, checks Python formatting, tests, builds the author package, and checks the model browser. |
| PR Sanitization | `pr-sanitization.yml` | pull request opened, edited, reopened, or updated | Calls the `pr-sanitization.yml` workflow of `sima-neat/.github`. What it checks is defined there. |
| Vulcan Model Orchestrator | `vulcan-model-orchestrator.yml` | every push, manual dispatch | Plans, compiles, benchmarks, and publishes the branch catalog. On `main` it also publishes the selection. Only the first attempt of a production push to `main` deploys the customer browser. |
| Vulcan Model Compile Batch | `vulcan-model-compile-batch.yml` | called by the orchestrator | Calls the compile workflow once per build of one batch ([matrix batches](#matrix-batches)). |
| Vulcan Model Compile | `vulcan-model-compile.yml` | called by the compile batch | Compiles, tests, publishes, and benchmarks one build. |
| Vulcan Model Benchmark Batch | `vulcan-model-benchmark-batch.yml` | called by the orchestrator | Calls the benchmark workflow once per reused build of one batch ([matrix batches](#matrix-batches)). |
| Vulcan Model Benchmarking | `vulcan-model-benchmarking.yml` | called by the compile workflow and the benchmark batch, manual dispatch | Runs the requested stages of one build on a DevKit and publishes each report. |
| Vulcan Model Reference Accuracy | `vulcan-model-reference-accuracy.yml` | manual dispatch | Checks the datasets, validates the inputs, or scores one source model on a GPU. |
| Vulcan Model Convert | `vulcan-model-convert.yml` | manual dispatch | Converts one model and publishes the bundle. |
| Build and Publish Model Registry | `vulcan-model-registry.yml` | push that changes tooling, models, schemas, tests, or workflows, manual dispatch | Builds and publishes the author package. |
| Model Registry Package | `model-registry-package.yml` | called | Lints, tests, and builds the author package. Publishes nothing. |
| Main Merge Check | `main-merge-check.yml` | called | Checks that a merge into `main` changes nothing customers see. Publishes nothing. |
| Developer Docs Validation | `developer-docs.yml` | called, manual dispatch | Builds and smoke-tests the portal. |
| Deploy Model Browser & Docs | `deploy-model-browser.yml` | manual dispatch | Publishes the portal to staging or production after an owner approves, for a browser fix between releases. |
| Model branch lifecycle | `model-branch-lifecycle.yml` | branch created or deleted, manual dispatch | Cancels a deleted branch's runs and purges or restores its registry state. |
| Vulcan Model Registry State | `vulcan-model-state.yml` | push to `main` that changes `state.json`, the workflow, or its script, manual dispatch | Publishes `state.json`. |
| Promote model | `model-promotion.yml` | manual dispatch | [Promotion operations](promotion-operations.md) |
| Publish Main model metadata | `model-main-catalog.yml` | manual dispatch | [Promotion operations](promotion-operations.md) |
| Issue Triage | `issue-triage.yml` | issue opened, edited, or reopened, manual dispatch | Calls the `reusable-issue-triage.yml` workflow of `sima-neat/.github`, which labels and comments on the issue. [Issue triage](#issue-triage) |

## Pull request checks

`Target Branch Checks` runs on GitHub-hosted runners with `contents: read` and no secrets.

| Job | Calls | Runs |
| --- | --- | --- |
| `package` | `model-registry-package.yml`, job `build` | `ruff check .`, `scripts/check_python_format.py`, `python -m pytest -n auto` (one worker per runner core), a collect-only pass over every model's stage-output tests, `packaging/model-registry/build.sh`, and `verify_package.sh` |
| `portal` | `developer-docs.yml`, job `build` | `npm ci`, the TypeScript check, `npm run build:portal`, `node --test tests/browser/*.test.mjs`, and the Chromium smoke test |
| `main-merge` | `main-merge-check.yml`, job `check`, only when the base branch is `main` | `scripts/check_main_merge.sh` with the pull request's head commit, then `scripts/check_onnx_regressions.py --all-onnx --branch develop --sha "$HEAD_SHA"` |

On pull requests, the [formatting check](../../docs/local-development.md#check-python-formatting)
compares the merge result with the pull request's base SHA. Ruff marks the files and
lines that need formatting on GitHub.

A passing pull request shows that the definitions validate, the host tests pass, and the
package and portal build. It compiles nothing, verifies no MPK, and measures nothing.

### The merge check for main

`main` takes its builds and results from `develop`
([merge into main](branch-catalogs.md#merge-into-main)). The `main-merge` job therefore
fails a pull request into `main` when the merge would make `main` compile, show fewer
results, promote a build without results, or keep a promoted build of a profile that no
longer builds on demand. It runs `model-registry check-main-merge`
(`find_main_merge_blockers` in `stage_plan.py`), which reads the production registry
without credentials and prints one line for each of these blockers:

1. The merge result differs from the pull request's head. `main` has a change that
   `develop` lacks, so its compile or benchmark fingerprints could differ from `develop`'s.
2. `develop`'s catalog is not at the head commit. The orchestrator run of that commit has
   not published yet, or the commit skipped CI.
3. `develop`'s catalog lists a pending build: one whose compile is running or failed, or
   one of a model that no run has planned since its fingerprint changed
   ([which models a push plans](branch-catalogs.md#which-models-a-push-plans)). The line
   asks to wait for the compile, or to merge a commit that sets scope `all`.
4. An automatic profile in `develop`'s catalog has a benchmark fingerprint without a
   completed run.
5. An on-demand profile that `main` and `develop` promote to the same deployment has a
   benchmark fingerprint without a completed run. LLM and VLM profiles count.
6. An on-demand profile that `develop` promotes to a deployment `main` does not show has a
   benchmark fingerprint without a completed run. `main` promotes that deployment after the
   merge and then shows `develop`'s results, so the line asks to measure it or withdraw the
   promotion on `develop`.
7. `develop`'s or `main`'s catalog promotes a profile that the merge result no longer
   builds on demand: `model.yaml` no longer declares the profile, the model folder is gone,
   or the model no longer sets `build-on-demand: true`. The line names the branch to
   withdraw the promotion on
   ([when a promoted profile leaves `model.yaml`](promotion-operations.md#when-a-promoted-profile-leaves-modelyaml)).

It then runs `scripts/check_onnx_regressions.py --all-onnx --branch develop --sha "$HEAD_SHA"`
against the same public registry endpoint. That step checks every active automatic Modalix ONNX
profile in `develop`'s catalog and fails the pull request if any stage test is disabled, pending,
missing expectations, or failing its numerical or saved-report checks (including the 8% baseline
floor and the 2% baseline exceedance cap, while printing smaller gains as summary notes).

It prints a warning and still passes when `main` promotes an on-demand profile to a
deployment that `develop` does not promote. That profile shows no results on `main` from
the merge until the `develop` deployment is promoted on `main`
([promotion operations](promotion-operations.md#promote-the-same-candidate-to-main)),
which needs the merged definition first.

To merge `develop` into `main`:

1. Merge every change into `develop` first, and do not skip CI on a commit you will merge. A squash merge
   whose message keeps a `[skip ci]` from one of its commit subjects skips the `develop` run too, so remove
   the marker from the merge message.
2. Merge a pull request into `develop` that sets `scope: all` in
   `representative-models.yaml`. Wait until the `develop` run of that commit has built and
   measured every model, because `develop` otherwise builds only the models
   [a push plans](branch-catalogs.md#which-models-a-push-plans).
3. Open the pull request from `develop` into `main`. The check fails until `develop`'s
   orchestrator has finished.
4. Measure each missing on-demand result on `develop`. `promoted_missing` queues every
   profile except LLMs and VLMs, and each of those needs a single-model dispatch
   ([manual dispatch](#manual-dispatch)).
5. Withdraw each promotion that blocker 7 names, on the branch it names.
6. Resolve any regression failure `main-merge` reports. `scripts/check_onnx_regressions.py`
   blocks the pull request on any disabled, pending, or failing ONNX performance or accuracy
   test on `develop`, and replays saved reports against the current `tests.yaml` expectations
   ([`rules.md` "Tests"](../rules.md#tests)). Comment out each profile that fails the 8%
   baseline check before merging.
7. Re-run the failed `main-merge` job. Nothing re-runs it for you when a benchmark finishes.
8. Merge. The orchestrator on `main` compiles and measures nothing and publishes one
   catalog snapshot.
9. Merge a pull request into `develop` that sets `scope: representative` again. No
   fingerprint reads the file, so this reruns nothing.

After any main promotions, compare the published platform and Core selection
with the final main catalog. Check the catalog ID, the selected deployment for
each changed profile and its completed measurements. A promotion can create
a newer catalog than the one the orchestrator selected. Verify which one the
customer page shows before declaring the release complete.

After a forced rebuild on `develop`, merge into `main` within 30 days. The registry
deletes the files of a replaced compile run after that time, and `main`'s catalog may
still list it. To undo a release, revert on `develop` and merge again.

## Push: Vulcan Model Orchestrator

Every push runs the orchestrator on the pushed revision. It plans the representative
models and the models the branch changed, and `main` plans every model
([which models a push plans](branch-catalogs.md#which-models-a-push-plans)). A push that
changes no fingerprint of a planned model compiles and benchmarks nothing and still
publishes the catalog.

| Job | Runs when | Does |
| --- | --- | --- |
| `select` | always | On feature branch pushes, checks formatting against `origin/develop` and lints the repository first. Runs `validate-models`, which also checks `representative-models.yaml` and the number of compile invocations that build automatically ([Limits](../rules.md#limits)). Reads the dispatch's `environment` input, or `vars.VULCAN_ENV`. Resolves the Model Compiler pin (`resolve-compiler`) and the base branches (`resolve-base`). Sets `publishable` to false when the dispatch names profiles or components. |
| `portal` | always, in parallel | Calls `developer-docs.yml` with the staging configuration and uploads the checked site. |
| `resolve-vulcan-config` | after `select` | Resolves the selected environment's region, buckets, and role settings with the shared resolver. |
| `resolve-benchmark-runner` | always | Resolves the DevKit runner once. Every benchmark of the run receives it. |
| `resolve-staging-browser-config` | `main` and `develop` | Resolves the staging site settings. |
| `publish-model-browser` | `main` and `develop`, after `portal` and `resolve-staging-browser-config` | Publishes the checked site to staging. |
| `plan` | after `select` and `resolve-vulcan-config` | Checks out the full history (`fetch-depth: 0`) to compare against base branches or the previous catalog, then runs `scripts/plan_stages.sh` (`model-registry plan-stages`). Uploads the compile matrix as `compile-matrix-<attempt>` when any build compiles, outputs batched reused-build benchmarks (`benchmark_batches`), `candidate_matrix`, `regression_profiles`, and `conversion_sources`, and fails if `conversion_sources` exceeds one environment variable. Also creates and finalizes one `model_compile_plan` run per conversion-backed model through `--api-url`. |
| `authorize-runner-classes` | the plan compiles something | Downloads the compile matrix and runs `scripts/authorize_compile_runners.sh` (`model-registry authorize-runner-matrix`), rejecting unapproved runner classes or markets and outputting `compile_batches` ([matrix batches](#matrix-batches)) and `has_on_demand`. |
| `initialize-catalog` | after authorization, when `publishable`, or on any branch except `develop`, `main`, and `master` whose run builds an on-demand model | Downloads the compile matrix and runs `publish-catalog --selected-matrix` on the file. The catalog reads only the model, profile, and invocation IDs, and authorization changes none of them. The catalog moves to this revision and lists each build whose fingerprint changed as pending, whether or not the run plans its model. |
| `compile` | one matrix entry per batch of selected builds, `fail-fast: false` | Calls `vulcan-model-compile-batch.yml`, which calls `vulcan-model-compile.yml` once per build. |
| `publish-candidates` | the plan holds on-demand builds that are not LLiMa, after `compile` succeeds or fails | [On-demand builds](on-demand-builds.md) |
| `publish-catalog` | `publishable`, after every `compile` call ends | Publishes the final snapshot for the revision. |
| `benchmark` | `publishable`, after `initialize-catalog`, for each batch of reused builds that lack a benchmark | Calls `vulcan-model-benchmark-batch.yml`, which calls `vulcan-model-benchmarking.yml` once per build. Runs while the changed builds compile. |
| `benchmark-without-compiles` | nothing compiles, after `publish-catalog` | The same call, for a run with no pending catalog. |
| `check-regressions` | after catalog publication and both benchmark paths finish or skip | Checks every planned automatic Modalix ONNX profile, including reused builds. Flags disabled tests, missing expectations, pending packages and missing reports. Replays numerical checks against the current expectations, enforces each primary accuracy metric's 8% baseline floor and 2% exceedance cap even when tests were disabled, and notes smaller gains above the baseline in the job summary. Replays the current model tests on every eligible saved report, even when its recorded verdict was `passed`, while preserving the original verdict in the log. |
| `publish-selection` | on `main`, after `check-regressions` passes | Publishes the catalog as the selection for its platform and Core release and makes it the platform's default. It fails when the catalog has pending builds or the registry finds a benchmark without a completed run. |
| `production-portal` | a push to `main`, when `VULCAN_ENV` is `production`, after `select` | Calls `developer-docs.yml` with the production configuration and the customer view, and uploads the checked site. |
| `publish-production-model-browser` | on the first attempt, after `production-portal` and `publish-selection` both succeed | Publishes the checked site to production with the production settings `resolve-vulcan-config` resolved, so customers get the browser of the release whose selection they now read. |
| `report-partial-publication` | the plan compiles something | Runs `scripts/report_unpublished_builds.sh`, which lists each `Compile` or `Publish` job that did not succeed, and counts the selected builds that never started, because a compile batch that fails before its builds start lists no job. Then it fails the run. It reads the jobs of the run's latest attempt, into which **Re-run failed jobs** copies every job it does not rerun, so a build that failed and then published on a rerun passes. |
| `publish-ci-report` | always (after `select` succeeds, unless cancelled) | Downloads fresh `compile-log-*`, `performance-*`, and `accuracy-*` artifacts, queries the branch catalog and `/resolve`, generates one self-contained HTML report (`< 4 MiB`) with `scripts/generate_ci_report.py`, and publishes it through `sima-neat/.github/actions/publish-test-report` when `vars.NEATOPS_REPORT_ROLE_ARN` is configured. |

Three orderings matter:

- A reused build's benchmark stages the build from the catalog at this revision. It
  therefore waits for `initialize-catalog`, or for `publish-catalog` when nothing compiles.
- A new build's benchmark starts inside its own `compile` call as soon as the build
  publishes. Other builds may still compile.
- `publish-catalog` waits for every `compile` call, including each new build's benchmarks.
  Each build has already published itself by then. A failed build stays pending.

The compile matrix reaches `authorize-runner-classes` and `initialize-catalog` as a file,
because Linux refuses to start a step when one environment variable holds more than 128 KiB.
`tests/test_compile_workflow.py` checks that no `env` or `with` value reads a job output whose
name ends in `matrix` or `batches`, or a batch wrapper's `builds` input. A job output carries the
authorized matrix to the `compile` strategy, in batches, because a strategy cannot read a file.
The artifact name carries the attempt of `plan`. A rerun of failed jobs keeps
the outputs of a `plan` that succeeded and so downloads the matrix of the same attempt. The
repository keeps artifacts about 3 days, whatever `retention-days` asks. After that, a rerun
of a failed `authorize-runner-classes` or `initialize-catalog` fails at the download, so use
**Re-run all jobs**. A rerun of a failed `compile` reads the authorized matrix from the job
output and downloads nothing.

The benchmark matrix keeps only `modalix` targets. Each build's jobs are grouped under the
name `<model>/<compile invocation> (<build profile>)`, after the name of its batch:
`Compile 1/2 (<first model> … <last model>) / <model>/<compile invocation> (<build profile>) / Compile`.
The run graph shows each outer job as one box. Find a build by its batch's model range, or
through the links of `report-partial-publication`. A build's Compile and Publish jobs
can succeed while its benchmark jobs fail, so read each build's benchmark jobs too.

### Matrix batches

GitHub expands one strategy into at most 256 jobs ([Limits](../rules.md#limits)), so every
matrix that a run decides and that can pass that size expands batches:

1. The `model-registry` command that writes the job's outputs splits the entries with
   `split_matrix` in `orchestrator_outputs.py` and outputs the batches as `<name>_batches`:
   `plan-stages` for `plan` and `authorize-runner-matrix` for `authorize-runner-classes`.
   Each batch holds `batch`, `of`, the `first` and `last` model ID, and its entries as `builds`.
2. The outer job keeps its ID, so every `needs`, `if`, and result downstream is unchanged. It
   expands the batches and calls a wrapper workflow with `builds: ${{ toJSON(matrix.builds) }}`.
   Guard it on the entry count, because a strategy that expands an empty matrix fails the run.
   Each target has its own wrapper, because `uses:` takes no expression: `compile` calls
   `vulcan-model-compile-batch.yml`, and both benchmark jobs call `vulcan-model-benchmark-batch.yml`.
3. The wrapper's one job expands `fromJSON(inputs.builds)` with `fail-fast: false` and calls the
   target once per entry. It declares every input of the target and passes it through, grants
   the permissions the target's jobs request, and passes `secrets: inherit` when the target uses
   it. It declares no concurrency group, which would cancel waiting batches, and no outputs,
   because each build publishes on its own.

`tests/test_compile_workflow.py` enforces this. `test_every_matrix_a_run_decides_expands_batches`
fails on any other `fromJSON` matrix that `BOUNDED_MATRICES` does not list with its reason, and
on a batched job or wrapper missing from `BATCH_WRAPPERS`, whose contract test then checks it. A
new matrix job that calls a workflow gets a wrapper and an entry in `BATCH_WRAPPERS`. A job that
runs steps first moves them into a workflow it calls, because only a call can be fanned out a
second time.

**Re-run failed jobs** reruns only the failed builds, in their batches, because the batches
come from a job output the rerun keeps. A cancel made while the matrices are still expanding
may start more build jobs. Check that no build starts after a large run is cancelled, and
force-cancel the run if one does.

### Dispatch inputs

| Input | Effect |
| --- | --- |
| `environment` | `default` uses `vars.VULCAN_ENV`. `staging` and `production` override it for this run. |
| `models` | Plans those models, whatever `representative-models.yaml` lists. Left empty, the run plans the models a push plans. Only a dispatch that names models passes `--include-on-demand`. |
| `profiles`, `components` | Limit the plan further. The run publishes compile runs but no package, no catalog entry, and no benchmark. An on-demand model needs both `models` and `profiles`, and still publishes its candidate. |
| `base_branch` | Replaces the resolved base branches with this one branch. |
| `force_rebuild_all` | Recompiles every selected build whatever its fingerprint. Without `models`, it selects every automatic model. [Forced rebuilds](publication.md#forced-rebuilds) need a new commit once a package is published. |

A forced rebuild of one model also applies a changed model test at once. Without it, a
changed test runs the next time its stage runs.

## Compile workflow

`vulcan-model-compile.yml` handles one build in three jobs.

### `compile` (Compile)

Runs on a self-hosted Model Compiler runner. Its labels name the environment, the compiler
label, the runner class, the runner market, and `model-id-…`, `build-profile-id-…`, and
`component-id-…`. The timeout is 360 minutes.

1. `scripts/record_compile_runner_identity.sh` reads the instance identity and fails when
   the instance's market differs from the selected one.
2. The job compares the runner's installed compiler version with the pin and fails on a
   mismatch, before any model code runs.
3. It installs the Dataset Registry wheel, the registry tooling, and pytest into temporary
   folders outside the read-only compiler image.
4. It runs the runner script in the activated compiler environment:
   `scripts/run_model_compilation.sh`, or `scripts/run_llima_compilation.sh` for LLiMa.
   A recipe logs the Model Compiler at DEBUG here and at INFO on a developer's machine,
   because `compiler_log_level()` reads `GITHUB_ACTIONS`.
5. `verify-artifact --write-manifest` checks each component and writes its
   `compile-result.json` with provenance: sources, calibration, compiler, fingerprint,
   commit, and runner.
6. `scripts/run_model_tests.sh compile` runs the model's compile tests.
7. The job uploads each invocation to private encrypted storage scoped to this workflow run.
   Only the registry can issue public model downloads, using the current develop catalog.
   GitHub artifacts cannot enforce a later license correction. `compiler_transfer.py`
   sends hardlinks, and symlinks to files inside the output, as plain files. It fails the
   job before uploading on any other symlink.
8. On `if: always()`, the job uploads only the plain-text `$COMPILE_LOG` file as
   `compile-log-<model>-<profile>-<invocation>-<attempt>` so `publish-ci-report` can include both
   passing and failing compile logs without touching private model outputs or colliding on reruns.

A failing test stops the job before the upload, so the build stays unpublished.

In both environments, when the run's plan selected any conversion, every compile job of the run
gets a restricted registry session before step 4 and a fresh one before step 5. The
condition is the run's `conversion_sources`, not the build's own source
([authenticated conversion reads](publication.md#authenticated-conversion-reads)).

### `publish` (Publish)

Runs on a GitHub-hosted runner for an ONNX build. An LLiMa build uses a self-hosted ARM64
Ubuntu runner of the default class. The job is skipped for an on-demand build that is not
LLiMa, because `publish-candidates` publishes those.

1. The job assumes the publisher role and downloads the private compiler output.
2. `validate-compile-outputs` checks the complete component set.
3. `model-registry publish` records one compile run per component.
4. `assemble-package --all` and `publish-package` assemble and record the package.
5. `publish-catalog --compiled-dir --package-dir` records the build in the branch catalog.
   The step runs the command once more when another publisher keeps winning the snapshot
   conflict.

Steps 4 and 5 run only when `publishable` is true. An on-demand build replaces steps 3 to 5
with `publish-candidate` ([on-demand builds](on-demand-builds.md)).

### `benchmark` (Benchmark)

Calls `vulcan-model-benchmarking.yml` after `publish` records the build in the catalog,
because the benchmark stages the build from there. It runs when the build is
`publishable`, is not on-demand, published a package, targets `modalix`, and declares a
benchmark stage.

## Benchmark workflow

`vulcan-model-benchmarking.yml` benchmarks one build profile. The orchestrator passes the
environment configuration and the DevKit runner. A manual dispatch resolves both in the
jobs `resolve-vulcan-config` and `resolve-benchmark-runner`.

### `stage` (Stage benchmark input)

Runs on a GitHub-hosted runner.

1. It validates the inputs. `source_branch` must be the branch the workflow runs on, and
   `source_sha` must be a full commit SHA.
2. It checks out the tooling at the workflow revision and the source revision in `_source`
   as data.
3. `model-registry benchmark-job` prints the backend (`core` for MPKs or `llima` for a
   deployment folder), the runner (`mole` for a deployment that generates text, `pyneat` for
   every other model, a speech deployment included), and the DevKit job's timeout: 45 minutes, 90 for LLiMa performance plus 240 for each accuracy dataset of a
   model MoLE measures, and 4320 for a speculative profile with a `benchmark_baseline`.
4. `scripts/require_source_board_tooling.sh` compares the workflow and source revisions
   of the shared board tooling. For the Core backend it checks both frame preparation
   and package staging. The guard knows the backend but lacks the model ID. Accuracy
   and performance fingerprints include `tools/model_inputs/package.py` only when
   the stage imports it. A mismatch stops the job so the newer push can run it.
5. The job assumes the publisher role with a session policy that allows only `GET` on run
   artifacts, for the reads that the public endpoint denies.
   `scripts/stage_benchmark_inputs.sh` stages the build's receipts and file list from the
   catalog, and the baseline's for a performance stage. It downloads no MPK or deployment
   file ([staging a published build](publication.md#staging-a-published-build)).
6. The job requires the package receipt and uploads the staged metadata as
   `benchmark-input-<model>-<profile>-<invocation>`. No model file passes through an
   Actions artifact.

### `benchmark` (Benchmark on DevKit)

Runs on the resolved Modalix DevKit. Its scratch folder is
`/media/nvme/neat-tests/model-benchmark-<run>-<attempt>-<model>-<profile>`, which each runner
script removes on exit. Both stages read the datasets that step 5 unpacks into the same path
with `-datasets` appended, `DATASET_DIR` ([benchmark input](../../docs/benchmarking.md#benchmark-input)).

1. It installs the registry tooling with the `tests` extra in a virtual environment.
2. It keeps each requested stage the profile declares and skips the others.
3. `resolve-benchmark-runtime` reads the pins, and the job fails when `DISTRO_VERSION` in
   `/etc/buildinfo` differs from `platform-version`.
4. `model-registry download-build _compiled` downloads every file in the staged
   `build-files.json`, and in the baseline's, from the registry the stage read. When the
   public endpoint answers 403 for a restricted build's file, the command asks the IAM API
   for the link with a signed request. Only this step gets the credentials: a separate
   publisher role session limited to `GET` on run artifacts. The command
   verifies each file against the staged SHA-256 and size, retries a failed or cut-off
   transfer through a fresh link, and restores runtime files from the package archive
   ([staging a published build](publication.md#staging-a-published-build)).
5. For an accuracy stage, and for the performance stage of the `pyneat` runner, it installs
   the Dataset Registry wheel, assumes the dataset reader role, and runs
   `scripts/cache_accuracy_dataset.sh`, which refuses to run when the
   NVMe is not mounted. The script unpacks every dataset into `DATASET_DIR` through
   `scripts/unpack_benchmark_datasets.sh`, so the stages later need no credentials and read
   no archive. A Dataset Registry resolution holds a board-wide lock, so concurrent jobs
   download an archive once. The `Source` column of the job summary's `Accuracy datasets`
   table names where each dataset came from: `shared dataset archive share` or
   `Dataset Registry`.
6. `model-registry ensure-neat-core --repository _source --environment production`
   prepares Core.
7. For the `mole` runner, `scripts/install_mole_benchmark_runtime.sh` installs MoLE from
   the LLiMa pin and reuses a matching installation on the NVMe. It then pins `filelock`
   below 4, because lmms-eval 0.7.3, which scores image accuracy, imports a module
   filelock 4 removed.
8. `scripts/run_model_performance.sh` measures performance. It needs steps 4 and 6, and
   step 5 or step 7. For image models with `inference.py`, the script
   [runs one prediction](../../docs/benchmarking.md#check-inference-before-timing)
   on the selected frame before timing. A failed prediction stops the stage even
   when saved report tests are disabled.
9. `scripts/run_model_accuracy.sh` measures accuracy. It needs steps 4, 5, and 6, and step 7
   for the `mole` runner.
10. After each measurement, `scripts/run_model_tests.sh` runs the model's test of that
    stage on `model-report.json` and writes `passed`, `failed`, or `skipped` to
    `test-status.txt`.
11. The job uploads `performance-…` and `accuracy-…` evidence, also after a failure.
12. For the `mole` runner, a step that runs however the job ends stops a Sentinel recording
    the benchmark left active. The benchmark stops its own recording when it finishes, fails,
    or is terminated; this step covers one that was killed.
13. The last step removes `_compiled`, the scratch folder, and `DATASET_DIR`, however the
    job ends. A cancellation GitHub forces skips it. The next job's checkout then removes
    `_compiled`, and the two NVMe folders stay.

`ensure-neat-core` reads `neat-core.install_target`. It resolves a floating target such as
`core@develop` to the published tag once, then compares `neat --json` with that artifact's
metadata. Installation is skipped only when the Core channel, tag, and artifact environment
match, and the installed Runner and Scheduler versions equal the Debian versions in the
artifact's checksum-verified `resolved-deps-manifest.json`, the installed LLiMa is the one
the artifact ships, and `import pyneat` succeeds. LLiMa is compared because another
repository's job on the shared board can replace it without changing Core. A matching Core
whose import fails is installed again once.
A release package records its ref and no commit, so `neat --json` reports an assumed channel
and no tag for it. For such a package the recorded ref must equal the pinned channel and
name the installed version (`v<version>`), and the tag is not compared. Any missing or
unreadable value installs with `sima-cli neat install --env production --type minimal`, after one
`Installing NEAT core (<channel>/<tag>): <reason>.` line that names the first value that
differed, with its installed and pinned values, the step that could not be read, or the failed
import. An unresolved floating target fails the job. Both paths print the PyNeat version and the installed
packages. Core artifacts come from production whatever the registry environment is. A
non-production Core index needs `--artifacts-base-url` or `NEAT_ARTIFACTS_BASE_URL`.

`run_model_performance.sh` does this for a model with MPKs:

1. lists the MPKs with `model-component-artifacts`
2. takes the first accuracy dataset from `DATASET_DIR` with
   `scripts/unpack_benchmark_datasets.sh`, and passes no `--dataset` for a profile that
   accuracy does not measure
3. fetches the model's pinned `resources` with `fetch-resources` and passes `--resources`
4. installs `scripts/requirements-performance.txt`, when present, beside PyNeat's
   environment
5. sets the MLA clock to 1 GHz and the CPU clock to 1.4 GHz, and stops when either does
   not hold
6. runs `performance.py` and copies its output to `performance.log`
7. runs `check-report`, which validates the report and writes `environment.json`

For the `mole` runner it skips steps 2 to 4 and passes `--deployment`, plus `--baseline`
when the staged input holds `benchmark-baseline.json`. For a deployment folder that
transcribes speech, which PyNeat measures, it keeps steps 2 to 4 and passes `--deployment`
and the dataset, without the MPKs or `--resources`.

`run_model_accuracy.sh` takes every declared dataset from `DATASET_DIR` with the same script.
It lists the build with `model-component-artifacts` and passes each MPK as `--mpk`, or
`--deployment` for a deployment folder. For the `pyneat` runner it installs
`scripts/requirements-accuracy.txt`, passes `--resources` when the compile declared runtime
files and uses one `--limit` shared by all datasets that set `samples`.
For the `mole` runner it runs `accuracy.py` offline in MoLE's Python with `--deployment`,
the datasets and a separate `--limit <name>=<samples>` for each dataset that sets `samples`.
Hugging Face's cache and temporary files stay in `WORK_DIR`. Both runners check the report
with `check-report`. The script then runs `check-accuracy-samples`, which fails the run when a dataset that sets no
`samples` has an `evaluated_samples` below its `available_samples`, or when an ONNX model's
`evaluated_samples` differs from the `samples` the dataset sets.

### `publish` and `check`

`publish` runs on a GitHub-hosted runner when at least one stage recorded a test outcome.
It assumes the publisher role and runs `publish-report` for each such stage, with the
source branch and source SHA ([model reports](publication.md#model-reports)).

`check` fails the run when a published stage's tests failed. It is a separate job, so
re-running failed jobs repeats the check and publishes nothing twice. After a fully
successful DevKit job it deletes the run's `benchmark-input`, `performance`, and
`accuracy` artifacts. A failed stage keeps its evidence.

Each stage publishes on its own outcome. A failed measurement publishes nothing, and the
next push that plans the model runs only the stage that has no run. A failed test still
publishes its report, so the stage is not measured again.

### Manual dispatch

Run the workflow from the branch named in `source_branch`.

| Input | Meaning |
| --- | --- |
| `environment` | `default` uses `vars.VULCAN_ENV`, or staging when that is unset. `staging` and `production` override it. |
| `source_sha` | The revision whose model definition and scripts are measured. With the branch's own catalog it must be that catalog's current revision. |
| `deployment_branch` | Another branch whose catalog supplies the compiled build, for example `develop` when testing a feature branch. |
| `stages` | `performance`, `accuracy`, or both. A stage the profile does not declare is skipped. |
| `promoted_missing` | Queues the missing benchmarks of promoted builds and ignores the per-model inputs. |

With `promoted_missing`, the `promoted` job runs `scripts/benchmark_promoted_models.py` on
`develop` or `main`. `plan-promoted-benchmarks` selects each on-demand model with an
approved deployment whose tasks exclude `text_generation` and `visual_question_answering`.
It queues one separate dispatch per profile that lacks a completed run. The job summary
lists the queued and skipped profiles. Benchmark an LLM or VLM with a single-model dispatch
([LLiMa builds](llima-builds.md)).

## Conversion workflow

`vulcan-model-convert.yml` takes `environment`, `model`, and `conversion`, which must be
`default`.

| Job | Does |
| --- | --- |
| `config` | Resolves the selected environment. |
| `convert` | Runs on a self-hosted ARM64 Ubuntu runner of that environment, with a 90 minute timeout. Its GitHub environment is the input value. A workflow comment says the shared resolver returns the aliases `stg` and `prod` instead. |

The `convert` job runs `scripts/run_model_conversion.sh`, which builds a fresh Python 3.12
environment from the model's conversion requirements and runs `convert.py`. It then runs
the model's conversion tests and continues only when the outcome is `passed`. A skipped or
failed test publishes nothing. Last, it assumes the publisher role and runs
`publish-conversion` ([conversions](publication.md#conversions)).

Nothing runs this workflow automatically, and a conversion is not copied between
environments. Run it in each environment that needs the conversion, before a model's
source changes to `conversion` there.

## Reference accuracy

`vulcan-model-reference-accuracy.yml` runs one model's `scripts/baseline_accuracy.py`
on the ARM64 CPU runner for dataset checks and an on-demand GPU for validation and scoring.
Dispatch by name works once the workflow is on the default
branch. To test it earlier, temporarily add `workflow_call` and a caller on the
feature branch, and remove both before merge.

| Input | Meaning |
| --- | --- |
| `environment` | Whose runner, dataset registry and roles the run uses. Default `production`. |
| `model` | The model directory ID. |
| `mode` | `datasets` stops after unpacking the pinned archives and needs only a CPU. `validate` loads the model and prepares a small input on a GPU. `score` runs the declared evaluation on a GPU. |
| `large_gpu` | 48 GB of GPU memory in place of 24 GB. Select it for a checkpoint with `parameter_count_billion` of 8 or more. |

The config job resolves the environment. The reference job selects the first
accuracy-enabled profile and uses the dataset reader role only to unpack its
verified inputs. For an ONNX model, the step that fetches the graph gets a publisher role
session limited to `GET` on ONNX artifact metadata, because a restricted model's conversion
is not public. If a dataset has no registered source, check that the environment's
Dataset Registry package lists that dataset and variant, because the staging and
production catalogs can differ.

The model's format decides what the script scores:

- An ONNX run retrieves the verified production conversion output from the model
  registry by its conversion fingerprint and artifact digest. It does not re-export
  on the GPU. When the registry has no such output, run **Vulcan Model Convert**
  ([publish a conversion](../../docs/conversion-artifacts.md#publish-a-conversion))
  first. ResNet-50, which has no conversion, fetches its pinned graph directly.
  A `score` run validates a small input before it scores the full selection with CUDA.
- A checkpoint run loads the pinned Hugging Face checkpoint. A gated checkpoint needs
  the read token of an approved account, which only the baseline step receives. `score`
  does not validate a checkpoint first, so run `validate` before it.

Only `score` uploads `reference.json` and `reference-metrics.yaml`. Both hold
aggregates only. Keep generated answers local. Check the model, dataset, sample
selection, precision and scoring protocol before copying the reviewed entry into
`model.yaml`. DevKit regression expectations come from a separate run of the
compiled package.

No push runs this workflow. It publishes no conversion, writes nothing to the model
registry, and never records a reference as a DevKit result.

## Registry package workflow

`vulcan-model-registry.yml` runs on a push that changes `deps/manifest.json`, `models/`,
`schemas/`, `taxonomies/`, `datasets/`, `artifact-browser/`, `.github/workflows/`,
`scripts/`, `tests/`, `conftest.py`, `packaging/model-registry/`, `tools/model_registry/`,
`tools/model_utils/`, `tools/model_report/`, `tools/model_inputs/`, or `pyproject.toml`.

| Job | Does |
| --- | --- |
| `resolve-vulcan-config` | Resolves `vars.VULCAN_ENV`, or staging when unset. |
| `build` | Calls `model-registry-package.yml`. |
| `publish` | Publishes the package files under `models-utils/model-registry` with the shared artifact publisher. |
| `promote-latest` | On a branch, calls the shared `vulcan-update-latest-artifacts.yml`, which defines what the `latest` tag moves to. |

The package holds `model_registry` without the CI-only modules, plus `model_report`,
`model_inputs` and `model_utils`, which every ONNX `convert.py` and `compile.py` imports
([module map](architecture.md#module-map)). A branch build's version is `0.1.0+<commit>`, so an
author can tell whether it matches the checkout they compile.

## Model browser publication

| Path | Jobs | Destination |
| --- | --- | --- |
| Automatic | `portal`, `resolve-staging-browser-config`, `publish-model-browser` in the orchestrator | Staging, on every orchestrator run whose ref is `main` or `develop`, push or dispatch, whatever `VULCAN_ENV` is |
| Automatic | `production-portal` and `publish-production-model-browser` in the orchestrator | Production, for the customer audience, on the first attempt of a push to `main` in production whose `publish-selection` succeeds |
| Manual | `authorize`, `resolve-vulcan-config`, `build`, `publish` in `deploy-model-browser.yml` | Staging or production, for the `developer` or `customer` audience |

Every path publishes the checked site artifact, `model-browser-site-<environment>`, under the `models` prefix and
invalidates `/models` and `/models/*`. They share the concurrency group
`<repository>-model-browser-<environment>` without cancellation, so two uploads never
overlap. A newer push to `main` or `develop` waits for that ref's running push run, so it
does not cancel `publish-model-browser` during an upload. A waiting run that a newer push
replaces never starts and publishes nothing. A browser change merged while a push run
runs therefore reaches staging only after that run ends, when the next run publishes its
portal. The manual path publishes it sooner. An orchestrator dispatch publishes too, but
unless it names profiles or components it also moves the catalog
([concurrency](#concurrency-and-cancellation)). On `develop`, it can move the catalog only
while its commit is the branch's tip.

A push to `main` publishes the production customer browser right after its selection, so the
data and the page customers read change in the same run. The merge into `main` is the
approval: the branch rule requires a review by a code owner, `@sima-neat/owners-models`,
the team that approves a manual deploy. When `publish-selection` fails or is skipped,
production keeps its browser. A dispatch on `main` does not deploy production. A browser
fix between releases goes through the manual workflow, or through
`scripts/deploy-production-model-browser.sh` from an operator's machine.

A rerun never deploys production, even if it publishes the selection. This prevents an
old run from overwriting a newer release or a manual browser fix.

If the selection published but the browser job failed or was skipped:

1. Check the failed step and the live browser revision. A failed build leaves the site
   untouched. An interrupted upload can leave a mix of files. If cache invalidation or
   artifact cleanup failed, the new site may already be live.
2. Check for a newer release or manual fix before replacing the site. If the browser
   still needs deployment, start a fresh **Deploy Model Browser & Docs** run from
   `main` with `production` and the `customer` audience.

The manual workflow runs from `main` or `develop`. `authorize` waits on the
`model-browser-deploy` environment and runs
`scripts/authorize-model-browser-deployment.cjs`. The script requires one reviewer team
with administrator bypass disabled, a first attempt, and an approval by the dispatching
actor. Every later job also requires attempt 1 and the original actor, so a rerun cannot
reuse an approval. The manual publish keeps files that the new site no longer has.
[The browser README](../../artifact-browser/README.md) owns the release and rollback steps.

## Other workflows

### Branch lifecycle

`model-branch-lifecycle.yml` has four jobs. `cancel-branch-runs` runs
`scripts/cancel_branch_runs.sh` for a deleted branch and cancels its unfinished runs.
`resolve-staging` and `resolve-production` call `vulcan-resolve-config.yml` of
`sima-neat/.github` for their environment. `update-registry` needs both, and each of its two
runs signs with its own environment's `aws_region`. It calls the registry's `purge` endpoint
for a deleted branch and `restore` for a created one, then waits up to 15 minutes for a purge
to complete. It refuses `main`, `develop`, and `release-*`. It does not refuse
`integration/*`, although `is_long_lived` treats those branches as long-lived. It runs once
for the staging registry and once for the production registry, each in its own GitHub
environment. A failure in one registry does not stop the other. `update-registry` runs unless
the workflow is cancelled, so a config that fails to resolve fails only its own environment's
run, at the credentials step.

A polling timeout means the wait ended, not that the asynchronous purge failed. Read the
durable job's status, attempts, error, and retained/deleted counters before retrying. A
completed purge may retain protected runs and shared object versions. Check that the
branch is still deleted before retrying a purge; a recreated branch needs operator review.

`model-branch-lifecycle-failure.yml` observes completed lifecycle workflows and sends
failure notifications through the shared Slack notifier. It covers create, delete, and
manual requests, including cancellation-job and registry-job failures, without registry
credentials or checking out the failed revision. Its source must be on the default branch
before GitHub activates the listener. The repository must have access to `SLACK_BOT_TOKEN`,
and that bot must be able to post to the configured channel. The run title records the
operation and requested branch: `workflow_run.head_branch` is the workflow's execution
ref, not the deleted branch. Older runs without a target title direct readers to the failed
jobs instead. Successful, skipped, and cancelled runs do not send failure notifications.

### Registry release state

`state.json` holds `current_state` (`GA`, `Beta`, or `Alpha`) and `default_branch`
(`develop` or `main`). `vulcan-model-state.yml` publishes it to production as
`models/state.json`. Both jobs and `scripts/publish_registry_state.sh` require `main`, so a
merge to `develop` publishes nothing. The script validates both fields, uploads with
`Cache-Control: no-store`, and compares the uploaded file with the source. No fingerprint
includes this file. Readers outside this repository consume the published file, so keep
its two fields and its no-store policy when you change the script.

### Issue triage

`issue-triage.yml` passes `.github/issue-triage` to the shared workflow, which reads `config.json` and every other text file in that folder as triage instructions. Keep only triage instructions there. `config.json` lists the labels triage may apply. The issue templates in `.github/ISSUE_TEMPLATE` apply their own label, and `tests/test_issue_triage.py` checks that each one is in that list.

The shared workflow and GitHub's issue events both read the default branch, `main`. A change to the workflow, `config.json`, or `instructions.md` takes effect only after it reaches `main`. The job skips an issue labeled `no-ai-triage`, `customer-confidential`, `security`, or `manual-triage`. A manual dispatch triages an older issue and defaults to a dry run that changes nothing. Triage only adds labels, so a maintainer removes `needs-repro` or a wrong category.

## Which environment a run targets

| Run | Registry and storage environment | Notes |
| --- | --- | --- |
| Orchestrator, push or dispatch | `vars.VULCAN_ENV`, `staging` or `production`. A dispatch's `environment` input overrides it. | An unset or other value fails `select`, and with it every job that needs `select`, before a compiler runner is requested. `portal`, `resolve-benchmark-runner`, and the staging browser jobs do not need `select` and still run. The value also selects the compiler runners and names the GitHub environment of each publishing job. |
| Benchmark called by the orchestrator | the orchestrator's environment | Reads, datasets, and report publication stay in the registry that holds the build. |
| Benchmark, manual | the `environment` input | See [manual dispatch](#manual-dispatch). |
| Conversion | the `environment` input | |
| Reference accuracy | the `environment` input | The GPU and datasets use the same environment. |
| Registry package | `vars.VULCAN_ENV`, or staging when unset | |
| Portal build and automatic publication | staging | `portal` and `publish-model-browser`. |
| Production browser publication | production | `production-portal` and `publish-production-model-browser`, on a push to `main` in production after `publish-selection` succeeds. |
| Registry release state, Main metadata | production | |
| Branch lifecycle | staging and production, one job each | A branch can hold runs in either registry. |

Every benchmark runs on a DevKit with the `vulcan-staging` label, for either registry
environment. Routing does not enter any fingerprint.

Compile, benchmark and reference jobs set `SIMA_DATASET_S3_URI` to the selected environment's dataset
storage. How `dataset-registry` uses it, and what fills that storage, is defined in the
Dataset Registry repository.

Registry reads use `VULCAN_ARTIFACT_REGISTRY_PUBLIC_READ_URL` and fall back to
`VULCAN_ARTIFACT_REGISTRY_API_URL`. In both environments, the orchestrator and compile jobs
that read the registry set `MODEL_REGISTRY_IAM_READ_API_URL` to that API URL. So do the
reference job's ONNX step, the benchmark workflow's `stage` job and the DevKit download
step. The `promoted` job sets it only in production.

`read_registry_json_authenticated` in `registry_http.py` signs requests under the IAM API's
`/v1/` path. If the public registry returns 403 for a build file's metadata, the client
retries the same route on the configured IAM API with a signed request. The client never
signs the file download itself.

The orchestrator can plan without a public read URL. Benchmarks need one because
`build-files.json` must give the DevKit the public registry URL. `stage-registry-build`
fails before any read if that URL equals `MODEL_REGISTRY_IAM_READ_API_URL`.

## Concurrency and cancellation

| Workflow | Group | A newer run |
| --- | --- | --- |
| Orchestrator, push to `develop` or `main` | `model-compile-<ref>-<environment>` | waits for the running one. GitHub keeps one waiting run per group, so a third push replaces the waiting run, whose changes the newer revision also holds. |
| Orchestrator, push to another branch | the same | cancels the running one, with its compiles and benchmarks |
| Orchestrator, dispatch | the same, plus the run ID | runs beside it, and each dispatch runs to completion |
| Benchmarking | `model-benchmark-` with the resolved environment, ref, source SHA, the `stages` text, model, profile, invocation, and `promoted_missing` | waits, never cancels the running one. A newer run of the same group replaces a waiting one. A manual dispatch of a build waits for the orchestrator's benchmark of it only when every part matches, the `stages` text included: the orchestrator passes only the stages it planned, and a dispatch defaults to `performance,accuracy`. `deployment_branch` is not part of the group. |
| Target Branch Checks | `target-branch-checks-<ref>` | cancels |
| Registry package | `model-registry-<workflow>-<ref>` | cancels on a branch |
| Browser publication | `<repository>-model-browser-<environment>` | waits |
| Branch lifecycle (per branch), registry state, Main metadata | one group each | waits |
| Promote model | the run ID | runs beside it |

A merge into `develop` or `main` therefore never cancels compiles in flight. A cancelled
orchestrator, on another branch, leaves published builds and benchmark runs in place. The
next run plans the builds left pending and the benchmarks without a completed run, for
the models it plans. A dispatch runs beside a waiting or running push run of its ref, and
a catalog it publishes at another commit fails that push run's later benchmark staging. On
`develop`, a run whose commit is no longer the branch's tip cannot move the catalog and
fails instead.
[Concurrent pushes](branch-catalogs.md#concurrent-pushes) owns both effects on the
catalog. Deleting a branch cancels its unfinished runs.

## Trust boundary

The orchestrator has no `pull_request` trigger. A self-hosted job therefore starts only
from a push to this repository or a manual dispatch.
`tests/test_target_branch_checks.py` asserts that only `Target Branch Checks` and
`PR Sanitization` have a pull request trigger.

| Job | Runner | Model code it runs | Credentials |
| --- | --- | --- | --- |
| `package` and `portal` on a pull request | GitHub-hosted | the host tests of each model | none, with `contents: read` |
| `select` | GitHub-hosted | none | none |
| `plan`, `initialize-catalog`, `publish-candidates`, `publish-catalog` | GitHub-hosted | none | the publisher role |
| `authorize-runner-classes` | GitHub-hosted | none | the config reader role |
| Compile | self-hosted Model Compiler runner | `compile.py` or `compile.sh`, and the compile tests | no publication step. Both sessions below assume the publisher role, narrowed by an inline session policy, and reach only the steps that use them. In either environment, a run with conversions gets a session limited to `GET` on ONNX artifact metadata, for the compile and verify steps. After the compile tests, every job gets an upload session limited to `s3:PutObject` and `s3:AbortMultipartUpload` under `models/ci-compiler/<run id>/` in the artifact bucket, plus `kms:GenerateDataKey` and `kms:Decrypt` on the keys the role can use. It cannot read stored objects or call the registry. No step configures dataset credentials. |
| Publish (compile workflow) | GitHub-hosted, or self-hosted for LLiMa | none | the publisher role |
| `stage` | GitHub-hosted | none | in both environments, a publisher role session limited to `GET` on run artifacts, passed only to the staging step |
| `promoted` | GitHub-hosted | none | the publisher role, for production registry reads only |
| Benchmark on DevKit | DevKit | `performance.py`, `accuracy.py`, and the benchmark tests | the dataset reader role, passed only to the caching step, and in both environments a publisher role session limited to `GET` on run artifacts, passed only to the build download step. Neither step runs model code. |
| `publish` (benchmark workflow) | GitHub-hosted | none | the publisher role |
| `reference` | self-hosted CPU for datasets, GPU for validation and scoring | `baseline_accuracy.py` on a verified ONNX bundle or pinned checkpoint. | Dataset reader credentials only while unpacking. For an ONNX model, a publisher role session limited to `GET` on ONNX artifact metadata, passed only to the step that fetches the graph. The Hugging Face token only for checkpoint evaluation. |
| `convert` | self-hosted | `convert.py` and the conversion tests | the publisher role, assumed after conversion and its tests |
| Publish jobs of the release state, branch lifecycle, and Main metadata workflows | GitHub-hosted | none | the publisher role of their target |
| Package and browser publish jobs | set by the shared workflows in `sima-neat/.github` | none in this repository | the role this repository passes as `role_to_assume` |
| Issue triage | set by the shared workflow in `sima-neat/.github` | none | the workflow token with `issues: write` |

The self-hosted jobs that run model code (Compile, Benchmark on DevKit, `convert` and `reference`)
each request `id-token: write` and name a GitHub environment. What model code could obtain
there is limited by the roles' trust policies, which live outside this repository.

Four mechanisms inside this repository hold the boundary:

- The compile job has read-only repository access and never publishes. A separate job
  verifies its output again and publishes it.
- Model builds carry no compiler pin of their own. `select` derives the runner label from
  `deps/manifest.json`, and the compile job checks the runner's version against it.
- Benchmark jobs take the tooling from the workflow revision and the model definition from
  the source revision, checked out as data. Publication always uses the workflow
  revision's tooling.
- Each credentialed job names the GitHub environment it targets, so that environment's
  variables and protection rules apply.
- On `develop`, the workflows that write the catalog assume
  `VULCAN_ARTIFACT_REGISTRY_DEVELOP_PUBLISHER_ROLE_ARN` instead of the publisher role:
  the orchestrator, the compile workflow, and the promotion workflow's `report` job, which
  refreshes benchmark references. Benchmark and conversion runs keep the publisher role. The
  develop role has the same permissions, but its trust policy also requires GitHub's `ref` claim to
  be `refs/heads/develop`. The `develop` catalog decides which models' weights are public,
  and any branch can use the environment, so once Vulcan enforces restricted downloads it
  accepts `develop` catalog writes only from that role. Until the variable is set, the
  workflows fall back to the publisher role.
