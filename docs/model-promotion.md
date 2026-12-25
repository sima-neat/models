# Promote a model

Promotion makes a tested build available for download from the Develop or Main
catalog. It reuses the existing files; it does not compile the model again.

Promotion applies to on-demand models only. An on-demand model sets
`build-on-demand: true` in `model.yaml`, and only a model that LLiMa compiles
sets it: an LLM, a VLM, or Whisper. CI builds such a model only when someone
requests a build. Pushing or merging its source updates the model definition
but does not start a build.

Every other model needs no promotion. CI builds and benchmarks it after a push,
and the branch catalog offers the build once CI publishes it ([which models a
push builds](contributing.md#which-models-a-push-builds)).

Use this promotion process to make a tested build of an on-demand model
available for download. A successful compile alone does not show that a
model works correctly: test it on the target device before requesting approval.

The steps below run GitHub workflows, which needs write access to this
repository. Without it, give a maintainer your model ID, build profile, and
test results, and the maintainer runs the promotion for you. A different
maintainer approves each request.

## 1. Build and test

Run **Vulcan Model Orchestrator** on your feature branch. Fill in both `models`
and `profiles`, using the model folder name and a profile ID from `model.yaml`.
For example, Qwen3.5 0.8B uses `models=qwen3_5_0_8b` and `profiles=w4a16`.

Wait for compilation and publication to finish. Keep the build's
`deployment_id`, which identifies the exact build you will promote. The run's
summary shows it, and so does `candidate.json` in the run artifact
`candidate-<model>-<profile>-<attempt>`. GitHub keeps that artifact for 14 days.

Test the published build and save links to the results. This run does not
measure the build. If the model declares performance or accuracy, run **Vulcan
Model Benchmarking** on the same branch with these fields:

| Field | What to enter |
| --- | --- |
| `source_branch` | The branch you run the workflow from |
| `source_sha` | The full 40-character commit you built |
| `model_id` | The folder name under `models/` |
| `build_profile_id`, `compile_invocation_id` | The profile ID, in both fields |

## 2. Merge the model definition

Open a pull request to `develop` with your model changes and test results.
After it merges, wait for the Develop workflow to publish the updated model
page and definition. The model must still be marked as build-on-demand, and
its build requirements must match your tested build.

If you change build inputs after testing, build and test that version before
requesting promotion. Keep your feature branch until you have checked the
promoted download.

## 3. Request Develop promotion

Open [**Promote model** in GitHub Actions](https://github.com/sima-neat/models/actions/workflows/model-promotion.yml)
and choose **Run workflow**. Fill in these fields:

| Field | What to enter |
| --- | --- |
| Branch to run the workflow | `develop`, including for Main promotion and recovery actions |
| `environment` | `staging` or `production` to match your tested build. `default` uses the configured `VULCAN_ENV`. |
| `target_branch` | `develop` |
| `operation` | `promote` |
| `model_id` | The folder name under `models/`, such as `qwen3_5_0_8b` |
| `build_profile` | The profile ID from `model.yaml`, such as `w4a16` |
| `deployment_id` | The ID from the tested build's `candidate.json`. Required for `production`. |
| `promotion_id` | Leave blank for a new request |
| `reason` | **Required.** Explain why the build is ready and include links to your test results. |

Enter the `deployment_id` of the published build you tested, so that the
promoted build is the tested one. `production` requires it. In `staging`, a
blank field selects the newest `candidate.json` receipt of this model and
profile, from any branch. The request fails if that receipt has expired or its
build did not finish publishing.

Check the source commit, model, profile and build ID in the review
summary. A different eligible maintainer reviews and approves the request.
Wait for the final report to show **`promoted`**. Submitting a request or
approving a GitHub job is not proof that promotion finished.

The review issue closes automatically when Vulcan confirms promotion, rejection,
cancellation or expiry. Pending or unconfirmed requests stay open; a status check
or recovery action updates the original issue.

The report job refreshes benchmark references for the selected build without
starting measurements. Existing matching results appear on the model page;
otherwise, run **Vulcan Model Benchmarking** manually for that model/profile
on the target branch. A failed refresh can be retried without another approval.

## 4. Check the download

Open the model page in the Develop catalog. Download
the selected build from that page or with
[`sima-cli`](downloading-models.md#use-another-branch), and check that it is the
build you tested. For a directory package, download and verify every required
file.

You can delete the feature branch after its source changes are merged, the
Develop model page includes its README and image, and the promoted download
has been checked. Promotion retains the build independently of the source
branch; it does not by itself retain the branch's published README or image.

## Promote the same build to Main

First complete Develop approval for the exact build you want to release.

The model definition must also be released to `main`. Run **Publish Main model
metadata** from `develop` and wait for it to publish Main's definitions. The
Main model and profile must be build-on-demand with requirements matching the
candidate. This step publishes metadata; it does not copy Develop's definitions
or approve a build.

Run **Promote model** again from `develop`, using `environment=production`,
`target_branch=main`, and the same `deployment_id`. Fill in the model, profile and required reason,
and leave `promotion_id` blank. Main requires its own maintainer approval.
After the report shows `promoted`, check the selected download in Main.

Main promotion reuses the same files. Publishing to Hugging Face is a separate
release step.

## If a request does not finish

Run **Promote model** from `develop` with `operation=status`, the existing
`promotion_id`, the original environment and `target_branch`, and a reason.

- **A job failed:** rerun the failed jobs if the saved plan and request are still valid. The rerun keeps the original build and request.
- **The request expired, the target catalog changed, or the saved plan is missing or expired:** start a new workflow run and obtain a new review.
- **You no longer need a pending request:** use `operation=cancel` with its promotion ID. Cancelling the GitHub run does not cancel the promotion request.

Cancellation cannot undo a completed promotion. Keep the feature branch while
you resolve an unfinished request.

## Withdraw a promoted build

To stop offering a promoted build, for example because it fails to load on a
DevKit, run **Promote model** from `develop` with `operation=withdraw`, the
`promotion_id` of the run that promoted it, that run's environment and
`target_branch`, and a reason. A maintainer approves it at the same gate as a
promotion. The approval job's summary shows the new catalog snapshot.

The profile stays in the catalog without a download. To offer it again, promote
a working build.

A maintainer approves each request and completes the promotion. Ask a
maintainer when a request needs workflow setup, approval permissions, or a
recovery that these steps do not cover.
