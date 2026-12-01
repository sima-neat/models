---
name: models-change-tooling
description: Change code that every model shares in sima-neat/models, through to a qualified pull request. Use for a change or a bug fix outside a model folder, under tools/, scripts/, schemas/, deps/, packaging/, tests/, conftest.py, .github/workflows/, artifact-browser/, or website/.
---

# Change shared tooling, CI, or the model browser

A shared file serves every model. An edit to a fingerprint input, even to a comment, recompiles
or remeasures every model that reads it, so a shared change is the last choice for work on one
model. Before step 1, read [`rules.md`](../../rules.md), the [`change-map.md`](../../change-map.md)
rows of every file the change will touch, and the reference that [`AGENTS.md`
"References"](../../../AGENTS.md#references) names for each.

## Steps

1. Check each file the change will touch against the fingerprint inputs in [`rules.md` "Before
   a push"](../../rules.md#before-a-push). When one matches, first look for a way to keep the
   change in the model's folder or in a file no fingerprint reads. When none exists, stop before
   you edit: tell the user the file, the stages it reruns, and how many models, and continue
   only after the user agrees. The step is done when no file matches, or the user has agreed.
2. List every caller of what you will change: each `model-registry` command, runner script,
   workflow step, model script, and browser module. The step is done when each caller is named
   with the test that covers it.
3. When the change fixes a bug, write the test that fails for the reported reason. Run it and
   confirm it fails before you change the code.
4. Make the change as [`coding-style.md` "How the code
   reads"](../../coding-style.md#how-the-code-reads) describes, and complete every change-map
   row it touches in the same commit. The step is done when each new helper, option, guard, and
   fallback has a caller from step 2 that needs it.
5. Run `ruff check .` and `python -m pytest`. For a change under `artifact-browser/` or
   `website/`, also run the [checks before a
   push](../../../artifact-browser/README.md#checks-before-a-push). The step is done when each
   passes, the test from step 3 included.
6. Before the push, repeat step 1 for the files the change did touch. When one matches, cancel
   the branch's **Vulcan Model Orchestrator** run right after each push with `gh run cancel
   <run-id>`, because every push to this repository starts one. Keep it cancelled until a code
   owner in `.github/CODEOWNERS` approves the pull request, then start it with `gh run rerun
   <run-id>`. The step is done when no file matches, or the newest run is cancelled and the
   description's `Reruns` line says it waits for that approval.
7. Write each lesson into the file that owns it, as [`rules.md` "Where a lesson
   goes"](../../rules.md#where-a-lesson-goes) says. The step is done when each lesson is
   written, or you can state `none` with the reason.
8. Write the description with
   [`models-write-pr-description`](../models-write-pr-description/SKILL.md), from its "Shared
   tooling or docs" template. The step is done when that skill's completion line holds.
9. Run [`models-review-pr`](../models-review-pr/SKILL.md) in a fresh session or subagent, and give
   it the issue, the target branch, and the description. The step is done when each blocker is
   fixed, and each other finding is fixed or reported to the user.
