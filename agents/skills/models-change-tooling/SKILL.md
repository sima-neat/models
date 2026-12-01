---
name: models-change-tooling
description: Change code that every model shares in sima-neat/models, through to a qualified pull request. Use for a change or a bug fix outside a model folder, under tools/, scripts/, schemas/, deps/, packaging/, tests/, conftest.py, .github/workflows/, artifact-browser/, or website/.
---

# Change shared tooling, CI, or the model browser

A shared file serves every model, so one edit can rerun builds this work has nothing to do
with. Before step 1, read [`rules.md`](../../rules.md), the [`change-map.md`](../../change-map.md)
rows of every file the change will touch, and the reference that [`AGENTS.md`
"References"](../../../AGENTS.md#references) names for each.

## Steps

1. List every caller of what you will change: each `model-registry` command, runner script,
   workflow step, model script, and browser module. The step is done when each caller is named
   with the test that covers it.
2. When the change fixes a bug, write the test that fails for the reported reason. Run it and
   confirm it fails before you change the code.
3. Make the change as [`coding-style.md` "How the code
   reads"](../../coding-style.md#how-the-code-reads) describes, and complete every change-map
   row it touches in the same commit. The step is done when each new helper, option, guard, and
   fallback has a caller from step 1 that needs it.
4. Run `ruff check .` and `python -m pytest`. For a change under `artifact-browser/` or
   `website/`, also run the [checks before a
   push](../../../artifact-browser/README.md#checks-before-a-push). The step is done when each
   passes, the test from step 2 included.
5. Check each changed file against the fingerprint inputs, as [`rules.md` "Before a
   push"](../../rules.md#before-a-push) says. The step is done when you can state which stages
   rerun for which models, and the user has approved every rerun.
6. Write each lesson into the file that owns it, as [`rules.md` "Where a lesson
   goes"](../../rules.md#where-a-lesson-goes) says. The step is done when each lesson is
   written, or you can state `none` with the reason.
7. Write the description with
   [`models-write-pr-description`](../models-write-pr-description/SKILL.md), from its "Shared
   tooling or docs" template. The step is done when that skill's completion line holds.
8. Run [`models-review-pr`](../models-review-pr/SKILL.md) in a fresh session or subagent, and give
   it the issue, the target branch, and the description. The step is done when each blocker is
   fixed, and each other finding is fixed or reported to the user.
