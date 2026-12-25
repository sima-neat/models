---
name: models-update-docs
description: Updates the public developer guides in docs/ when a command, model workflow, default, output, metric or CI behavior changes. Use even if the change edits no Markdown, and when a guide disagrees with the implementation. For a single model's README, use the model README guide.
---

# Keep the developer guides current

1. **Find the reader's task.** Start at the [docs index](../../../docs/README.md).
   Follow the links a developer would use, including [Getting started](../../../docs/getting-started.md)
   for a change to the model workflow. Search for old names, flags and example model IDs.
   Check the diagrams and tables too. A new step may have no search hits.
2. **Trace one real example.** Read the relevant [script guide](../models-write-scripts/SKILL.md)
   and check the commands against the active profile and the code that runs them.
   Follow each output into the next command. For a metric, check what one sample
   counts, which work is timed and which reference the test uses.
3. **Fix the source of the confusion.** Correct verified mistakes in the same PR.
   Give the reader the action, the result they should see and any condition that
   changes the next step. Keep the explanation on one page and link to it elsewhere.
   Follow the [page and language guide](../../references/writing-docs.md).
   If the evidence is inconclusive, flag the question. In a review-only task,
   report the correction without editing.
4. **Verify the path.** Follow the [page checks](../../references/writing-docs.md#before-a-page-merges).
   Recheck links and examples after edits. The guide passes only when every command, flag,
   path and value on the changed path matches current source, no page still describes the old
   behavior, and a reader with no other context can finish the task without guessing. Fix
   each failure ([acceptance bar](../../references/verification.md#the-acceptance-bar)).
   Report what you ran and identify any commands you could only check against source.

For example, “the detector makes eight predictions per second” leaves the unit unclear.
“The detector processes eight 1280x720 frames per second, from Neat's letterbox to the decoded boxes”
tells a reader which results they can compare.
