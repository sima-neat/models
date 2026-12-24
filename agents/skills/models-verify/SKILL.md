---
name: models-verify
description: Verifies a finished sima-neat/models change against the repository's acceptance bar, and inspects the Model Browser pages and guides it affects in captured screenshots. Use before requesting review, after editing a dataset name, model.yaml, README, hero, metric, guide, or browser code, or when asked whether a page still looks right. Excludes compiling and benchmarking a model (models-add-model) and reviewing someone else's diff (models-review-pr).
---

# Verify a Models change

Scripts prove what a rule can state. You judge what a visitor would read. The
[acceptance bar](../../references/verification.md#the-acceptance-bar) fixes what counts as a
pass for both, and you cannot lower it.

1. Work through [`verification.md`](../../references/verification.md) steps 1 to 3 for the
   final diff: its impact, the host checks, and the readers of published data. The step is
   done when each applicable criterion passes.
2. Capture the affected pages from the repository root:

   ```bash
   python scripts/verify.py browser --base origin/develop
   ```

   Replace `origin/develop` when the pull request targets another branch. If the command
   prints that no page changes, record that as the reason and go to step 4. If it exits 1, fix
   the cause of each `FAIL` line and run it again. The step is done when it prints that the
   automated checks passed, or each remaining `FAIL` is
   [on the target branch too](references/browser.md#a-fault-the-target-branch-has-too).
3. Look at every capture and judge the six criteria as [Browser review](references/browser.md)
   describes. Fix each failed criterion, then capture the pages again. The step is done when
   every criterion passes on the final captures and you can name what each one showed. A
   criterion you could not judge is not a pass. Say what blocks it and ask the user.
4. Write what you saw into the description as
   [`verification.md` step 5](../../references/verification.md#5-report-the-result) says. When
   you caught a defect a script could have caught, add that check to
   `website/scripts/portal-checks.mjs` with a test, so nobody has to see it again.
