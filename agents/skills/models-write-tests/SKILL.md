---
name: models-write-tests
description: Writes and fixes tests, fixtures and tests.yaml in sima-neat/models. Use for model behavior, saved stage outputs, repository tooling and workflows. For a read-only review use models-review-pr.
---

# Write or change tests

Read the [coding style](../../coding-style.md), [test rules](../../rules.md#tests)
and the applicable guide before editing. For a fixture move, read both.

| What could break? | Guide |
|---|---|
| A model or family’s scripts, package, predictions or stage reports | [Model tests](references/model-tests.md) |
| A shared tool, workflow, browser, pytest fixture, fingerprint or cross-model contract | [Repository tests](references/repository-tests.md) |

Start with the saved stage outputs and one customer command through
`inference.main()`. Before adding another test, name the wrong prediction,
misleading measurement, broken package or Model Browser result it would catch.
Prefer the smallest input that demonstrates that failure. Drop simulations
of runtime options and lifecycle details that add no model evidence. If a test
needs a special mode in the example, simplify or omit the test.

1. Name the behavior in the test, such as `test_surgery_requires_a_folded_source`.
   For a bug, reproduce the failure before fixing it.
2. Test a contract a caller or a later stage relies on: an output, a rejected
   input, a decision taken per build profile or a score. Use [shared interface checks](../models-write-scripts/references/workflow.md#names-ci-checks)
   for standard names. Leave private helpers, call order and model-specific choices to review. For a proposed rule, first try a realistic broken input or
   result against existing tests. Add a case only if it catches a missed failure.
   Test shared tools once. Keep each model's expectations with that model.
3. Keep setup, the call and assertions in separate blocks. Run the real code
   under test. Replace only unavailable dependencies, such as AFE, PyNeat or a
   download, and external effects. For a validator, parametrize a valid case and
   break one property per error case.
4. Run the affected tests. Check that the intended cases ran, including any
   sibling consumers listed in the [change map](../../change-map.md).
   Explain skips and deselections. Report host tests, saved reports and fresh
   compiler, SDK or DevKit runs separately. A new test is accepted only when it fails with
   the behavior broken and passes with it restored. Try both
   ([acceptance bar](../../references/verification.md#the-acceptance-bar)).
