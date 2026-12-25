<!-- agents/skills/models-write-pr-description/SKILL.md owns these sections and their rules.
     No CI check restricts pull request body wording. Human contributors may keep this short.
     For a model change, place the results table and Optimization line under Flow, and move provenance into Details. -->

> [!WARNING]
> **Risk and architecture not assessed yet.** Replace this block with the applicable banner(s) from the comment below before requesting review.

<!-- Choose the banner(s) that match this pull request:

Option A (only when neither high risk nor architecture review applies):
> [!NOTE]
> **No high risk.** Infrastructure untouched. No `develop` to `main` blocker. Routine review.

Option B (high risk - include whenever infrastructure, unrelated reruns, breaking changes, or develop-to-main blockers apply):
> [!CAUTION]
> **High risk** (approval required)
> - **Infrastructure:** <paths touched under tools/, scripts/, .github/, schemas/, artifact-browser/, website/, deps/ and why, or untouched>
> - **Reruns:** <which stages rerun for which models, and the input that causes each, or none>
> - **Develop to main:** <concrete blocker, or no blocker>
> - **Approval needed:** <exact decision or breaking change to approve>

Option C (architecture review - include whenever the design is new, non-standard, or uncertain; may follow CAUTION):
> [!WARNING]
> **Architecture review needed**
> - <What is new, non-standard, or uncertain, with file/line links and the decision to settle.>
-->

## Executive summary

- <!-- Why this change is needed. -->
- <!-- What changed at a high level. -->
- <!-- Key result, delta, or decision needed. -->

## Flow

```mermaid
flowchart LR
  a["Input or trigger"] -->|"data or event"| b["Changed step (changed)"] -->|"output or gate"| c["Consumer"]
```

<!-- For a model change, put the per-build results table, timing note, and Optimization line right here. -->

## Verification

- [ ] **Impact and infra** - <!-- reruns, infrastructure untouched or listed above, develop to main check -->
- [ ] **Host and CI tests** - <!-- ruff, format, pytest, model-registry validate, sima-cli / portal smoke -->
- [ ] **UI and README** - <!-- pages/widths/themes inspected, minimal UI, human-readable README/docs, or N/A -->
- [ ] **Code and references** - <!-- coding-style.md, script/test reference guides, repo structure, graph topology -->
- [ ] **Compile and optimization** - <!-- compiled, verify-artifact, MLA placement and recipe checked, or N/A -->
- [ ] **Benchmarks and FP32 baseline** - <!-- DevKit performance/accuracy, GPU CI FP32 link, results evaluated, or N/A -->
- [ ] **Self-review and lessons** - <!-- fresh models-review-pr cleared, lessons recorded -->

## Not verified

<!-- What did not run, by build and venue, and why. Also note any pre-existing target-branch fault when no CAUTION banner applies. -->

<details>
<summary>Details: changed files, provenance, and tests</summary>

<!-- What changed, Tests table, or model provenance (Source, Paper, License, Surgery, Compile, Variants). -->

</details>

Rule, skill, and knowledge updates: <!-- The file and the lesson, or none with the reason. -->
Refs #
