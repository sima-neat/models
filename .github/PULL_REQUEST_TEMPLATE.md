<!-- agents/skills/models-write-pr-description/SKILL.md owns these sections and their rules.
     No CI check restricts pull request body wording. Human contributors may keep this short.
     Keep critical changes on the first screen, and leave out commit history and repeated facts. -->

> [!WARNING]
> **Risk and architecture not assessed yet.** Replace this block with the applicable banner(s) from the comment below before requesting review.

<!-- Choose the banner(s) that match this pull request:

Option A (only when neither high risk nor architecture review applies):
> [!NOTE]
> **No high risk.** Infrastructure untouched. No `develop` to `main` blocker. Routine review.

Option B (high risk - include whenever infrastructure, unrelated reruns, permission or runner changes, breaking changes, or develop-to-main blockers apply):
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

## Summary

- <!-- 2 to 4 bullets with only critical changes: the architectural shift, key fix, or feature, and why. -->
- <!-- Headline outcome or decision needed. -->

<!-- For a model change, uncomment and fill these facts:
**Model facts**
- **Source & paper:** [<repository>@<short revision>](<link>) · [<paper title>](<link>) | none
- **License:** <SPDX>, redistribution <status>, <downloadable or not available for download>
- **Variants & calibration:** <profile>: <precision>, <calibration method, dataset, and count>
- **Surgery:** <key rewrites and why, or none>
-->

## Flow

```mermaid
flowchart LR
  a["Input or trigger"] -->|"data or event"| b["Changed step (changed)"] -->|"output or gate"| c["Consumer"]
```

<!-- For a model change, uncomment and fill these results, one row per variant:
- **Timing:** <which steps timing covers and which CPU steps it leaves out>

| Build | Compile | Performance | Accuracy | FP32 reference | Compile time (CI) | Benchmark time (CI) | Runner |
|---|---|---|---|---|---|---|---|
| <profile> | <status> | <status, fps, change> | <status, metric, change> | <score, precision if not FP32, plus published or none> | <min> | <performance + accuracy min> | <class, market> |

**Optimization:** <MLA placement, and whether speed and accuracy make sense or leave room for optimization>
Results from commit <sha>. Reference from the [GPU Reference Accuracy run](<run URL>) when measured on GPU, or state the reference precision and source, or none.
-->

## Verification

- [ ] **Impact and infra** - <!-- what reruns, or none, and how infrastructure and develop to main were checked -->
- [ ] **Host and CI tests** - <!-- ruff, format, pytest, model-registry validate, sima-cli / portal smoke -->
- [ ] **UI and README** - <!-- pages/widths/themes inspected, minimal UI, human-readable README/docs, or N/A -->
- [ ] **Code and references** - <!-- coding-style.md, script/test reference guides, repo structure, graph topology -->
- [ ] **Compile and optimization** - <!-- compiled, verify-artifact, MLA placement and recipe checked, or N/A -->
- [ ] **Benchmarks and FP32 baseline** - <!-- DevKit performance and accuracy runs, and comparison with the measured baseline (GPU Reference Accuracy run when applicable), or N/A -->
- [ ] **Self-review and lessons** - <!-- fresh models-review-pr cleared, lessons recorded -->

## Not verified

<!-- What did not run, by build and venue, and why. Also note any pre-existing target-branch fault when no CAUTION banner applies. -->

<details>
<summary>Details: changed files, tests, and secondary reference</summary>

<!-- What changed, Tests table, license files, non-default compile options, numerical fidelity, other files. -->

</details>

Rule, skill, and knowledge updates: <!-- The file and the lesson, or none with the reason. -->
Refs #
