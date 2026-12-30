# Model browser

The Model Browser is the public catalog of SiMa Neat models. People use it to
find a model, check how its builds perform, compare builds, and download a
package. This page explains where each part of the browser gets its content, so
you can check how your model will appear before you submit it.

## The catalog

Models uses the shared Developer Portal header on the deployed site. Its own
navigation underneath contains **Browse models**, **Compare** and **Developer docs**.
**Browse models** opens the whole catalog and clears a selected model family. The
breadcrumb on a model page returns to the family the reader came from.
The section navigation matches Software documentation: full-width, left-aligned
links with a blue active label. The catalog and contributor documentation share
the portal's theme preference.
A page that embeds the browser, such as the Palette Code VS Code extension, can
ask for a theme with `?theme=dark` or `?theme=light`. It wins over the shared
preference for that page and is never stored, so the theme the reader picked
stays as it was. Other values are ignored. The theme toggle still stores the
reader's choice.
Standalone previews retain local navigation when the shared header is unavailable.

On staging, the **Staging environment** banner shows which backend the browser uses
and which branch and commit built the browser. The banner stays visible when you
preview production data on staging.

The browser has two views. The customer view shows the catalog of a release that main
published, one per platform and Neat Core version, and shows Main's catalog until main
publishes one. On staging, a customer view deployed from `develop` shows `develop`'s catalog
with its platform and Neat Core instead, as customers will see it after `develop` merges into
`main`. It hides the
branch filter, build history, the Details section and contributor
navigation. It also leaves out the MLA's and each rail's power, the SoM temperature,
the board's Linux memory, MLA Utilization, the
**Raw result** download, and the commit and workflow links of each result. It leaves
out each dataset's **Evaluation details** with the **Baseline** rows, and the branch in the copied CLI command. The
developer view keeps all of them. Selecting a branch in the developer view changes
the catalog, not the view.

Neither view leaves out a variant because of its accuracy. CI does not build a
variant more than 8% below its reference score, because its author comments the
profile out of `model.yaml`
([comment out a variant far below its reference score](adding-a-model.md#comment-out-a-variant-far-below-its-reference-score)).
Both views keep listing a promoted build of such a variant while its promotion
stands. To stop offering it, a maintainer withdraws it as
[withdraw a promoted build](model-promotion.md#withdraw-a-promoted-build) describes.

Cards appear when the catalog loads. In the developer view, compiler versions
and newly completed builds can appear after the cards. A message that a branch
has no models appears after the registry has answered.

The catalog opens as a grid of cards, one per available **Model family**, sorted
by its existing architecture ID. Selecting a family applies its sidebar filter
and shows individual model cards in the same grid. A family with one available
model opens that model directly. **All model families** clears only the family
selection; other filters remain. Family selection is shareable in the URL, and
returning from a model or using browser Back preserves the browsing context.
Branch, compiler and task filters apply before grouping, so families without a
usable build do not appear. Search always shows matching individual models.

**Cards** and **Table** switch between the two views and remember the choice.
The table always shows individual models,
selected precision, measured accuracy and whole-model performance. Changing
the precision updates its measurements; opening the model shows the full results.
Most rows show **Pipeline throughput** and **Pipeline latency**, named as on
[the model page](#the-model-page). When a model page's latency tile shows the
accelerator-only latency, that latency differs from the table's. A row leaves out a
reading its result does not hold. A speech recognition row shows **RTFx** and the
**Pipeline latency** of one step.
LLM and VLM rows show three lines: **TPS** (generation speed in tokens/s),
**TTFT** (time to first token), and the input they were measured on. Text
Generation rows show the 128-token input, the smallest one measured. Visual
Question Answering rows show the image workload with its image size. A
speculative model is measured on datasets, so its row shows the range across
them and names them. Open the model for each workload's exact result.
Both views share search and filters. The table groups models by task, with the
same model-family ordering inside each group. Models with multiple tasks appear
in every applicable group; selecting a task filter shows only that group. The
model count counts unique models, and precision changes apply to every copy of
the model. Build history keeps its existing list.
Task labels use a single blue accent in light and dark mode; model names and
table task headings stay neutral.
Model cards show a blue outline and soft blue glow on hover in both themes.
Model metadata uses small tinted chips: blue for tasks, orange for precision
and purple for model type; other metadata stays neutral.
Dropdown menus use matching text and backgrounds in both themes.
Filter dropdowns stay neutral after mouse selection; keyboard use shows a neutral focus outline.
The selected precision tab has a soft blue fill and border.

A family card shows four things:

| Card element | Source |
| --- | --- |
| Image | First available model hero in the existing model order |
| Name | Architecture `display_name` in `taxonomies/model-taxonomy.yaml` |
| One-line description | Architecture `description` in the same taxonomy |
| Task labels | Union of tasks of the family's currently available models |

Descriptions cover the whole family. Historical catalogs without them omit the
description. No extra family image or maintained model list is needed.

Individual model cards use the model directory:

| Card element | Source |
| --- | --- |
| Image | `hero.png`, 1200x480 |
| Name | `display_name` in `model.yaml` |
| One-line description | `description` in `model.yaml` |
| Task labels | `tasks` in `model.yaml` |

Keep the name short and leave input sizes out of it; the build profile carries
them. Write the description as one plain sentence about what the model does.
Changing the name, description, or hero does not recompile or remeasure any
build, because none of them is part of a fingerprint.

The search field matches model, build-profile, and component names and the taxonomy
labels and family descriptions. Task, Model family and Compiler filters sit beside the cards. Compiler
lists the Model Compiler versions of the shown builds. Developer view also
shows Branch and Build history directly in the filter panel. Customer
view keeps Task, Model family and Compiler, and adds Platform and Neat Core. They open on the newest
platform and its default Core release, and a chosen release stays in the URL as `platform`
and `core`. In the developer view the two filters show the one platform and Core version
the selected branch's catalog was built with. Both filters are hidden when the catalog
records neither. Category filters list the values the
loaded builds use and are hidden when fewer than two remain. Selecting a task
narrows Model family to the families with that task, and selecting a family
narrows Task to that family's tasks; developer controls
stay visible even when only one branch or compiler is available.

**Compare** in the top bar explores all model variants for one task. The
chart shows all measured precisions together. Hover over a point to see the model,
variant, throughput and accuracy. Accuracy is the vertical axis and throughput
in inferences/s is the horizontal axis. The dataset and its variant appear below
the chart title. Accuracy is grouped by dataset and metric; **Dataset & metric**
at the top right names the group on every task and selects one when a task has several. The axis title gives the
metric's unit and says "lower is better" for an error metric such as EPE.
A multi-component model shows its [whole-model result](benchmarking.md#multi-component-models), with all its components running as one pipeline. Select up to three points or use the compact
**Add model** selector to show detailed measurements, including power and memory.
Remove a selected variant using the × in its table heading or its chart label.
The chart labels only selected variants plotted against its current dataset and metric.
Selections without matching accuracy or throughput appear only in the comparison table.
The graph, table and model selector update together. The link
preserves the task and selected variants. Text Generation and Visual Question Answering
compare parameters in billions against generation speed for matching workloads.
Image comparisons use each model's encoder resolution, listed in its tooltip and table.
A workload selector appears when several text buckets or datasets are available.
The Task menu leaves out tasks with no comparison yet, such as the audio tasks. Multimodal detectors can still join a vision-task comparison.

On a phone, the section navigation shortens **Developer docs** to **Docs**.

On the first visit, a cookie notice asks whether to allow optional Google Analytics
cookies. The choice is shared with the rest of the Developer Center, so a visitor who
already chose there is not asked again. The browser works either way, and
**Cookie preferences** at the bottom of the page changes the choice later.

## The model page

Selecting an individual model opens its page. The page is built to be read at a glance:
each section shows its key facts directly, and longer detail sits in a card that
opens in place. A closed card shows a ›, its name, a few values from inside it, and
**Show details**. Its outline turns blue under the pointer. The closed
**Performance Details** card shows the p99 latency, the peak SoC temperature, the
CPU load, and the peak MLA memory. The header places the model image beside its
name, tags, and description in both UI modes; narrow screens stack them. The
variant selector follows, and below it the download action. When every component passed
validation, **✓ Package verified** stands beside the action, or **✓ Deployment verified**
for a model folder. Its tooltip says what was checked. An outlined **Run the model**
button beside **Download** opens [the steps in a dialog](#run-the-model). The row
below holds up to four thinly outlined links that open in a new tab: **Hugging Face** or
**Original model**, **Paper**, **GitHub**, and **Example app**. A model whose `model.yaml`
names an `example_app` shows **Example app**, which opens that example on the Apps portal.
The tags name what holds for every variant:
tasks, model family, model type and license. The download dialog offers an outlined **Copy CLI command**
button with a copy icon alongside browser downloads where available. The copied
command names the selected branch in the developer view. In the customer view it
names no branch, because `sima-cli` downloads from `main` by default. It downloads from Main's
current catalog, so for a release other than Main's newest it can fetch a different build. A package dialog names the model, summarizes the variant
and size, and shows a quiet filename block and license line with a **Download**
action, in both views. Dialogs and action buttons use softly rounded corners.
The model's License section retains attribution in both views. Dialog actions
place Cancel on the left, Copy CLI command in the middle and Download on the right.
A model with several build profiles shows
one tab per profile, labelled with its variant ID in uppercase, such as
**W8A8**. Profiles with a W8A8 component come first and the page opens on the
first tab, whatever order `model.yaml` declares. A line under the tabs says that
Performance and Accuracy are shown for the selected variant. **Download** below the
selector downloads the selected variant, and the Performance and Accuracy titles name
that variant. If no package covers all components, choose **Download** beside
each file in the dialog.
A model whose license does not permit redistribution has no download action. The page
shows **Download restricted by license** in that place, which jumps to the License
section, and its Details section has no package card. The **GitHub** link opens
the model's folder at the commit the README comes from. The original-model link
opens the page `upstream.model_card` names. It reads **Hugging Face** for a Hugging Face
page and **Original model** for any other host, such as a GitHub release page. A model
whose `model.yaml` names an `upstream.paper_url` also shows **Paper**, which opens the
research paper or technical report. LLM and VLM pages show
the selected build's maximum context length (input plus output tokens) and image
input resolution directly below the variant selector. Native deployments supply
their verified settings, including fixed image resolutions without compiler
overrides; other builds show their recorded compile parameters. Sections appear
in this order:

1. **Overview.** The text of the README's `## Overview` section, without a
   title of its own, including
   any model-specific note about changing context length or image resolution
   during compilation. The **Inputs**, **Outputs**, and **Building applications**
   sections appear inline from the
   rest of the README after its checksum is verified, so the title, hero, and
   overview are never shown twice. The README follows the
   [README requirements](model-readme.md).
2. **Performance.** One whole-model result for the selected build profile,
   read from the profile's [model report](benchmarking.md#workload-and-measurements).
   The tiles of a model that Core measures are:
   - **Pipeline throughput** counts results per second with several inputs in flight.
     The [workload](benchmarking.md#what-one-sample-covers) in the CSV names the
     timed steps. Earlier scripts may have run one input at a time.
   - **Accelerator-only latency**: the mean time the MLA spends executing the compiled
     model, the sum of the stages' `latency_us` values
     ([MLA profiling](benchmarking.md#mla-profiling)). A model measured as a whole across
     several components, such as RF-DETR, has no single value, and a result can lack
     the MLA timings. Both show **Pipeline latency** here: the mean time for a single input
     to pass through the measured steps.
   - **SoC power**: the MLA rail plus the SoC VDD rail, both measured, plus a
     fixed 0.5 W estimate for the SoC's interfaces, such as PCIe, Ethernet, DDR,
     and camera. The estimate stands in for the rails that feed them, which SoC
     power leaves out.
   - **Inferences/Watt**: the pipeline throughput in inferences/s divided by SoC
     power in watts, shown without a unit.

   A speech recognition model shows RTFx and the mean latency of one step in
   place of the first two, and no inferences per watt. Its Performance
   Details list the step's audio features, encoder, and decoder latency when the
   report holds them. Energy per
   inference, which uses SoM power, is in the CSV. The line below them says when the result was
   measured; the workload the report records is in the CSV. In the developer UI it also links the commit and GitHub workflow
   of the run that measured the profile. A benchmark run is reused until its
   [benchmark fingerprint](benchmarking.md#ci-and-registry-publication) changes, so that
   commit can be later than the build's. A profile with no result shows **Not measured at
   this revision.**
   LLMs and VLMs show TTFT, prefill and generation tables for text, with image timings
   in a separate table. TTFT headings explain time to first token in a tooltip.
   Speculative models compare **Baseline** with **MTP**, **DFlash** or **EAGLE3**
   when the compiled build identifies its method. The baseline is the target
   model without speculative decoding. A run that measured a subset shows each
   dataset's prompts as "50 of 1,319".
   Generation speedup excludes prompt
   processing and the first token; draft contribution is the percentage of
   generated tokens accepted from the draft model. Measurement details show
   each workload's telemetry for both deployments. Each CSV identifies its own
   model, build profile and decoding role; filenames include the workload and
   role to distinguish the exports.
   When the report includes MLA layer stats, **Runtime Layer Analysis**
   shows one full-width table with **Compiled layer / Execution time (µs) / Share (%)**
   headings. Each execution-time cell shows its exact value above a thin bar,
   colored by operation family with a compact legend. Families are inferred from
   compiled names: Convolution, Matmul / Einsum, Activation, Pooling, Elementwise,
   Tensor layout, Normalization, Resize, Reduction, Input / output and Other.
   Matching follows the named operation, rather than searching the whole string.
   Compiler-generated slice/concat vertices are Tensor layout even when their names
   reference another computation. Segments retain their computation's family;
   placeholders and `_output` vertices are Input / output. Fused `conv2d_add_relu`
   is Convolution, while `add_relu` is Elementwise. Nested reshape transformations
   stay Tensor layout. Unrecognized operations use Other. This is a display
   classification, not a source-graph operator mapping or consumer-time attribution.
   The benchmark API filters out input placeholders but retains `_output` entries;
   the Input / output family in those reports therefore describes output handling.
   Local previews use synthetic layer profiles covering the ten recognized families for UI
   review; those profiles do not represent the selected model's actual graph.
   The legend shows families present in the component and stays
   unchanged when filtering. All bars share a time axis from zero to the rounded-up
   maximum execution time, with a midpoint tick on desktop. Desktop columns have equal
   widths and aligned starting points; narrow screens reserve space for percentages.
   Rounded bars, a quiet axis line, soft row separators and a hover highlight help
   follow each layer's measurements across the row.
   Hovering anywhere on a layer's row emphasizes its matching family in the legend,
   without shifting the labels. Moving between cells preserves the emphasis; it
   clears when the pointer leaves the row.
   **Runtime order / Slowest layers first** changes the row order; Runtime order
   follows the reported layer sequence, and Slowest layers first is the default.
   The bar scale stays fixed when filtering or reordering. Name
   search and a minimum-time slider preserve the selected order.
   Each layer also identifies its stage and compiler position. The summary shows
   profiled MLA time, the layer count (including zero-time entries), and the ten
   slowest layers' share. Filtering preserves the totals, bar scale and percentage
   denominator. These timings come from a separate profiling pass; they are not
   a partition of headline latency. Compiled layer names may differ from ONNX
   operators. Historical reports without stats omit this section.
   In developer mode, **MLA Utilization** follows Runtime Layer Analysis. Like the
   layer summary, it shows each component's totals as tiles, each explained behind
   an (i) mark: utilization (effective TOPS as a share of the MLA's peak: 50
   TOPS for a w8a8 component, and a quarter of that, 12.5 TOPS, for one with
   BF16 activations, whose multiplies take four times the cycles), effective
   TOPS (the simulator's count of operations that contribute to the result,
   divided by the MLA time Core measured on the board), packing (their share of all operations the MLA executes), and the
   measured MLA time. **Details** opens a table of each MLA stage's measured and
   simulated latency, effective operations, packing, effective TOPS, and
   utilization. For a single-component model, the summary gives the effective TOPS
   the model sustains at its measured throughput, counting one MLA run per batch in
   the execution plan.
   A component whose stages were not
   measured or simulated, or whose board and simulator stages differ, says so instead.
   Customers do not see this section, because its rates rest on a simulator estimate.
   **Performance Details** has two cards on the left.
   **Performance** shows the pipeline throughput, the pipeline latency as
   mean / p50 / p95 / p99 in one row, and the accelerator-only throughput and
   latency. The accelerator-only throughput is the batch size divided by the
   accelerator-only latency. A component without a `latency_us` above 0 for every MLA stage
   has neither. **CPU** shows the core count, the load over all cores and on the
   busiest core, and a bar per core with its average and peak. On the right,
   **Power** shows the average and peak of SoM power, the sum of all SoM rails
   with the SoC included, and of SoC power, as two lines. Rails peak at different
   moments, so the SoC peak adds up the peaks of its two rails and the 0.5 W, and is an upper bound. The
   developer UI also shows what they are made of, with SoC power indented under SoM. A bar splits the average SoM
   power by rail, with the two SoC rails in one block outlined like the SoC
   row's mark. MLA and Non-MLA (the VDD rail) are rows under SoC, and add up to
   SoC power with the 0.5 W estimate. The other SoM rails follow at the SoC's
   level, each coloured like its part of the bar. Below **Power**, **Temperature (Junction)**
   shows the hottest on-die SoC sensor reading for each sample as an average and a peak.
   **Memory** has MLA and
   DSP memory, which add up, and the board's Linux memory. The customer UI
   leaves out Linux memory, MLA and rail power, and SoM temperature, here and in the CSV.
   Readings other than latency and throughput cover
   the throughput pass. The (i) mark beside a reading or
   rail explains what it measures. The footer lists the telemetry (the
   Sentinel version and the samples behind the board readings, or why they
   are missing) and the runtime. Beside it, **Raw result** downloads the
   model report and **Download CSV** saves one table of the result's context,
   every metric, each component's accelerator-only throughput and latency, SoC power, Inferences/Watt, every SoM rail, every CPU core, and all compiled layer timings.
   A metric the browser does not place in the tiles or the cards appears under **Other measurements**,
   so a new metric shows up without a browser change. The developer UI lists the
   SoM temperature there.
   **DevKit**, last on the right, shows the MLA clock, the CPU clock, and the SoM memory
   the result was measured with, which the CSV also lists. A result from before results
   recorded them has no DevKit card.
   Runtime Layer Analysis sits below Performance Details, followed by an **Execution Graph** disclosure that
   draws the steps the component runs, from input to output, each tagged with the
   processor it runs on: MLA, DSP, or CPU. The step on the MLA is the **Compiled Model**. Its summary
   lists those processors. The diagram uses the available width, with equal-width
   Input and Output boxes and **Details** beside it. This button opens a
   table of the tensors passed between steps with their data type, shape,
   scale, and zero point. Hover, focus or tap a processing stage for a short explanation of
   what it does. The badge at the bottom shows **CPU** alone or pairs **DSP** or **MLA**
   with its description. The top accent
   line and badge use the same colour as the graph. Input and Output have no tooltips.
   Tensor information stays under Details. A
   multi-component model whose `model.yaml` declares a `pipeline` also shows
   a closed **Orchestration Details** row after **Execution Graph**.
   Opened, it draws every step from input
   to output as one row on a vertical line, labelled with the processor it
   runs on: each numbered component **(MLA)**, and each step your application
   runs **(CPU)**, such as RF-DETR's **Top 300 proposals**.
   An info mark beside the Performance title says the result was measured on the
   DevKit, running the compiled model with the Neat Model API, or with LLiMa for an
   LLM or VLM.
   The tiles, context line, and **Performance Details** are the
   [whole-model result](benchmarking.md#multi-component-models), with the
   components and CPU step running together. The Performance card lists each component's
   accelerator-only throughput and latency. When each component was also measured alone, with Core's benchmark of
   that component on its own, the same card lists its throughput and latency under the
   **Pipeline throughput** and **Pipeline latency** rows, one row per component in
   the order it runs. They do not add up to the whole model. **Runtime Layer Analysis**,
   **MLA Utilization**, and **Execution Graph** each switch between the
   components, and **Download CSV** lists each component's readings alone and its
   layer timings.
3. **Accuracy.** One table for the selected variant, with a row for each dataset the
   run evaluated, in `model.yaml` order. Each dataset is named as its
   [`datasets/<id>.yaml`](datasets.md#required-accuracy-metrics) names it, such as
   **COCO 2017**. Datasets that share that name go by their `model.yaml` names.
   **Samples** is the number of samples the run evaluated, such as
   **5,000**, or **500 of 5,000** when it evaluated a sample of the split. The other
   columns are the first four metrics in their units (ratios as percentages, EPE in
   pixels, D1-all in percent), each marked ↑ when a higher score is better and ↓ when
   a lower one is. A dataset without one of these metrics shows a dash.
   The number in brackets after a score is its difference from a reference score on
   the same dataset: **4.70% (+0.08)** is 0.08 percentage points above the reference.
   The page subtracts the two scores as it shows them, and **(±0.00)** means they show
   the same number. The reference is the dataset's measured baseline. The page never
   shows a published upstream score or compares one with a DevKit score; those stay in
   `model.yaml` for engineers. A score on a dataset without a baseline has no brackets.
   The caption names the reference and the units of the
   differences. For example, it gives EPE differences in pixels and D1-all differences
   in percentage points. It includes the note for each baseline used,
   such as a decoding difference that adds to the gap. Point at a difference, or move the keyboard focus to it, to read
   the reference score. Both views show the differences. On a screen narrower than
   840 pixels, each dataset is a block that lists its scores under one another.
   Above the table are the date of the measurement and, in the developer UI, the
   commit and GitHub workflow of the run that measured it. An info mark beside the
   title says how the result was measured: the compiled model ran on the DevKit and
   was evaluated on each dataset using the stated number of samples. The catalog table
   and **Compare** use the first dataset.
   In the developer UI, each dataset's **Evaluation details** explains the coverage
   (full when the run evaluated every sample of its split, sampled otherwise), names
   the Dataset Registry archive, such as **coco-2017 val**, and lists
   the remaining metrics, each with its measured baseline when `reference_metrics` in
   `model.yaml` records one for the measured dataset. The **Baseline** rows list each
   baseline entry with its dataset, conditions and script. A build with no accuracy
   result yet shows only the baseline scores.
4. **Details (developer UI only).** The package with its size, checksum, and download buttons.
   A package downloads as a ZIP of its MPKs. A single-component build published before
   packages became ZIPs downloads as its MPK.
   Then come rows for build provenance (the commit and workflow that compiled the
   build), source models, the package's numerical fidelity, and each
   component's files, checksum, and compile parameters.
5. **License.** The license name, one sentence on what the license asks,
   and the attribution.

A section that has no data, such as Accuracy for a model with neither an
accuracy result nor a baseline, is left out.

For models declaring `performance.scope: components`, the Performance section
shows a component selector. Each selection has its own throughput, latency,
power, memory, workload and telemetry, with no combined score. The catalog table
lists the components' measurements separately. Models using the default
whole-model scope, such as RF-DETR, keep their pipeline-level result as the
headline, in the catalog table, and in **Compare**, with each component alone
listed in its Performance card on the model page.

### Run the model

**Run the model** beside **Download** opens a dialog titled with the model's name. It lists
the steps from the package to a first result on a DevKit. Each command has a **Copy** button.
The steps scroll inside the dialog, and **Close** or Escape returns to the model page.
**Download** in the first step opens the download dialog, and closing that one returns to the steps.

What the dialog shows depends on the model:

- A model with a `scripts/inference.py` shows where to get the package and the script.
  It then shows the command that prepares the package folder and the run command. The
  site build reads the run command from the script. The last step links
  [Run inference on one image](getting-started.md#run-inference-on-one-image). A model
  with a `requirements-performance.txt` also links that file and shows the command that
  installs it. If the script imports OpenCV, a hint follows the run command. It shows how to
  install OpenCV when the DevKit's PyNeat environment lacks it.
- LightGlue and SuperGlue need a second model. They link
  [Match two images](getting-started.md#match-two-images) in place of the script and
  its commands.
- An LLM or VLM shows the `sima-cli` command that downloads its folder and the
  `llima run` command that starts it. Without a download, the page has no button.
- A model whose license does not permit redistribution links the compile steps in
  place of the download.

Whisper models, and models without a `scripts/inference.py`, do not have this button.

### Model folder downloads

A directory package opens a **Download model folder**
dialog explaining that the model is provided as individual files in a folder,
similar to a Hugging Face repository. This applies to any directory package,
including Whisper, LLMs, and VLMs. The dialog shows its file count, total download
size, and a copyable `sima-cli models download` command. The command uses the selected branch and adds `--stg` for
the staging registry. Commands are offered for the current catalog deployment;
historical builds point to the current variant instead. Folder downloads
require sima-cli 2.1.19 or later to download the files in parallel and assemble
the model folder.
The CLI verifies the manifest and each file and recreates their relative paths.
[Download a model with sima-cli](downloading-models.md) shows the commands.
The displayed size covers all deployment files; **Manifest SHA-256** identifies
the index. MPK and ZIP packages keep their browser download flow.

When the registry resolves a deployment to Hugging Face, the dialog links to
its pinned repository revision and optional subdirectory. This location is
separate from the original source checkpoint linked in the page header.

A feature branch shows its finished on-demand builds before they are promoted.
Develop and Main show only promoted on-demand builds. See
[Model promotion](model-promotion.md).

## Preview your model locally

`artifact-browser/preview.py` serves the browser with a local registry API built
from `models/`. It shows your model's card, README, hero, build profiles,
packages, provenance, and accuracy and fidelity declarations as this checkout
defines them. Run IDs, timestamps, sizes, and measured values are synthetic. It
needs a Python environment with the repository installed:

```bash
python -m pip install .
```

```bash
python artifact-browser/preview.py
```

Open the URL the script prints, find your model in the catalog, and open its
page. The preview is for checking content and layout. The real numbers come
from CI after merge.
