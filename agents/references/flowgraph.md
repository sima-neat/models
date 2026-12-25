# Drawing a pull request flowgraph

Every non-trivial pull request draws a flowgraph in its `## Flow` section, as
[`models-write-pr-description`](../skills/models-write-pr-description/SKILL.md) says, and a review
compares it with the changed files. A model pull request answers: "How does an input become a
result in `<model_id>`?" at the altitude of `pipeline` in `model.yaml`, never the operators inside
a component. A shared tooling, CI, or browser pull request answers: "How do the changed scripts,
workflows, tests, and consumers connect?".

## Contents

- [Format](#format)
- [Model flowgraphs](#model-flowgraphs)
- [Shared tooling, CI, and browser flowgraphs](#shared-tooling-ci-and-browser-flowgraphs)
- [Text layout (optional alternative)](#text-layout-optional-alternative)
- [Examples](#examples)

## Format

Use a `mermaid` flowchart (`flowchart TD` or `flowchart LR`) in GitHub pull request descriptions so
reviewers read the flow visually in one glance. A fenced `text` box-drawing block (at most 100
columns wide) is also acceptable when a terminal-friendly graph is preferred.

Mermaid rules for pull requests:

- Quote any node label that contains parentheses, brackets, or colons, such as
  `model["model (changed)"]`.
- Group compiled MLA components inside `subgraph MLA ... end`, and leave inputs, host steps, Neat
  decoders, and outputs outside it.
- Keep labels concise and avoid HTML tags inside labels.
- Mark changed parts with `(new)`, `(changed)`, or `(removed)` on the node or edge label.

Under any graph (Mermaid or text), write one line per part or path worth the reviewer's attention,
using the graph's names. For a model graph, include a line stating which steps timing covers and
which CPU steps it leaves out.

## Model flowgraphs

- One box per model component, named by its ID in `compilation.components`, or `model` for a
  single-component model.
- One box per host step between components, named as its `cpu` entry in `pipeline` names it,
  such as `Top 300 proposals`.
- One box for the Neat decoder when the README's Postprocessing names one, such as
  `BoxDecode YoloV26`.
- One input box first and one result box last, named from `modalities` in `model.yaml`. A
  single-component model is a short graph: input, `model`, the decoder if any, and the result.
- Label every arrow with what moves: tensor names, shapes, and format, such as
  `proposals: 300×4` or `640×640×3 RGB, 0 to 1`. Names and shapes come from `model.yaml` and
  the README's Inputs, Between the components, and Outputs sections. Leave out a shape that
  neither states. Write a shape as `H×W×C` or `rows×values`, in the README's order.
- A tensor that passes from one component to a later one without a host step gets its own line
  beside the host step, such as RF-DETR's `backbone_features`.
- Put a change marker after a box name or an arrow label: `(new)`, `(changed)`, or `(removed)`.
  A changed shape, name, or format marks its arrow. A changed recipe, surgery, or precision marks
  its component.

## Shared tooling, CI, and browser flowgraphs

When a pull request changes shared tooling, workflows, tests, or browser code instead of a model
folder, draw the end-to-end path the change introduces or rewires:

- One node per workflow job, CLI command, script, test suite, or external consumer (`sima-cli`,
  Model Browser, Vulcan registry) that the change touches.
- Label each arrow with the artifact, data, or gate that moves across it (for example,
  `catalog JSON`, `portal build`, `exit 1 on failed build`).
- Put `(new)`, `(changed)`, or `(removed)` on every node or arrow the diff alters so a reviewer
  sees the blast radius without reading a wall of prose.

## Text layout (optional alternative)

- Put the graph in a fenced `text` code block, at most 100 columns wide, running top to bottom
  from the input.
- Draw a boundary, `╭┄╮ ┆ ╰┄╯`, labelled `MLA`, around the compiled components. The input, host
  steps, the Neat decoder, and the result sit outside it, so a host step between two
  components splits the boundary in two.
- Boxes use `┌ ┐ └ ┘ ─ │`, lines use `─ │`, joins use `┬ ┴ ├ ┤ ┼`, and arrowheads `► ◄ ▼ ▲`
  touch the box they point into. Use spaces only, no tabs, emoji, or ASCII `+-|` boxes.
- Draw a graph of more than four boxes with a short script that places boxes by row and column.
  The graph is done when every line of each box has the same width and no line passes 100
  columns.

## Examples

A single-component model in Mermaid ([`models/yolo26n`](../../models/yolo26n)):

```mermaid
flowchart TD
  in["RGB image"] -->|"letterboxed 640x640x3 RGB, 0 to 1"| model
  subgraph MLA
    model["model (changed)"]
  end
  model -->|"bbox_0..2, class_logit_0..2"| dec["BoxDecode YoloV26"]
  dec -->|"boxes, classes, scores"| out["Boxes and class scores"]
```

- Timing runs from the 720p frame through `BoxDecode YoloV26`.

A shared tooling and CI change in Mermaid:

```mermaid
flowchart LR
  diff["PR diff"] -->|"changed paths"| verify["scripts/verify.py browser (new)"]
  verify -->|"portal build"| checks["portal-checks.mjs (new)"]
  preview["preview.py (changed)"] -->|"customer HTTP fixture"| cli["test_sima_cli.py (new)"]
  push["Branch push"] -->|"plan, compile, benchmark"| orch["Orchestrator jobs"]
  orch -->|"job results"| gate["Build results job (new)"]
```

[`models/yolo26n`](../../models/yolo26n) in text format:

```text
How does an input become a result in yolo26n?

   ┌───────────────────────────┐
   │ RGB image                 │
   └───────────────────────────┘
                 │ letterboxed to 640×640×3 RGB, 0 to 1
╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ MLA            ▼                                            ┆
┆  ┌───────────────────────────┐                              ┆
┆  │ model                     │                              ┆
┆  └───────────────────────────┘                              ┆
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
                 │ bbox_0 to bbox_2: 80×80, 40×40, 20×20 cells × 4 distances
                 │ class_logit_0 to class_logit_2: the same cells × 80 logits
                 ▼
   ┌───────────────────────────┐
   │ BoxDecode YoloV26         │
   └───────────────────────────┘
                 │ boxes, classes, scores
                 ▼
   ┌───────────────────────────┐
   │ Boxes and class scores    │
   └───────────────────────────┘
```

- `model` ends at the raw one-to-one heads, at strides 8, 16, and 32. The surgery cut the
  in-graph decode and TopK.
- `BoxDecode YoloV26` runs the README's Postprocessing steps for the application
  and both benchmarks. Timing ends at native decoding. Accuracy converts frame
  corners to COCO boxes and maps class indices to category IDs.

[`models/rf_detr_nano`](../../models/rf_detr_nano) has two components and one host step:

```text
How does an input become a result in rf_detr_nano?

   ┌───────────────────────────┐
   │ RGB image                 │
   └───────────────────────────┘
                 │ stretched to 384×384×3 RGB, ImageNet mean and standard deviation
╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ MLA            ▼                                                      ┆
┆  ┌───────────────────────────┐                                        ┆
┆  │ backbone                  │────────────────┐                       ┆
┆  └───────────────────────────┘                │                       ┆
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
                 │ proposal_scores: 576         │ backbone_features
                 │ proposal_boxes: 576×4        │
                 ▼                              │
   ┌───────────────────────────┐                │
   │ Top 300 proposals         │                │
   └───────────────────────────┘                │
                 │ proposals: 300×4             │
╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ MLA            ▼                              ▼                       ┆
┆  ┌─────────────────────────────────────────────────┐                  ┆
┆  │ decoder                                         │                  ┆
┆  └─────────────────────────────────────────────────┘                  ┆
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
                 │ dets: 300×4 boxes as (cx, cy, w, h), fractions of the image
                 │ labels: 300×91 class logits
                 ▼
   ┌───────────────────────────┐
   │ Boxes and class scores    │
   └───────────────────────────┘
```

- `Top 300 proposals` keeps the 300 highest `proposal_scores`, ties to the lower index, and
  gathers those rows of `proposal_boxes`.
- `backbone_features` reaches the decoder without a host step.
- Timing runs from the 720p frame to the boxes and scores, including both CPU steps.
- No Neat decoder runs. The application turns `dets` and `labels` into boxes with the README's
  Postprocessing.
