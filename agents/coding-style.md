# Coding style

A reviewer, and the next contributor, read a model's scripts to learn what the package does to
the upstream model and how its numbers were measured. Write each script so that reader follows
it in one pass. This page holds the readability rules every model script, every baseline and
the shared Python under `tools/` follow. Which file owns each step is in
[model scripts](references/architecture.md#model-scripts), and each script's interfaces and
shape are in the [script guides](#script-guides).

Add a helper, option, guard or fallback only when a real caller needs it. If a test
would add a branch or parameter to a customer example, first try the existing public
entry point. Keep test setup in the tests. Where an older script differs from a rule
here, the rule wins. [`rules.md`](rules.md#rules-no-check-catches) owns the rules CI cannot catch, and these
rules assume them.

## Contents

- [How the code reads](#how-the-code-reads): imports, grouping, intermediate results, orchestration,
  tracing, searching loops, names, errors, owners, conditions, comments, reachability
- [Every script](#every-script): docstring, choices and errors
- [Script guides](#script-guides)

## How the code reads

A violation is code a reader misreads or cannot follow. A name that only differs from the one
you would pick is not one. Each pair below shows one piece of code twice, and code that matches
a pair takes the shape of its good side.

### Imports

Put imports once at the top of the module, after the docstring and any
`__future__` imports. In `inference.py`, `accuracy.py` and `performance.py`, this
includes `from inference import …`, PyNeat, paired models and packages used by
only one helper. Keep imports out of `main()`, methods and other functions.

If a host imports scoring or decoding code without PyNeat, guard the device
imports at module level. Catch only the missing optional package. Re-raise
missing transitive dependencies and let the standalone command fail clearly.
For example, [YOLO26n OBB](../models/yolo26n_obb/scripts/accuracy.py) imports the
detector once so `main()` starts with argument parsing.

Use `if TYPE_CHECKING:` only for names used exclusively in annotations.
Outside these three scripts, a dependency may need setup before import.
For example, a converter sets offline mode before importing Ultralytics.

### Group related operations

Keep related assignments together. Use one blank line between independent guard clauses,
between validation and computation, and between distinct processing steps. In a function
with several steps, leave a blank line before the final return. Keep a condition with
the action it controls.

In a detector constructor, a reader should be able to find the preprocessing and
decoder settings without reading every assignment.

```python
self.top_k = top_k
self.score_threshold = score_threshold

options = pyneat.ModelOptions()

options.preprocess.kind = pyneat.InputKind.Image
options.preprocess.input_max_width = max_frame_width
options.preprocess.input_max_height = max_frame_height
options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
options.preprocess.resize.enable = pyneat.AutoFlag.On
options.preprocess.preset = pyneat.NormalizePreset.ImageNet

options.decode_type = pyneat.BoxDecodeType.Detr
options.top_k = top_k
options.score_threshold = score_threshold

self.model = pyneat.Model(str(mpk), options)
self._runner: Any | None = None
```

The preset names the normalization. Add a comment only if the reader needs to know
why this model requires that choice or what could break if it changes.
Use underscores to group large decimal values by thousands, as in
`INFERENCE_TIMEOUT_MS = 120_000`. Keep the unit in the name.

In this shortened RF-DETR example, the order matters. Ranking happens before filtering.
The first version hides that decision among the checks and calculations.

```python
# Bad
if labels.dtype != np.float32:
    raise ValueError(f"expected float32 logits, got {labels.dtype}")
if not np.isfinite(labels).all():
    raise ValueError("non-finite logits")
scores = (1.0 / (1.0 + np.exp(-np.clip(labels[0], -80, 80)))).ravel()
order = np.argsort(-scores, kind="stable")[: cls.RANKED_PAIRS]
return order[(~np.isin(order % cls.CLASSES, cls.UNUSED_CATEGORIES)) & (scores[order] >= score_threshold)]
```

```python
# Good
if labels.dtype != np.float32:
    raise ValueError(f"expected float32 logits, got {labels.dtype}")

if not np.isfinite(labels).all():
    raise ValueError("non-finite logits")

logits = np.clip(labels[0], -80, 80)
scores = (1.0 / (1.0 + np.exp(-logits))).ravel()
order = np.argsort(-scores, kind="stable")[: cls.RANKED_PAIRS]

valid_categories = ~np.isin(order % cls.CLASSES, cls.UNUSED_CATEGORIES)
above_threshold = scores[order] >= score_threshold

return order[valid_categories & above_threshold]
```

### Make intermediate results visible

Treat the configured line length as an upper limit. Never combine steps just to save
lines. Give meaningful intermediate results names that describe what they hold.
Keep a lambda for a simple expression. When it combines several operations, give
the operation a name and show the steps in a function. Compute values before
logging them so the format string shows only what the reader will see.

```python
# Bad
images = accuracy.prefetched(lambda record: preprocess((image_dir / record["file_name"]).read_bytes()), records)
log(f"{count}/{len(records)} images, {(time.monotonic() - started) / count * 1000:.0f} ms/image")
```

In this baseline, the loader captures the image directory. Keep it inside
`predict()` so the reader sees what each worker does and where the timer starts.

```python
def predict(infer: Inference, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return preprocess(path.read_bytes())

    rows = []
    total = len(records)

    started = time.monotonic()
    images = accuracy.prefetched(load_image, records)

    for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
        logits, boxes = infer(image)
        detections = decode(logits, boxes, record["id"], record["width"], record["height"])
        rows.append(detections)

        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    predictions = np.concatenate(rows)
    elapsed = time.monotonic() - started
    return predictions, elapsed
```

### The main function reads as its steps

Keep orchestration functions at one level of abstraction. A reader should be able
to follow how things are done at SiMa from `main()`, `infer()`, `compile_model()`,
`prepare_model()`, or `convert()` without opening the helpers. For example, an image CLI
selects inputs, runs inference and prints results. Keep buffer sizing and runner setup
together in the step that runs inference.

Pack every supporting function that does not teach a customer how things are done at SiMa
(such as CLI argument parsing, config and export validation, ONNX graph indexing and
annotation plumbing, MPK byte-size tables and audits, subprocess management, dataset I/O,
queues, runner plumbing, and report assembly) into that stage's `scripts/utils/<stage>_helpers.py`
so every stage script stays short, crisp, and crystal clear. Keep direct AFE calls, named
graph rewrites, `Model.benchmark()`, clocks and `TelemetryMonitor`, `subset.sample`, and
model or precision choices visible in the stage script. Never add a one-line forwarding
wrapper that only passes identical arguments to one function, and keep `inference.py`
standalone with no `utils/` imports. When a new step mixes SiMa workflow and supporting
mechanics, separate them in the same change.

```python
# Bad: the reader has to find where each step starts and ends.
def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    model = load_metadata(MODEL_DIR)
    profiles = [profile for profile in model["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    parameters = next(item["parameters"] for item in profiles[0]["components"] if item["id"] == COMPONENT_ID)
    precision = str(parameters["precision"])
    ...
```

```python
# Good
def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    model = load_model(onnx_source(str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}), target=gen2_target)

    images = prepare_calibration_data(dataset, parameters["calibration_samples"])
    calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): images}))

    quantized = model.quantize(
        calibration_data=calibration_data,
        quantization_config=quantization_config(parameters),
        model_name=f"{MODEL_ID}_{profile_id}",
        log_level=compiler_log_level(),
    )
    ...
```

```python
# Bad: loading, the export, the check against PyTorch, the split, and the writes share one body.
def convert(source, output_dir):
    processor = AutoImageProcessor.from_pretrained(source.parent, local_files_only=True)
    detector, loading = AutoModelForObjectDetection.from_pretrained(source.parent, ...)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys")):
        raise ValueError(f"Checkpoint does not match the model: {loading}")
    prepared = deepcopy(reference)
    ...
    torch.onnx.export(prepared, (sample,), str(export), ...)
    ...
```

```python
# Good
def convert(source, output_dir):
    detector, processor = load_detector(source.parent)
    reference = boxes_and_logits(detector)
    export_detector(with_fixed_position_encoding(reference), synthetic_image(processor, SEEDS[0]), export)
    image = matching_image(reference, processor, export)
    split_graphs = prepare_model(export, split_dir)
    validate_float_split(export, *split_graphs, image)
    ...
```

### Keep each operation easy to trace

Keep a helper when it owns supporting mechanics outside the SiMa workflow, owns a distinct
decision or resource, or keeps two callers consistent. Put stage-specific supporting mechanics
in `scripts/utils/<stage>_helpers.py` instead of cluttering the stage script, and inline a
one-use wrapper that only forwards identical arguments to one function.
In RF-DETR, `select_top_proposals` owns ranking and tie breaking. Let
`decoder_inputs` show both transfers to the decoder together.

```python
# Bad
@classmethod
def decoder_inputs(cls, outputs):
    features, scores, boxes = outputs
    return [features.cvu(), cls.select_top_proposals_tensor(scores, boxes)]

@classmethod
def select_top_proposals_tensor(cls, scores, boxes):
    proposals = cls.select_top_proposals(scores.to_numpy(), boxes.to_numpy())
    return pyneat.Tensor.from_numpy(proposals, copy=True, memory=pyneat.TensorMemory.EV74)
```

```python
# Good
@classmethod
def decoder_inputs(cls, outputs):
    features, scores, boxes = outputs
    decoder_features = features.cvu()
    proposals = cls.select_top_proposals(scores.to_numpy(), boxes.to_numpy())
    decoder_proposals = pyneat.Tensor.from_numpy(proposals, copy=True, memory=pyneat.TensorMemory.EV74)
    return [decoder_features, decoder_proposals]
```

### A loop that searches returns what it found

Code after a loop does not read the loop's variables. A loop that looks for a value is a
function that returns it, and the function's last line raises when nothing matched.

```python
# Bad: seed and sample are read after the loop, and the else belongs to the for.
for seed in SEEDS:
    sample = synthetic_image(processor, seed)
    if matches(sample):
        break
else:
    raise RuntimeError("no seeded image matched")
validate_float_split(export, *split_graphs, sample.numpy()[0])
```

```python
# Good
def matching_image(reference, processor, export):
    for seed in SEEDS:
        sample = synthetic_image(processor, seed)
        if matches(sample):
            return sample.numpy()[0]
    raise RuntimeError("no seeded image matched")
```

### A name says what the value is

Name a value by its meaning, with its unit when it has one, in the terms `model.yaml` and the
README use. Use the same name for the same concept across scripts, such as
`model_package_dir` for the extracted package directory. Name a module constant
for its role and put it in upper case at the top of the module.

```python
# Bad
size = 640
num = int(parameters["calibration_samples"])
data = calibration_images(dataset, num)
```

```python
# Good
IMAGE_SIZE = 640
calibration_samples = int(parameters["calibration_samples"])
samples = calibration_images(dataset, calibration_samples)
```

A local name differs from every module constant by more than its case: `outputs` beside
`OUTPUTS` reads as the same thing. Two collections of one kind each say which they are.

```python
# Bad: OUTPUTS holds tensor names, outputs holds files, and graphs could be either list of files.
outputs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
graphs = prepare_model(export, split_dir)
```

```python
# Good: the files surgery wrote, and where the conversion publishes them.
output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
split_graphs = prepare_model(export, split_dir)
```

A component's ONNX file is a graph. The model is all of its graphs.

### An error names what it rejects and what it expected

```python
# Bad
raise ValueError("not enough images")
```

```python
# Good
raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")
```

### Each fact has one owner

`model.yaml` owns build parameters, `surgery.py` owns the component interface,
`calibration.py` owns calibration preprocessing and sample selection, `quantize.py` owns
how those parameters become a quantization configuration and precision marks, and `compile.py`
owns the compiler calls. When a model has
`inference.py`, its class owns the configured Neat graph and its options, which the application and
both benchmarks share.

```python
# Bad: compile.py repeats what surgery.py defines, and the two copies drift.
INPUT_SHAPE = [1, 3, 640, 640]
```

```python
# Good
from surgery import INPUT, INPUT_SHAPE
```

A DevKit script cannot import `surgery.py`, because the DevKit has no `onnx`. It restates the
value and names its owner:

```python
# Good, in accuracy.py or performance.py
STRIDES = (8, 16, 32)  # same as surgery.STRIDES
```

### A condition tests the fact the branch depends on

A component ID, a model name, or a count that stands in for the fact breaks when the next
component or model is added.

```python
# Bad: the branch is about calibration, and the test is about which component this is.
if component_id == "backbone":
    samples = calibration_images(dataset, int(parameters["calibration_samples"]))
```

```python
# Good
if "calibration_samples" in parameters:
    samples = calibration_images(dataset, int(parameters["calibration_samples"]))
```

### A comment leads with its point

Write a comment where a reader new to the model would stop and ask what a value is for or why
a step is there. Say first what the value or step does, then the reason. Put the evidence, a
number or a source, beside the value it explains. Use plain words. One line when it fits, two
when the reason needs them. Leave code that reads on its own without one.

- Never restate what the code does or what a name says. Do not use semicolons in comments.
  Put units in the name when they clarify a value, such as `SAMPLE_RATE_HZ`. Put any
  explanation beside the constant.
- A function gets a docstring only when its name and signature leave something unclear. Every
  script keeps its module docstring, because `argparse` prints it as the help text.
- Comment a constraint the reader would otherwise break, such as a rewrite that must run
  before another.
- A failure the script tolerates by design, such as a sample it skips, carries a one-line
  comment saying so.
- A workaround for something the Model Compiler rejects carries a one-line comment that names
  the limit in the words of the compiler's output.
- Describe the code as it is. How it got this way, a failed attempt, and a measurement from an
  investigation that chose nothing go in the pull request description or the issue. A comment
  may name the issue instead.
- Keep only the measurement that justifies a chosen value, because the comment is the one place
  that reason stays with the code a customer copies.
- Name no compiler or runtime source that is not public, such as its file paths or function
  names. Cite the installed Model Compiler's output or a public page instead.

```python
# Bad: no comment where one is needed. The reader cannot tell what -7.0 does.
LOGIT_FLOOR = -7.0
```

```python
# Bad: every fact is right, but the arithmetic comes first and the point comes last.
# sigmoid(-7) is about 0.00091, below SCORE_THRESHOLD, so a logit at or below LOGIT_FLOOR is never kept and the
# decoder skips its sigmoid.
LOGIT_FLOOR = -7.0
```

```python
# Good: what it does and why sit above the value, and the number sits beside it.
# The decoder skips logits at or below this floor. They can never reach SCORE_THRESHOLD:
LOGIT_FLOOR = -7.0  # sigmoid(-7) is about 0.0009.
```

### Every branch, option, and constant is reached

Each one runs from this model's entry point, or for shared code from a `model-registry` command,
a runner script, or a workflow. Remove a branch for a precision no profile in
`model.yaml` names, declared or commented out, and a helper a copy from another model left
unused. A commented-out profile keeps its branch and its `tests.yaml` entries, so restoring it
changes only `model.yaml`. A test alone does not reach it.

## Every script

- The module docstring opens with one sentence that says what the script does to which model:
  `"""Cut YOLO26n at its raw one-to-one Detect heads, before the in-graph box decode and TopK."""`.
  A script with a command line passes it to `argparse.ArgumentParser(description=__doc__)`, and
  its docstring then shows one usable command and the output it writes. An import-only module,
  such as `surgery.py`, `quantize.py` or a file under `scripts/utils/`, names its caller and
  what it provides.
- Keep a command copyable from both the Python file and its help. Use a raw docstring
  with single backslashes for shell continuations. Explain unusual inputs in a sentence
  before the command. For benchmarks, point to the DevKit setup in
  [steps 7 and 8](../docs/getting-started.md#7-measure-performance) once. Leave the
  installation instructions there. Keep the command, output path and model-specific
  choices that affect reproduction. Omit example logs and scores. Use the same build
  and paths across examples unless the stage needs a different one. Keep downloads outside
  the source tree. Use quoted shell variables for local paths, such as
  `--dataset "coco-2017-val=$dataset"`. A shell reads `<directory>` as redirection.
- Put imports, constants and types first. Follow them with the [entry functions](skills/models-write-scripts/references/workflow.md#names-ci-checks)
  and their helpers in call order.
- In an executable script, put `main()` last, just above `if __name__ == "__main__":`.
  Keep it short enough to follow the whole task. Parse arguments, call the
  [standard steps](skills/models-write-scripts/references/workflow.md#standard-step-names)
  and report the result. Keep the details inside each step.
- The entry function takes what its caller already holds, such as the verified path or the
  component's `parameters`, and returns what the caller uses next. Name the caller once in
  the module docstring, for example `"""Provide compile.py with YOLO26n's quantization settings."""`.
- A value that is a choice, such as a seed, a sample count, a tolerance, or a compiler option
  away from its default, carries a comment with its reason or the measurement behind it:
  `# Calibration draws only from cal2017, so no scored val2017 image calibrates the model.` The
  reason for a build parameter sits beside it in `model.yaml`:
  `# 1,024 backbone bins scored 0.7 COCO val2017 mAP above 2,048.`
- An error names the value it rejects and what was expected, as a recipe's own
  `model.yaml declares no build profile 'w32a32'` does. A bad argument fails through
  `parser.error`. A board script exits with `SystemExit(<message>)` when an input is missing.

## Script guides

[`models-write-scripts`](skills/models-write-scripts/SKILL.md) applies this page and lists one
guide per script, plus [workflow.md](skills/models-write-scripts/references/workflow.md) for the
path through all of them and [helpers.md](skills/models-write-scripts/references/helpers.md) for
shared and local helpers. Authors and reviewers read the same guides. Model and repository
tests follow [`models-write-tests`](skills/models-write-tests/SKILL.md).
