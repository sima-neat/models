# Coding style for model scripts

A reviewer, and the next contributor, read a model's scripts to learn what the package does to
the upstream model and how its numbers were measured. Write each script so that reader follows
it in one pass. Two model folders are the reference:

- [`models/yolo26n`](../models/yolo26n) for one component. It has every script and test file
  this page covers, and its `performance.py` selects Neat's `YoloV26` box decoder.
- [`models/rf_detr_nano`](../models/rf_detr_nano) for several components with host work
  between them: the backbone, the top 300 proposals on the CPU, then the decoder.

Two more folders are the reference for `convert.py` alone:
[`models/nemotron_3_5_asr_streaming_0_6b_80ms`](../models/nemotron_3_5_asr_streaming_0_6b_80ms)
rewrites the model in PyTorch and publishes the files its application reads, and
[`models/vit_b_16`](../models/vit_b_16) rewrites a pinned official ONNX.

Keep the code simple and keep the structure of the two references. Add a helper, option, guard,
or fallback only when you can name the build, stage, or reader that breaks without it.

Read both before writing or reviewing a model script. For a step neither example covers,
look for the same step in a model from the same family, then in one that solves the same
task. Check that the inputs and outputs match before reusing its approach.

Where a reference script or another model's script differs from a rule on this page,
the rule wins, because some older recipes
predate the rules, such as a `compile.py` without a temporary directory or an `audit_mpk`.
These rules cover ONNX models. An LLM or VLM recipe follows [LLiMa language and
vision-language models](../docs/adding-a-model.md#llima-language-and-vision-language-models).
[`rules.md` "Rules no check catches"](rules.md#rules-no-check-catches) owns what `convert.py`
exports and what `surgery.py` rewrites, what a shared helper may hold and what stays in
the recipe, the calibration sample limit, where board-only code lives, what the benchmark scripts
may import, how scripts read conversion output names, and how DevKit tests import. The rules
below assume those.

## How the code reads

This section also holds for shared Python under `tools/`. The sections after it cover model
scripts.

A violation is code a reader misreads or cannot follow. A name that only differs from the one
you would pick is not one. Each pair below shows one piece of code twice, and code that matches
a pair takes the shape of its good side.

### The main function reads as its steps

A reader learns what the build does from `compile_model` alone, and what the conversion does
from `convert` alone. Extract a step when it has a name the reader would use, such as "read the
build profile". Keep a line inline when a function name would only restate it. A change that
adds a step to a main function extracts its steps in the same change, so the function stays a
list of calls.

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
    precision = str(parameters["precision"])
    quantization = _quantization(precision, calibration_bins)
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
README use. A constant sits at the top of its module, in upper case, named for its role.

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

`model.yaml` owns build parameters, `surgery.py` owns the component interface, and
`calibration.py` owns preprocessing and sample selection. Other scripts import the value.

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

- Never restate what the code does or what a name says.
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
  A script with a command line passes it to `argparse.ArgumentParser(description=__doc__)`.
- A value that is a choice, such as a seed, a sample count, a tolerance, or a compiler option
  away from its default, carries a comment with its reason or the measurement behind it:
  `# Calibration draws only from cal2017, so no scored val2017 image calibrates the model.` The
  reason for a build parameter sits beside it in `model.yaml`:
  `# 1,024 backbone bins scored 0.7 COCO val2017 mAP above 2,048.`
- An error names the value it rejects and what was expected, as a recipe's own
  `model.yaml declares no build profile 'w32a32'` does. A bad argument fails through
  `parser.error`. A board script exits with `SystemExit(<message>)` when an input is missing.

## convert.py

- `main` reads the `--conversion` entry with `load_and_validate_model`, fetches its source with
  `Fetcher().fetch_source`, and calls `convert(source, output_dir)`. `convert` refuses an
  existing output directory.
- `validate_source` rejects a declared source other than the checkpoint or official ONNX the
  conversion expects. `requirements-convert.txt` pins the exporter
  ([pin every input](../docs/adding-a-model.md#3-pin-every-input)).
- An export passes `onnx_opset_version()` from `model_registry.dependencies` as its opset.
  `validate_export` checks the written ONNX: the opset with `require_onnx_opset_version(model)`,
  the input and output names in order, their float dtypes and static shapes, and that the file
  holds every tensor itself. A conversion that rewrites a pinned official ONNX exports nothing
  and keeps the official opset, as [`models/vit_b_16`](../models/vit_b_16/scripts/convert.py)
  does.
- When upstream ships its model code only as a file in its repository, not in a package
  `requirements-convert.txt` can pin, the conversion file set pins that file at the
  checkpoint's commit, and `convert.py` imports it from beside the checkpoint with
  `importlib`, so the reference is upstream's own code (`models/superpoint_open`).
- `convert` calls `prepare_model` from `surgery.py`, with the export that passed
  `validate_export`, or with the checkpoint when the rewrite runs in PyTorch. It hands
  `prepare_model` the file it already has and writes no intermediate file only for
  `surgery.py` to read back. The exception is an official checkpoint in a format the model's
  library cannot load: `convert` first writes it in the layout that library loads, as
  [`models/fluid_speech_pro_clean`](../models/fluid_speech_pro_clean/scripts/convert.py) does
  for its NeMo checkpoint.
- In a new converter, compare each graph after surgery with a reference independent of
  the rewrite. Use the official model or an export already checked against it. RF-DETR
  Nano compares its split graphs with the export on the image that matched PyTorch.
  Use seeded random inputs (`SEEDS`) and `np.testing.assert_allclose` because conversion
  has no dataset. [What a conversion check proves](../docs/conversion-artifacts.md#what-a-conversion-check-proves)
  explains the limits of the checks in YOLO-World and Nemotron.
- `convert` prints one line that names the passed check and the path of the first output.
  When the check measures a difference, the line prints the measured value, not the
  tolerance, as [`models/vit_b_16`](../models/vit_b_16/scripts/convert.py) does.
- When writing a converter, keep work files in a `tempfile.TemporaryDirectory`. Move the
  declared outputs and any ONNX external data into the output directory only after all
  checks pass, as [Nemotron](../models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/convert.py)
  does. Some existing converters, such as [ResNet-18](../models/resnet_18/scripts/convert.py),
  write the graph before checking it. Callers must check the exit status before using any file.

## surgery.py

- `surgery.py` is a module `convert.py` imports, with no command line. The entry point is
  `prepare_model(source, output_dir)`. It writes into `output_dir`, a temporary directory of
  `convert.py`, and returns the path of each file it wrote, in `conversion.outputs` order or
  by name.
- It checks the source's inputs and outputs before it rewrites anything, with
  `_require(condition, message)` raising `ValueError("Unsupported <model> graph: ...")`. An
  upstream change then fails at the check instead of inside the compiler.
- Each rewrite finds its node by tensor name and checks the node's operator type before it
  changes the node.
- Module constants name the component interface: `INPUT`, `INPUT_SHAPE`, `OUTPUT_SHAPES`, and
  `OUTPUTS`, plus the boundary tensors of a split, such as RF-DETR's `BOUNDARY_SHAPES`.
- Each graph it writes passes `onnx.checker.check_model` before `prepare_model` returns.
- A rewrite made in PyTorch is a class inside the function that builds and returns its
  `nn.Module`, and that function imports `torch`, as `encoder_parts` of
  [`models/parakeet_tdt_0_6b_v3`](../models/parakeet_tdt_0_6b_v3/scripts/surgery.py) does.
  `surgery.py` then loads on a host without PyTorch, where the model's tests read its constants
  and shapes. When the script deletes the checkpoint before a later step, the class takes the
  checkpoint as a constructor argument. A class that reads it from the enclosing function keeps
  it in memory after `del` until the garbage collector runs.
- Code that `surgery.py` alone uses stays in `surgery.py`, such as a rewrite's classes and the
  functions that export them and join the exported parts, so a reader of `surgery.py` sees the
  whole rewrite. A helper file holds only what a second script imports. A model whose helper
  predates this rule moves it in a change that already recompiles the model.

## compile.py

- The command line is the [ONNX recipe
  interface](../docs/adding-a-model.md#6-define-build-profiles). `main` parses it with
  `parse_arguments(__doc__, MODEL_DIR)`, which rejects `--model` files whose names are not
  the names in `conversion.outputs`, or not one `.onnx` file for a pinned source, a
  `--compile-invocation` other than `--build-profile`, a path that does not exist, and a
  missing `--fidelity-dataset` when `model.yaml` declares `numerical_fidelity`. `main`
  unpacks `arguments.models`, which holds the files in `conversion.outputs` order, such as
  `backbone_graph, decoder_graph = arguments.models`. It then calls `compile_model`, logs
  each MPK path, and returns 0 to `raise SystemExit(main())`.
- It imports the component interface from `surgery.py` and the preprocessing from
  `calibration.py`, and restates neither.
- It compiles each conversion output as `convert.py` wrote it. It never rewrites, exports, or
  loads a checkpoint.
- A build profile's precision marks go on a copy of the graph in the temporary directory,
  because each `--model` is a fetched conversion output that the next build profile reads
  again.
- It takes the registry formats from `model_registry.compile_script` and restates none of
  them: `component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)` reads a component's build
  parameters and raises `ValidationError` from `model_registry.errors` for an undeclared
  profile (`unknown build profile: w32a32`), and `audit_mpk` reads the MPK with
  `read_mpk_manifest`. A recipe that reads every component's parameters at once keeps one
  `_component_parameters` function, which reads them with `load_model` and raises
  `ValueError` with its own text.
- `audit_mpk` requires one ELF and one MLA plugin, no shared object and no host plugin, and
  manifest input and output byte sizes equal to the declared interface. A recipe that expects
  host stages states them in its audit.
- Every `quantize` and `compile` call passes `log_level=compiler_log_level()`.
- A model that declares `numerical_fidelity` keeps one `fidelity_samples(dataset)` function,
  which returns the preprocessed samples `model.yaml` selects, each one float32 array,
  channels last, without the batch axis. `compile_model` returns the quantized model to
  `main`, which hands it with the samples to `compare_with_onnx` and the compared outputs to
  `write_fidelity_report`, both from `model_registry.fidelity`. A recipe that compares
  outputs its own way, such as a multi-component model or one that also scores against
  ground truth, builds the compared pairs itself and writes the report with
  `write_fidelity_report`, or builds it with `fidelity_report` and writes `fidelity.json`
  itself. A recipe that keeps running sums of each output's error in its
  component processes, in place of the pairs, writes the same schema itself.
- It passes `Model.compile` no extra keyword argument at its default and none the compiler
  does not read, as [`compile.py` in the model
  recipe](../skills/sima-compile-model/references/model-recipe.md#compilepy) says.
- One function turns a component's parameters into `QuantizationParams`, with one branch per
  precision, as [quantization in
  `compile.py`](../skills/sima-compile-model/references/model-recipe.md#quantization-in-compilepy)
  shows. Only a component whose parameters set `calibration_samples` receives calibration
  data. The others use `SkipCalibration()`.
- The compiler works in `tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-",
  dir=os.environ.get("RUNNER_TEMP"))`. Only the files the interface lists reach
  `--output-dir`.
- A multi-component recipe runs each component's phase in its own process started with
  `multiprocessing.get_context("spawn")`, so the compiler releases its memory before the next
  component. It calibrates a later component on the earlier quantized component's outputs.

## calibration.py

- It holds the preprocessing the README's Inputs section describes (`preprocess_image`), the
  calibration sample selection, and each host step between components, such as RF-DETR's
  `select_top_proposals`.
- The selection lists the dataset's images with `image_names(dataset, IMAGE_SUFFIXES)` from
  `model_inputs.images`, keeps those of its split when the dataset holds more than one, draws
  with `random.Random(<seed>)`, and fails with both counts when the dataset holds too few
  samples. It reads the selected images with `read_images` from the same module. A script
  that reads another kind of file skips a name that starts with `._`, which macOS tar writes
  beside a file and which holds no sample.
- Pin each package `calibration.py` or `accuracy.py` imports beyond NumPy and OpenCV in
  `scripts/requirements-accuracy.txt`, because the DevKit accuracy run installs only that
  file.
- `accuracy.py` imports the preprocessing and the host steps from `calibration.py`. A copy in
  `accuracy.py` or `performance.py` names, in its docstring, the `calibration.py` function whose
  values it matches: `"""calibration.select_top_proposals, without the Pillow import this stage
  cannot load."""`.

## performance.py

- It follows the [canonical script](../docs/benchmarking.md#the-performance-script) and the
  [benchmark input](../docs/benchmarking.md#benchmark-input), or the [multi-component
  script](../docs/benchmarking.md#multi-component-models).
- It takes `read_rgb`, `letterbox_to_720p`, and the frame size from `model_inputs.frame`, and
  keeps `sample_image`, which says which image the model is measured on.
- `workload` is one line that names the dataset, the image, the frame, the preprocessing, and
  the decoder settings the script chose. When the result needs CPU steps the Model does not
  run, such as a matcher's match extraction, it ends with `Not timed:` and names them.
- Its Neat options, and those of `accuracy.py`, ask for each preprocessing step with the
  settings that describe it: a color format, a preset or `normalize.has_explicit_stats = True`,
  and `resize.mode` or `pad_value` with `resize.enable = AutoFlag.On`, so the resize runs with
  that mode. They set no
  `preprocess.enable` and no `color_convert.enable` or `normalize.enable` On, because those
  settings already turn each step on, no resize size, because Neat takes it from the MPK, and no
  `scaling_type`, Core's legacy spelling of `resize.interpolation`
  ([performance-script.md](../skills/sima-benchmark-model/references/performance-script.md)).
  On the image route, normalization with neither a preset nor explicit statistics stays off,
  so a model that takes raw pixels says so with `normalize.enable = AutoFlag.Off`. `tests/test_model_report.py` fails each of these in every model script.
- It runs at module level, as the canonical script does, or under
  `if __name__ == "__main__":`, and it ends without `raise SystemExit(main())`, because
  `tests/test_model_report.py` runs each single-component script with `runpy` and checks
  its options.
- An LLM or VLM that MoLE measures is the exception: its `main(argv=None) -> int` parses
  `--deployment` and `--output`, a speculative one also `--baseline`, calls `measure` from
  `model_report.generation_benchmark`, and returns 0 to `raise SystemExit(main())`, because no
  `runpy` test reads its options. Every ordinary and every speculative one holds the same code,
  which `tests/test_llima_benchmark.py` checks ([the shared module rule](rules.md#benchmark)).
- A speech recognition model reads its recordings with `model_inputs.fleurs` and measures
  with `measure_transcription` and `report` from `model_report.speech_performance`, in place
  of the frame and Core's benchmark. Its `pipeline` sentence names the dataset and what the
  model runs on each recording, with each size read from the runtime files.
- A speech model's `Transcriber` takes what stays the same for every recording, such as a
  language prompt, in its constructor. Its `transcribe(audio)` takes one recording's samples,
  starts from fresh model state, and yields a `Step` after each step, such as a window or a
  chunk, because the shared speech modules call it that way
  ([the shared speech rule](rules.md#benchmark)). A `StageClock` from
  `model_report.speech_transcript` builds the `Step`: the function calls `clock.mark("features")`
  after the audio features and `clock.mark("encoder")` after the encoder call with its tensors,
  and yields `clock.step(text)` with the text so far. A model that cannot time the stages
  apart, such as one that sends each recording to a server, marks none and yields
  `clock.step_without_stages(text)`. It
  reads each size the compile fixed, such as a window length or a tensor shape, from the
  runtime files the package ships, and restates none of them as a number.
- A speech model's `performance.py` and `accuracy.py` each hold that class and the code it
  calls, under the comment `# From here to <last function>, the code that runs the model is
  the same as in <the other script>.` `tests/test_speech_models.py` compares the two copies
  from that comment to that function. The code imports `pyneat`, ONNX Runtime, SciPy, and
  `tokenizers` inside the function that uses each, because the DevKit test environment has
  only NumPy and pytest, and `fp32_baseline_accuracy.py` imports `accuracy.py` on a host
  without PyNeat.
- A script runs each MPK through `pyneat.Model`. A hand-built `Graph` needs a reason in the
  module docstring that a reader can check, such as state tensors that stay on the device
  between calls.

## accuracy.py

- `main(argv=None) -> int` parses the [accuracy
  arguments](../docs/local-accuracy-development.md#the-accuracy-script) and returns 0 to
  `raise SystemExit(main())`.
- `parse_mpks` accepts exactly the component IDs `model.yaml` declares and exits with them:
  `--mpk must name exactly backbone=<path> and decoder=<path>`.
- It builds the population its evaluation protocol scores, such as each image with keypoint
  labels, in a fixed order, and scores `subset.sample(population, args.limit)` from
  `model_inputs`. Without `--limit` that is the whole population. With `--limit <n>` it is the
  seeded draw of n that every model shares, because CI passes the datasets' `samples` as `--limit`
  and the sample then decides the published score. `tests/test_accuracy_selection.py` fails an
  `accuracy.py`, `baseline_accuracy.py` or `fp32_baseline_accuracy.py` that slices the first n or seeds its own
  `random.Random`. A constant such as a fixed number of classes also hides a subset from
  `model.yaml`, so the population is every sample the protocol scores.
- A protocol that counts larger units than single samples passes those units to
  `subset.sample` and scores each drawn unit whole. DINO draws ImageNet classes, so
  `samples: 5000` on its ImageNet dataset scores 100 classes of 50 images. A pair matcher draws from its usable
  pairs.
- `available_samples` counts the population and `evaluated_samples` what it scored. A model
  whose full split would keep the benchmark job past its limit sets `samples` on its
  [accuracy datasets](../docs/metadata-schema.md#accuracy). Without it,
  `model-registry check-accuracy-samples` fails the accuracy run when that dataset's
  `evaluated_samples` is below its `available_samples`.
- `decode` turns one sample's MPK outputs into the scorer's rows. It first checks the output
  shapes and that every value is finite.
- Progress and scorer messages go to stderr through `log()` from `model_report`. The last line on stdout is the
  rounded metrics as one JSON object.
- Each dataset's report entry holds `metrics`, `split`, `evaluated_samples`,
  `available_samples`, and `details` with `inference_seconds`.
- A speech recognition model maps each dataset name `model.yaml` declares to its reader,
  `model_inputs.fleurs` or `model_inputs.librispeech`, takes the `--limit` sample from
  `subset.sample`, clamped to the dataset's size, transcribes with
  `speech_accuracy.transcribe_recordings`, and scores with
  `speech_error_rates.error_rates`, in place of its own `decode` and scorer. It holds the
  same `Transcriber` as `performance.py`.
- An LLM or VLM that MoLE scores parses `--deployment`, one `--dataset <name>=<path>` per
  dataset, `--output`, and one `--limit <name>=<count>` per dataset that sets `samples`, and
  passes them to `evaluate` from `model_report.genai_accuracy`, which draws each dataset's seeded
  subset with `subset.sample`, prompts and scores it, and saves the report, so the script itself
  writes nothing on stdout. Every such script holds the same code, which
  `tests/test_genai_accuracy.py` checks, and `tests/test_accuracy_selection.py` accepts the
  `evaluate` call as its draw ([the shared module rule](rules.md#benchmark)).

## Tests

- A test imports a model script with the `load_script` fixture
  ([the tests step](../docs/adding-a-model.md#10-write-the-models-tests)).
- A test's name states the behavior it checks: `test_surgery_requires_a_folded_source`.
- A test body sets up its inputs, leaves a blank line, calls the code under test, leaves a blank
  line, and asserts.
- A check function, such as `validate_export` or a comparison, gets one parametrized test. Its
  `valid` case passes, and each other case breaks one property and expects the error.
- Build-stage tests make their own inputs, such as a small graph from `onnx.helper`, a manifest
  written into a tar, or placeholder images in a temporary archive. They download nothing.
- `tests/build/test_conversion.py` covers `validate_source`, `validate_export`, and the
  comparison with the reference used by [`convert.py`](#convertpy). A test that takes
  `converted` checks the graph's opset and interface against the constants of `surgery.py` and reads every
  `.json`, `.npy`, and `.npz` output, because nothing shared checks those files.
- `tests/build/test_compile.py` checks that the recipe reads each declared build profile and
  rejects an undeclared one, and runs each surgery rewrite on a fixture graph.
  When profiles differ in calibration, check both the method the recipe selects and the data
  it passes to `quantize()`. For example, [YOLO26n's compile tests](../models/yolo26n/tests/build/test_compile.py)
  check that `w8a8` passes the calibration samples and that `w8a16` and `w16a16` pass `None` with
  `SkipCalibration()`.
- `tests/benchmark/test_performance.py` holds the checks the [tests
  step](../docs/adding-a-model.md#set-up-teststestsyaml) shows and the [MLA stats
  check](../docs/benchmarking.md#mla-profiling). For an image model it also checks that the
  first execution-plan edge carries the `[1, 720, 1280, 3]` benchmark frame.
- A host step between components has a test with exact expected values, such as RF-DETR's
  `test_top_proposals_keep_equal_scores_in_order`.
