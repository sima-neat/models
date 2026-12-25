# How an ONNX model's scripts fit together

Read this before you add, move or split a function between scripts. It shows which script owns
each step, what crosses each boundary, and which stages a file reruns. The per-script guides own
the detail. This page covers models whose `compilation.format` is `onnx`. For LLiMa deployment folders, follow
[LLiMa builds](../../../references/llima-builds.md) instead.

## Contents

- [The workflow](#the-workflow)
- [Names CI checks](#names-ci-checks)
- [Standard step names](#standard-step-names)
- [What engineering review decides](#what-engineering-review-decides)
- [Boundaries that decide reruns](#boundaries-that-decide-reruns)
- [Host imports stay compiler-free](#host-imports-stay-compiler-free)
- [Customer walkthrough](#customer-walkthrough)

## The workflow

```text
model.yaml + verified source
  │
  ▼
convert.py ◄──► surgery.prepare_model      export, rewrite, compare with the reference
  │
  ▼
checked ONNX and assets                    or the pinned ONNX itself (ResNet-50)
  │
  ├──► baseline_accuracy.py                host: the FP32 graphs, Neat's steps approximated in Python
  ▼
compile.py, one build profile ◄── calibration.py   plain arrays
  │                           ◄── quantize.py      quantization policy, optional precision marks
  │  load → wrap samples → quantize → check precision → compile → audit
  ▼
MPKs and runtime assets
  │
  ▼
inference.py                               the configured Neat graph: one input → final prediction
  ├──► accuracy.py                         same graph, prefetch and async push/pull, dataset scoring
  └──► performance.py                      same graph, one real input, Core's Model.benchmark
```

Only `compile.py` and `quantize.py` use the Model Compiler (AFE). `quantize.py` builds the
quantization configuration, marks precision regions or Q/DQ, and verifies post-quantization
precision (`require_mixed_precision`). `compile.py` wraps the calibration arrays, quantizes,
executes and compiles. Every other script and helper must import without the compiler installed.

One class configures the graph, and both benchmarks import it:

```python
# Bad, in performance.py: a second topology.
model = pyneat.Model(str(args.mpk), options)

# Good
yolo.model.benchmark(options)
```

The baseline sits beside the chain on a host. Reuse the same defaults and scoring steps where
possible. Before attributing a score gap to quantization, compare the sample IDs, preprocessing,
decoding and scoring. Document any differences, such as a host resize that interpolates logits
before choosing a class.

| Script | Owns | Guide |
|---|---|---|
| `convert.py` | loading the verified source, export, export checks, comparison with the upstream model, writing `conversion.outputs` | [convert.md](convert.md) |
| `surgery.py` | every structural graph change and the component interface constants | [surgery.md](surgery.md) |
| `calibration.py` | calibration and fidelity sample selection, host preprocessing, host steps between components, all as plain arrays | [calibration.md](calibration.md) |
| `quantize.py` | the quantization configuration per precision, profile-specific precision marks or Q/DQ, post-quantization precision verification (`require_mixed_precision`), and CPU graph quantization | [quantize.md](quantize.md) |
| `compile.py` | the AFE workflow for one build profile: wrapping, quantization, execution, fidelity checks, the MPK audit | [compile.md](compile.md) |
| `inference.py` | the configured Neat graph, its options, and one prediction | [inference.md](inference.md) |
| `accuracy.py` | the scored protocol, including any dataset tiling and merge, and the queue that feeds the class's graph | [accuracy.md](accuracy.md) |
| `performance.py` | the benchmark input and settings passed to Core, and overlapped timing only for components that depend on each other | [performance.md](performance.md) |
| `baseline_accuracy.py` | the host evaluation of the FP32 graphs: its steps and model choices, with accuracy's dataset and scorer | [baseline-accuracy.md](baseline-accuracy.md) |
| `utils/<stage>_helpers.py` | optional model-specific support mechanics beyond `tools/model_utils/` for one stage, never trivial forwarding wrappers, SiMa API calls, or model decisions | [helpers.md](helpers.md) |

Each file puts its entry functions first, then helpers, and an executable script ends with `main()`
([every script](../../../coding-style.md#every-script)).

## Names CI checks

The [shared interface test](../../../../tests/test_script_interfaces.py) checks names on existing
ONNX scripts. It requires `main` as the last function of an executable script and requires
`performance.py` and `accuracy.py` to import `inference`. In `performance.py`, `accuracy.py`,
and their `utils/` helpers, it rejects direct `pyneat.Model()` and `pyneat.ModelOptions()` calls,
including `pyneat` aliases and constructors re-exported from `inference`. `baseline_accuracy.py`
stays exempt, and dynamic aliasing or runtime graph reuse stay with review. The test also requires
`convert.py` to import `surgery` whenever `surgery.py` exists, rejects `afe` or `sima_utils`
imports (and `.quantize()`, `.compile()`, or `.execute()` calls) outside `compile.py` and
`quantize.py`, rejects module-level compiler imports in `quantize.py`, and rejects top-level
`calibration`, `PIL`, `onnxsim`, and `onnxruntime` imports in `quantize.py` and
`utils/compile_helpers.py`. It still cannot see transitive reachability or arbitrary compiler
metadata read on an object passed to a helper, so review checks those. The
[inference checks](../../../../tests/test_inference_scripts.py) exercise the constructor, context
manager, `infer` interface and CLI help. Review decides which operations a model needs.

The interface test also starts each `convert.py`, ONNX `compile.py`, `baseline_accuracy.py`,
`performance.py` and `accuracy.py` with the options its runner in `scripts/` passes, and stops once
the script has parsed them. For `compile.py`, a model with both calibrated and uncalibrated build
profiles parses both invocations (with and without `--dataset`), and `baseline_accuracy.py` parses
both validation and scoring modes (with and without `--validate-only`). A refused option or a
top-level import of a package that neither the stage nor the host installs fails there, before a
remote job starts. A second check compares those options with the runner itself, so a new runner
option must reach the test. Review and the stage's own run still cover what a script checks after
parsing, such as paths and dataset names, and imports inside functions.

| Script, when the model has it | Public names CI requires |
|---|---|
| `convert.py` | `validate_source`, `convert`, `main` |
| `surgery.py` | `prepare_model` |
| `calibration.py` | at least one of `prepare_calibration_data`, `preprocess_image`, `fidelity_samples` |
| `quantize.py` | at least one of `quantization_config`, `apply_mixed_precision` |
| `compile.py` | `compile_model`, `main` |
| any other executable script, such as `inference.py`, `accuracy.py`, `performance.py`, `baseline_accuracy.py` | `main` |

Use the names in each guide for steps the model needs. For example, a recipe with only
`quantization_config` already satisfies the quantization rule. Adding an empty
`apply_mixed_precision` would mislead a reader.

## Standard step names

When a model has one of these steps, give it this name, so a reader finds the same step in every
model. CI checks only the names in the table above. Omit a step the model does not need, and never
add a function that only forwards its arguments to fill a name. Use a more precise name when the plain one
would hide a difference, such as `compare_split_with_export`. An executable script ends with a short
`main` that reads as these steps.

| Script | Steps |
|---|---|
| `convert.py` | `validate_source`, `convert`, `load_model`, `export_model`, `validate_export`, `compare_outputs` |
| `surgery.py` | `prepare_model`, `split_model`, then one function per rewrite, named for what it changes |
| `calibration.py` | `calibration_names`, `preprocess_image`, `prepare_calibration_data`, `fidelity_samples` |
| `quantize.py` | `quantization_config`, `apply_mixed_precision`, `require_mixed_precision`, `quantize_cpu_graph` |
| `compile.py` | `compile_model`, `prepare_graphs`, `compile_<component>` for distinct recipes, `compile_component` for identical ones, `audit_mpk` |
| `inference.py` | the model class with `infer` and `close`, then read the input, call `infer`, print or save the prediction |
| `accuracy.py` | `parse_args`, `load_dataset`, `predict`, `evaluate`, `save_report` |
| `performance.py` | `parse_args`, `load_inputs`, `benchmark`, `save_report` |
| `baseline_accuracy.py` | its own prediction functions and `main`, calling `accuracy.load_dataset`, `accuracy.evaluate` and `onnx_baseline.save` |

## What engineering review decides

The names say where a step lives. Whether the step is right is an engineering judgment that
[`models-review-pr`](../../models-review-pr/SKILL.md) makes from measurements and the source:

- **Architecture.** Which components exist, where a cut or split goes, and whether the model needs
  `surgery.py`, `calibration.py` or `quantize.py` at all.
- **Precision.** Whether a profile is BF16, INT8 or mixed, and which regions a mixed profile
  marks, each backed by a measurement of this model ([`rules.md` "Compile"](../../../rules.md#compile)).
- **Build parameters.** Sample counts, calibration bins and every compiler option away from its
  default, each with its reason.
- **Runtime settings.** Omit redundant defaults. Keep settings that enable an operation, even
  when its parameters use default values. For example, marking normalization statistics as
  explicit enables pixel scaling with the default mean and standard deviation.
- **Predictions.** Choose preprocessing and decoder settings from the checkpoint's evaluation
  protocol. Keep them on the inference class. Check that accuracy and performance use the
  same configured graph, and that `workload` names the CPU work Core does not time.
- **FP32.** Share host operations and score the same samples. Record unavoidable differences in
  native kernels, sampling or decoding before interpreting a gap as quantization loss.

## Boundaries that decide reruns

[Stages and fingerprints](../../../rules.md#stages-and-fingerprints) owns the exact inputs. These
boundaries keep a change from rerunning stages it does not affect:

- **Conversion output does not depend on the build profile.** `convert.py` and `surgery.py` write
  the same graphs for every profile and never import `quantize.py`. Precision marks therefore
  change only the builds.
- **Shared preprocessing has several consumers.** CLIP ViT-B/16 and LightGlue use
  calibration code during conversion. YOLO26n also uses it to read accuracy inputs.
  Each consumer fingerprints the code it runs.
- **Helpers stay with their stage.** Follow the [ownership table](helpers.md#stage-ownership).
  Test isolation before extracting a helper. Keep other nested exporter assets in conversion.

## Host imports stay compiler-free

Host tests and [DETR's baseline](../../../../models/detr_resnet_50/scripts/baseline_accuracy.py)
import `calibration.py` and `surgery.py`. Keep both modules, their helpers and `quantize.py`
importable without AFE, PyNeat or the exporter.

- `tools/model_utils/onnx_graph.py`, `calibration.py`, `surgery.py` and every `scripts/utils/`
  helper stay 100% free of `afe.*` and `sima_utils.*` imports, not even inside a function.
  `calibration.py` returns arrays, and `compile.py` wraps them.
- `quantize.py` imports AFE (including `QuantizationPrecision` inside `require_mixed_precision`)
  lazily inside its functions, and its types under `TYPE_CHECKING`.
- For lean conversion and host venv safety, `quantize.py`, `utils/compile_helpers.py`, and
  `tools/model_utils/onnx_graph.py` must never import `calibration.py`, `PIL`, `onnxsim`, or
  `onnxruntime` at module top level.
- Import `torch` and exporter packages inside the function that needs them.
- Module-level imports stay to what the repository's development environment installs, such as
  NumPy, ONNX, OpenCV and Pillow.
- Install the checkout from the repository root with `python -m pip install -e '.[dev]'`, then
  run `python -c "import calibration, surgery, quantize"` from the model's `scripts/` directory,
  removing any module the model omits. A `ModuleNotFoundError` for `afe` or `sima_utils` means a
  compiler import is in the wrong file or at module level in `quantize.py`. For `pyneat` or `torch`,
  move the import inside the function that needs it.

## Customer walkthrough

From the repository root, with a fresh output directory. Conversion runs in the environment
`scripts/run_model_conversion.sh` builds. Compilation runs in an activated Model Compiler
environment. The first time you use this checkout there, run
`python -m pip install --no-deps -e .`, then
`python -c "import model_utils; print(model_utils.__file__)"`, which prints a path under this
checkout's `tools/`. The compile command then needs no `PYTHONPATH`. `--no-deps` preserves the
compiler's packages and skips `boto3`, which only registry publication uses. The install shares
the name `sima-neat-model-registry` with the author package `sima-cli` installs there, so it
replaces that package, and a later `sima-cli` reinstall replaces it. Repeat the check after
either. `$calibration` points to the extracted COCO calibration dataset.

```bash
scripts/run_model_conversion.sh models/yolo26n default build/yolo26n/onnx
python models/yolo26n/scripts/compile.py \
    --model build/yolo26n/onnx/model.onnx \
    --build-profile w8a8 \
    --dataset "$calibration" \
    --output-dir build/yolo26n/w8a8
```

The compile calibrates on 20 seeded `cal2017` images and writes
`build/yolo26n/w8a8/model/yolo26n_w8a8_mpk.tar.gz`. YOLO26n's `w16a16` takes a fresh output
directory and no `--dataset`. Another model's build takes `--dataset` whenever its profile names a
`calibration_dataset` and a component declares `calibration_samples`, whatever the precision. On a DevKit with PyNeat, the extracted package runs one prediction with
`python inference.py --model-package-dir yolo --input frame.jpg` ([inference.md](inference.md)).

Follow the examples in order from an empty build directory. Each `--model` must point
to an output of the conversion command as written. Check companion files too. Pass
the same profile and component paths to the benchmarks.

```text
# Bad. The example above never built w16a16.
--mpk build/yolo26n/w16a16/model/yolo26n_w16a16_mpk.tar.gz

# Good. performance.py measures the w8a8 build above.
--mpk build/yolo26n/w8a8/model/yolo26n_w8a8_mpk.tar.gz
```

Keep this walkthrough and the [public guides](../../../change-map.md#check-the-public-guides)
in step with the scripts.
