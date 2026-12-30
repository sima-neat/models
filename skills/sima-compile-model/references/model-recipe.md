# Model recipe

The Models repository keeps one folder per model with every script that converts,
compiles, and measures it. CI runs the same scripts to produce the numbers on the
[Model Browser](https://developer.sima.ai/models/), so your rebuild of a published
model can match its results. A recipe laid out the same way pins every input and
keeps every rewrite in code, so another person can rebuild it.

The public pages hold the full rules:

| Page | It covers |
| --- | --- |
| [Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md) | reproducing one published model, step by step |
| [Define the model contract](https://github.com/sima-neat/models/blob/main/docs/adding-a-model.md) | the folder, input pins, build profiles, and the `compile.py` interface |
| [Converted ONNX artifacts](https://github.com/sima-neat/models/blob/main/docs/conversion-artifacts.md) | what `convert.py` exports and what belongs in `surgery.py` |
| [Qualify locally](https://github.com/sima-neat/models/blob/main/docs/local-development.md) | validating, fetching, compiling, and checking MPKs |
| [`model.yaml` reference](https://github.com/sima-neat/models/blob/main/docs/metadata-schema.md) | every `model.yaml` field |

Contents: [the path](#the-path-every-model-takes), [the folder](#the-folder),
[`model.yaml`](#modelyaml), [`convert.py`](#convertpy), [`surgery.py`](#surgerypy),
[`calibration.py`](#calibrationpy), [`compile.py`](#compilepy),
[`quantize.py`](#quantizepy), [CPU decoder weights](#cpu-decoder-weights),
[reproduce a published model](#reproduce-a-published-model).

## The path every model takes

```text
model.yaml + pinned official checkpoint or ONNX
  → convert.py ⇄ [surgery.prepare_model]
  → checked floating-point ONNX, no precision marks, + assets
       ├─ host: baseline_accuracy.py scores it with the same defaults,
       │        preprocessing, decoding and scoring as accuracy.py
       └─ compile.py, one build profile
            ← calibration.prepare_calibration_data    plain arrays, when a component declares calibration_samples
            ← quantize.quantization_config            how each precision quantizes
            ← quantize.apply_mixed_precision          optional: marks a copy of the graph
            → Model Compiler: load, quantize, verify, compile
  → audited MPKs, one per component
  → inference.py, the standalone model class
       ├─ accuracy.py     scores its predictions
       └─ performance.py  benchmarks the configured graph with Model.benchmark()
```

Each box is a file in the model's `scripts/` folder, except the Model Compiler.
Brackets mark a step only some models have. A model without precision marks
has no `apply_mixed_precision`, and a profile without a `calibration_dataset`
reads no calibration data.

Only `compile.py` and `quantize.py` import `afe` or `sima_utils` or call Model
Compiler methods. Generic ONNX, compile, and fidelity utilities live in
`tools/model_utils/` ([the folder](#the-folder)), while
`scripts/utils/<stage>_helpers.py` files hold only model-specific support
mechanics beyond them (never compiler imports or method calls). Every other
script and helper runs on plain files and arrays, so you can inspect the
conversion and calibration samples, or run the baseline, without the compiler.

The repository's CI checks only a few public names, so a reader finds each
step in the same place in every model: `validate_source`, `convert` and `main`
in `convert.py`, `prepare_model` in `surgery.py`, at least one of
`prepare_calibration_data`, `preprocess_image` or `fidelity_samples` in
`calibration.py`, at least one of `quantization_config` or
`apply_mixed_precision` in `quantize.py`, `compile_model` and `main` in
`compile.py`, and `main` in every other script you run. It also checks that
`main` is a script's last function, that only `compile.py` and `quantize.py`
import `afe` or `sima_utils`, that `performance.py` and `accuracy.py` import
`inference`, and that `convert.py` imports `surgery` whenever `surgery.py`
exists. Keep script module docstrings to 1–3 lines
pointing to [Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md),
with no Google `Args:`/`Returns:` blocks, `#` comments only for *why*, and no
semicolons in prose or comments. CI never checks whether a model needs a step
or how a function works: precision, build parameters, runtime settings and
decoding thresholds are engineering choices justified by measurements on this
model.

For a new recipe, compare each graph with a reference independent of the
rewrite, such as the official model or an export checked against it. For an
existing recipe, check which outputs and reference the converter uses.

- YOLO-World compares its ONNX graphs with the rewritten PyTorch modules it
  exported. A mistake in the rewrite can affect both sides and pass this check.
- Nemotron 3.5 ASR Streaming compares only its encoder graph with the official
  streaming encoder. The conversion does not compare the predictor or joiner
  with the official model on the pinned checkpoint.

`convert.py` is the one script that makes the official model ready for the
compiler. `compile.py` never rewrites a graph's structure, exports one, or
loads a checkpoint. It only marks a temporary copy with the precision a
build profile asks for. A model that pins an ONNX file that compiles as it is, under
`compilation.source`, has no `convert.py` and starts at `compile.py`.

## The folder

The folder name is the model ID, in lowercase snake case. `model.yaml` does not
repeat it.

```text
models/<model-id>/
  model.yaml                      # the model's only configuration file
  scripts/
    convert.py                    # only when model.yaml declares a conversion
    requirements-convert.txt      # required with convert.py
    surgery.py                    # only when the recipe rewrites the graph
    calibration.py                # calibration samples and their preprocessing
    quantize.py                   # how each precision quantizes, and any precision marks
    compile.py                    # compile stage: writes one MPK per component
    inference.py                  # standalone PyNeat example, when provided
    performance.py                # performance stage, when model.yaml declares performance
    accuracy.py                   # accuracy stage, when model.yaml declares accuracy
    baseline_accuracy.py          # with accuracy.py: scores the source model on a host
    utils/                        # support code of the scripts above
      __init__.py                 #   docstring only, present with any helper
      convert_helpers.py          #   used only by conversion
      surgery_helpers.py          #   used only by surgery.py
      compile_helpers.py          #   used by compile.py, quantize.py, calibration.py
      accuracy_helpers.py         #   used by accuracy.py and baseline_accuracy.py
      performance_helpers.py      #   used only by performance.py
  tests/                          # the model's tests
```

Use only the files a model needs, and add no other file under `scripts/`. Put every model-specific setting in
`model.yaml`, not in separate configuration files. Keep board-only code inside
`inference.py`, `performance.py`, or `accuracy.py`.

Code that several models share the same way lives in the Models repository's
`tools/` folder, with zero per-model switches or flags, not in a model's
`scripts/`. `tools/model_utils/` holds four shared modules:

- `convert.py`: conversion command line (`parse_arguments`) and verified source
  fetching (`fetch_source`).
- `onnx_graph.py`: compiler-free ONNX graph and export utilities (`shapes`,
  `rename_value`, `prune`, `finalize_graph`, `fold_constants`,
  `validate_export`, `open_session`, `synthetic_input`, `GraphIndex`,
  `index_graph`). Lazy-imports `onnxsim` and `onnxruntime` inside
  `fold_constants` and `open_session`.
- `compile.py`: compile command line (`parse_arguments`), component parameters
  (`component_parameters`), compiler log level (`compiler_log_level`),
  `temporary_build_dir`, `find_one_mpk`, MPK manifest checks
  (`read_mpk_manifest`, `audit_single_mla_mpk`, `audit_float32_single_mla_mpk`),
  and spawned component processes (`run_in_subprocess`).
- `fidelity.py`: ONNX-vs-quantized comparison and `fidelity.json` reporting
  (`compare_with_onnx`, `write_fidelity_report`, `fidelity_report`,
  `measure_fidelity`).

A model's `scripts/utils/` holds the model-specific support mechanics that
`tools/model_utils/`, `tools/model_report/`, and `tools/model_inputs/` do not
cover (such as checkpoint config checks, custom ONNX matchers, custom manifest
audits, multi-component handoff, task-specific dataset parsers, format
conversion, or dependent runner threads). Never create a trivial forwarding
wrapper around shared utilities, delete `scripts/utils/__init__.py` when no
stage helper remains, keep `afe` and `sima_utils` (and `.quantize()`,
`.compile()`, `.execute()`) out of `scripts/utils/`, keep `calibration.py`,
`PIL`, `onnxsim`, and `onnxruntime` out of top-level imports in `quantize.py`,
`utils/compile_helpers.py`, and `tools/model_utils/onnx_graph.py`, and keep
`inference.py` standalone with no `tools/` or `utils/` imports. Keep the SiMa
workflow and decisions visible in the stage scripts. Each size of a family keeps
its own copy of its scripts and helpers so you can read or change one size
without the others.

Each stage tracks its inputs. Conversion code and `convert_helpers.py` are
conversion inputs. `surgery.py` and `surgery_helpers.py` are conversion and
compile inputs. `compile.py`, `quantize.py`, `calibration.py` and
`compile_helpers.py` are compile inputs, and `calibration.py` is also an input to
any conversion or benchmark that imports it. `tools/model_utils/onnx_graph.py` is
hashed import-scoped in both conversion and ONNX compile fingerprints, so editing
it reruns only the conversions and ONNX compiles that import it, never LLiMa or
Whisper. `inference.py` is an input to the benchmarks that import it, and each
benchmark's own helper is an input to that benchmark only. So never import
`inference.py`, `accuracy_helpers.py` or `performance_helpers.py` from
conversion or compilation code.

## `model.yaml`

`model.yaml` declares everything the scripts use:

| Field | What it holds |
| --- | --- |
| `upstream` | the official model's `repository` and `revision` |
| `license` | the source model's license: `spdx`, `redistribution`, and `attribution` |
| `conversion.source` | the checkpoint or official ONNX `convert.py` downloads, with its SHA-256 and size |
| `conversion.outputs` | the files `convert.py` writes, `[model.onnx]` by default |
| `compilation` | the source's `format` (`onnx` or `huggingface`), its pinned `source` (or `conversion`), and the `components` in run order |
| `calibrations` | the dataset archives build profiles calibrate on |
| `build_profiles` | the variants you can build, with each component's compiler `parameters` |
| `numerical_fidelity` | optional comparison of the quantized model with its source during the build |
| `accuracy`, `performance` | the DevKit stages the model declares |
| `reference_metrics` | the source model's measured baseline scores, and any scores its authors published |

### Pin every input

Every source file carries its SHA-256 and byte count, so everyone starts from
the same bytes. Prefer a Hugging Face checkpoint pinned to a full commit. Use
another approved form only when Hugging Face does not have the checkpoint, and
say why in a comment in `model.yaml`:

| Host | Form |
| --- | --- |
| Hugging Face | `hf://models/<owner>/<repository>@<commit>/<file>`, with the full 40-character commit |
| GitHub | `https://github.com/<owner>/<repository>/releases/download/<tag>/<file>`, a release file of a public repository |
| GitHub raw files | `https://raw.githubusercontent.com/<owner>/<repository>/<commit>/<file>`, with the full 40-character commit |
| OpenMMLab | `https://download.openmmlab.com/<project>/<version>/<config>/<name>-<hash>.pth`, a released checkpoint whose name ends with the first 8 hex digits of its SHA-256 |
| Meta AI Research | `https://dl.fbaipublicfiles.com/<project>/[<folders>/]<name>.pth`, a checkpoint released with a paper, under a lowercase project folder, for projects that publish their weights only there |

No commit or hash addresses a GitHub release file or a Meta AI Research
checkpoint, so its owner can replace or delete it, and only `conversion.source`
pins one. Mutable branches, `releases/latest`, credentials, query parameters,
and fragments are rejected. Record each hash from the exact bytes:

```bash
shasum -a 256 /path/to/model.onnx
wc -c < /path/to/model.onnx
```

A source is one file, or a file set with the `main_file` the recipe opens:

```yaml
compilation:
  format: onnx
  source:
    uri: hf://models/owner/repo@0123456789abcdef0123456789abcdef01234567/model.onnx
    sha256: <SHA-256 of model.onnx>
    size_bytes: 123456
```

### Build profiles

A build profile is one variant users can select. It gives every component's
compiler parameters, keyed by component ID. A single-component model has one
component, `model`:

```yaml
build_profiles:
  w8a8:
    calibration_dataset: coco-2017-cal
    components:
      model:
        parameters: {precision: w8a8, calibration_bins: 2048, calibration_samples: 20}
```

This is YOLO26n's `w8a8` profile. `calibration_samples` is how many images
calibrate the component, and `calibration_bins` is the histogram size its
calibration method uses.

Name a profile by the precision token of each component, in component order,
with a repeated token written once: `w8a8`, `w16a16`, or `w8a8_w16a16` for an
INT8 backbone followed by a BF16 decoder. `mixed` follows a component's token
when some of its operations run above that precision, as in RF-DETR Nano's
`w8a8_mixed_w16a16`. The recipe maps `parameters.precision` to compiler
settings, and the target is `modalix`. A profile commented out in `model.yaml`
is not supported, and the comment above it gives the reason.
`model-registry validate` rejects a declared profile whose expected accuracy
falls more than 8% below the model's reference score, so `model.yaml` comments
such a profile out with its measured gap.
`model.yaml` names no compiler version.

### Datasets

Each stage pins the dataset archive it uses with its `id`, `variant`, `sha256`,
and `size_bytes`. An archive goes by its source ID, `<id>-<variant>`, such as
`coco-2017-val`. A build profile names its calibration with
`calibration_dataset`.

## `convert.py`

`convert.py` exports the official model as it is: its forward pass at the input
shape the package ships, from the model's input to the final outputs the package
keeps. It may simplify the ONNX with `onnxsim.simplify`, including constant
folding, when that keeps the same inputs, outputs, and computation. It then
calls `surgery.py` and publishes the graphs after surgery.

- It receives `--conversion <entry>` and `--output-dir <directory>`, and writes
  `model.onnx` there, or the files `conversion.outputs` names. The output
  directory must not exist.
- YOLO26n's `convert.py` downloads its checkpoint, checks it against the SHA-256
  in `model.yaml`, and exports it. It then cuts the export with `surgery.py` and
  compares the cut graph with the official PyTorch model on ten seeded random
  inputs.
- It exports at the ONNX opset `deps/manifest.json` sets as `onnx.opset`, which it
  reads with `onnx_opset_version()` from `model_registry.dependencies`, and checks
  the written file with `require_onnx_opset_version(model)`. The repository exports at
  opset 17, because the [operator database](operator_database.md) supports `ReduceL1`,
  `ReduceLogSum`, `ReduceLogSumExp`, and `ReduceSumSquare` only up to opset 17, where
  their axes are an attribute.
- ONNX `MaxPool` needs a `[N, C, H, W]` input. A PyTorch pool over an unbatched
  map exports one that shape inference cannot type, so the export ends with a
  symbolic dimension. SuperPoint Open's `convert.py` adds the axis around its NMS:

  ```python
  # Bad: pools the [b, H, W] score map as one unbatched image.
  scores = upstream.batched_nms(scores, radius)
  # Good: add a channel axis for the pool and remove it after.
  scores = upstream.batched_nms(scores[:, None], radius)[:, 0]
  ```
- When the official model is an ONNX graph that needs a rewrite,
  `conversion.source` pins that graph, and `convert.py` passes it to `surgery.py`
  without an export. The published graph keeps the official opset. ViT-B/16
  fuses its attention projections this way.
- Conversions use seeded inputs for numerical checks because they have no dataset.
  Read the last line for the check that passed and the first output path.
- Check the conversion command's exit status before using any file in `--output-dir`.
  Some converters write the graph before checking it. On failure, discard the
  outputs and retry in a new directory. On success, keep any external data file,
  such as `model.onnx.ext`, beside its ONNX graph so the loader can find it.
- tf2onnx numbers the constants it folds differently on each run, and records
  the source file's path in the graph's `doc_string`. Two conversions of one
  TFLite file then differ in bytes, and each new conversion recompiles every
  build of the model. Rename the initializers in order of first use and clear
  the doc strings, as BlazePose GHUM Heavy does in `name_constants`
  in `utils/convert_helpers.py`. Two conversions then write the same file.
- `requirements-convert.txt` pins every package `convert.py` and `surgery.py`
  import, because the conversion environment comes from that file.
  `requirements-convert-nodeps.txt` optionally pins packages to install without
  their dependencies.
- A fresh conversion environment installs the newest release of every package
  the file leaves unpinned, so a long-lived local environment can hide a break.
  Pin a package that a pinned package imports without declaring it. setuptools
  82 and later no longer ship `pkg_resources`, which `clip-anytorch` 2.6.0
  imports: a fresh environment installed setuptools 84.2.1 and the conversion
  failed at `import clip` until `setuptools==78.1.0` was pinned. Run
  `scripts/run_model_conversion.sh` in a new environment before CI converts.

`scripts/run_model_conversion.sh <model-dir> default <output-dir>` runs it in a
fresh Python 3.12 environment. `default` names the model's one conversion.

### Conversion outputs

`conversion.outputs` lists every file the conversion publishes. The first name
ends in `.onnx`. Further graphs and `.json`, `.npy`, or `.npz` files may follow.
A file the package ships that only the official model can produce, such as a
tokenizer, a token table, or the arrays of an audio frontend, is a conversion
output under the name the package ships it with:

```yaml
conversion:
  outputs: [model.onnx, predictor.onnx, joiner.onnx, tokenizer.json, processor_config.json, frontend.npz, runtime_config.json]
```

In `convert.py` and build tests, read the output names with `conversion_outputs()`.
Pass one `--model` per output to `compile.py` in any order. `parse_arguments`
checks the file names and returns the paths in `conversion.outputs` order.
When renaming an output, update `conversion.outputs` and any scripts or tests
that use the old name. Check where the application opens packaged files such
as `tokenizer.json` by name. Then run the conversion again.

A published graph does not depend on a build profile. When a build profile needs
a structurally different graph, the conversion publishes both, and `compile.py`
picks one from the profile's parameters.

## `surgery.py`

Every other change made for the compiler belongs in `surgery.py`, even one that
leaves the results exactly the same. That includes a cut: an export that ends at
an inner tensor, such as the raw heads before the official decode step, or one
that starts after an official step. This split keeps the export comparable
with the official model.

- `convert.py` imports `prepare_model` from `surgery.py`. You run only
  `convert.py` for this step. `prepare_model` writes into a temporary directory of
  `convert.py` and returns the files it wrote. YOLO26n's surgery cuts the graph
  at its raw detection heads, before the box decode. A model without
  `surgery.py` publishes the export as it is.
- When surgery edits an ONNX graph, `convert.py` exports first and passes the
  export to `prepare_model`. When surgery rewrites the model in PyTorch,
  `convert.py` passes the checkpoint, and `prepare_model` rewrites the model and
  exports the graphs. Either way `convert.py` hands over the file it already has
  and writes no intermediate file only for `surgery.py` to read back.
- A value that fixes the exported graph's shapes, such as a streaming chunk
  size or a folded input size, is a constant in `surgery.py`, not a build
  parameter, because the published graph cannot depend on a build profile.
  Another input size is therefore another model. In a vision transformer the
  input size sets the token count, and MLA time can fall faster than the square
  of the token count: Depth Anything V2 Small's `w8a16` build takes 19.0 ms on
  the MLA at 392×518 (1037 tokens) against 72.4 ms at 518×686 (1814 tokens),
  3.8 times less for 1.75 times fewer tokens, and runs at 52.6 against 13.8 fps
  on a DevKit, while NYU Depth V2 abs_rel moves from 0.051 to 0.056.
  When an application shares the MLA with other models, a smaller size published
  as its own model can fit where the published size does not.
- Precision marks that depend on the build profile, such as the operations a
  mixed profile runs in BF16, are a compile step, not surgery. They belong in
  `quantize.py`'s [`apply_mixed_precision`](#quantizepy), which `compile.py`
  applies to a copy of the published graph in its temporary directory.
- When the application runs a file on the CPU that the conversion published,
  such as a tokenizer or lookup tables, `compile.py` copies it under the
  profile's output directory and lists each `path` and `sha256` as
  `runtime_files` in `compile-outputs.json`.
- When the official head picks anchors at run time and applies a layer only to
  the picked ones, export the forward pass that does the picking and cut it at
  the static tensors in front of it: the scores it picks by and the features it
  gathers. Publish the layer applied after the pick as a conversion output that
  the CPU applies. An export mode that drops the pick to stay static applies the
  layer to every anchor and may no longer compute the scores. YOLOE-26-seg-pf's
  prompt-free head scores its 4585-name vocabulary only where a proposal
  convolution passes, at strides 8 and 16. Ultralytics' own ONNX export
  (`export=True`) scores every anchor and leaves the proposal convolutions out,
  while the predict forward (`export=False`) exports them with a `NonZero` and
  `Gather` behind them. Cut there, the graph has static shapes and compiles to
  one MLA stage, and the CPU multiplies the kept anchors' class features by the
  vocabulary layer.
- When the only reader of a convolution's output is a `Gather` on the channel
  axis, keep only the channels it reads before you cut at that convolution:
  slice the convolution's weight and bias to them. A `Slice` on the channel axis
  likely behaves the same; that was not checked. A cut that
  declares the read width at the full convolution fails ONNX shape inference
  with `Inferred shape and existing shape differ in dimension 1: (512) vs (1)`,
  and one that keeps every channel computes and returns channels nothing reads.
  YOLOE-26n-seg-pf's proposal convolutions have 512 output channels, and its
  head reads channel 0 through `Gather(axis=1, index 0)`; the other sizes' have
  one. Cut at that one channel, the graph matched Ultralytics' predict on its
  test image, and the one-channel sizes' cut graphs stayed byte-identical.
- Check for a batched `MatMul` and `Add` fused into `Gemm` when the compiler
  includes the token count in attention weights or reports a mismatch between
  a spatial dimension and the channel count. In RF-DETR Seg Nano, the mask
  blocks project `[1, 78, 78, 256]` features. The fusion flattens them to
  `[6084, 256]` before the projection and restores the spatial axes afterward.
  For Depth Anything V2 Small, the compiler tried to reshape 384 × 384 weights
  to `(384, 1814, 6, 64)`. With `onnxsim==0.7.3`, skip that one fusion and
  still fold constants:

  ```python
  # Bad: fuses the batched MatMul and Add into Gemm.
  model, valid = simplify(model, overwrite_input_shapes={INPUT: INPUT_SHAPE})
  # Good
  model, valid = simplify(
      model,
      overwrite_input_shapes={INPUT: INPUT_SHAPE},
      skipped_optimizers=["fuse_matmul_add_bias_into_gemm_batched"],
  )
  ```
- One ONNX file holds at most 2 GiB without external data, so one export of a
  larger graph cannot be simplified as a whole. Export each part, such as one
  encoder block, join the parts with `onnx.compose`, and save the result with
  external data. Parakeet TDT 0.6B v3 and Nemotron 3.5 ASR Streaming 0.6B both
  export their encoders this way.
- Check a streaming encoder against its checkpoint over at least two
  consecutive chunks. The first chunk runs on zero caches, so it does not
  measure the cache path. Nemotron 3.5 ASR Streaming 0.6B shows this check.
- A block that the upstream code attaches with a forward hook, such as one that
  replaces a submodule's output, does not run in an export that calls each part's
  own forward function. Export the block as a part of its own. Compare the joined
  export with the upstream model run with its hook registered, on input without
  padding, and keep that comparison in the conversion so that every conversion
  runs it. Fluid Speech Pro's frame cleaner is such a block. Its upstream check
  found its verbatim encoder within 9.56e-4 of the upstream encoder.
- An export for a fixed window pads its input. A stage with a bias, such as a
  projection, leaves nonzero values in the padded rows, where the upstream model
  on the unpadded input has no rows. A convolution over rows after that stage,
  such as a depthwise convolution over frames, then reads those values into the
  last rows that hold audio. Multiply the convolution's input by the padding
  mask, given as a model input, so the rows that hold data match the upstream
  model. The tests of Fluid Speech Pro's `surgery.py` show that its frame cleaner
  matches the upstream block with the mask and differs without it.
- Export a cache-aware streaming encoder only at a lookahead its checkpoint was
  trained with, and choose among those by measuring each. Nemotron 3.5 ASR
  Streaming 0.6B lists 0, 3, 6, and 13 frames of 80 ms as
  `supported_num_lookahead_tokens` in its `processor_config.json`, so its chunks
  are 80, 320, 560, and 1120 ms. A shorter chunk returns text sooner. Its FP32
  WER on all 647 FLEURS en-US test recordings was 0.0826 at both 320 and 560 ms,
  so the FP32 model alone does not show what a chunk costs: measure the compiled
  build on a DevKit at each chunk you consider.
- When an encoder projects flattened features per frame, check whether
  [one convolution](optimization_patterns.md#flattened-feature-projection)
  can replace the flatten and linear layer.
- When every token uses the same audio keys and values, consider
  [computing them once in the encoder](optimization_patterns.md#cross-attention-kv-hoisting).
  Keep the decoder's growing self-attention cache separate.
- When a decoder runs one token at a time on the CPU, profile its attention
  products on the DevKit. For Cohere Transcribe 2.0 Nano, the ONNX Runtime
  step uses plain `MatMul` with keys shaped `(layer, head, head size, slot)`
  and values shaped `(layer, head, slot, head size)`. Each layer indexes its
  slice of the stacked tensors. Score the current token separately with
  `Mul` and `ReduceSum` so the step need not concatenate the entire cache.
  If a constant scale multiplies the query-key product, try folding it
  into the query norm's weight before the product. Apply the scale once
  and leave any additive mask unchanged. Compare logits and time both
  forms on the target. On a Modalix DevKit with ONNX Runtime 1.32, a
  `(8, 1, 128) × (8, 128, 438)` product took 0.47 ms alone and 1.81 ms with
  the scaling fused into it.
- When rebuilding an encoder and decoder in PyTorch, check both graphs against
  the official model during conversion. Compare the encoder's keys and values
  on full and padded inputs, then feed them to the decoder and compare logits
  token by token. Run the official model on a fixed sequence. Replay those
  same tokens through the exported step, updating the cache with its own
  outputs. A first-token check alone misses cache errors. Cohere Transcribe
  2.0 Nano's conversion measured a maximum absolute logit difference of
  0.0000334 across the checked steps.

This skill's repair and optimization steps decide which rewrites `surgery.py`
makes.

## `calibration.py`

`calibration.py` holds the model's calibration data: which samples, how they
are picked with a fixed seed, and how each is preprocessed. Its entry point
returns plain arrays, and [`compile.py`](#compilepy) wraps them in the Model
Compiler's input types:

```python
def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the seeded calibration images as one NHWC float32 batch."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])
```

For several inputs, return the arrays by input name, using the previous
component's outputs when the graph requires them. The module imports nothing
from the Model Compiler, because `accuracy.py` and `baseline_accuracy.py` may
import the same preprocessing on a machine without it. State each input's name,
shape, layout, dtype and normalization in the module, and say where the ONNX
layout and the layout the compiler takes differ.

In the Models repository it lists and reads the dataset's images with `image_names`
and `read_images` from `model_inputs.images`, a shared module under `tools/`
that also skips the `._` companion files macOS tar writes into an archive.
Pass `image_names` the suffixes as a tuple of lower-case strings, such as
`(".jpg", ".jpeg")`. ResNet-50's
[`calibration.py`](https://github.com/sima-neat/models/blob/main/models/resnet_50/scripts/calibration.py)
is one example.

- Calibration feeds quantization: the compiler runs sample images to choose the
  INT8 value ranges. It is not accuracy evidence.
- Only a component with `calibration_samples` in its parameters calibrates,
  and its profile then names a `calibration_dataset`. Precision alone does not
  decide it. LightStereo S's `w16a16` component calibrates on 16 samples,
  because the Model Compiler runs the square root that ends each instance
  normalization as an INT8 lookup table even when activations are BF16.
  In YOLO26n, `w8a8` calibrates on 20 images from a folder named `cal2017`,
  and `w16a16` and `w8a16` take no calibration dataset.
- Each sample adds compile time. The Models repository keeps a component's
  `calibration_samples` at 20 or fewer, and its `model-registry validate`
  checks that any declared `calibration_samples` is a positive integer. It also rejects a
  `numerical_fidelity` selection of more than 5 samples.
- In a model with several components, each component calibrates only when
  its own parameters say so, and a later component calibrates on inputs the
  recipe prepares from the earlier components. RF-DETR Nano's `w8a16_w16a16`
  skips calibration for its W8A16 backbone. Its W16A16 decoder still
  calibrates, because its Sin and Cos operations use INT8 lookup tables, and
  its calibration inputs are the compiled backbone's results on the
  calibration images, after the top proposals are selected.
- Results match the published ones only when calibration reads the same
  samples. Other images give a different INT8 model.
- `calibration.py` also selects the fidelity samples when `model.yaml`
  declares `numerical_fidelity`. `compile.py` runs them and writes the report.
  RF-DETR Nano takes one image set for both, passed as `--dataset` and
  `--fidelity-dataset` at the same path. If it finds images under `cal2017/`,
  it uses only those images, including subfolders. Otherwise it uses all images.
  The selected set needs at least 55 images. The script shuffles their names
  with seed 42, calibrates on positions 0–19 and compares on
  50–54, so no image is used for both. ResNet-50's `w8a8` calibrates on 20
  images of the ImageNet 2012 `cal2012/` set and compares on 5 images of the
  same set.
- Output fidelity does not rank precisions by their results. YOLOE-26s-seg-pf's
  `w8a16` build had a lower cosine than its `w8a8` build on all 12 outputs (for
  example 0.927 against 0.968 for the mask prototypes, on the same 5 images), yet
  matched the FP32 graph's detections better on 500 COCO images (box mAP50-95
  names aside 0.907 against 0.855). Choose between precisions on the model's own metric.
- When `accuracy.py` imports it, as ResNet-50's does, copy it to the DevKit
  beside `accuracy.py`, with `tools/model_inputs`. It stays a compile input.

## `compile.py`

`compile.py` shows the whole Model Compiler workflow for one build profile in
one place. Its `compile_model` function sits near the top of the file and
reads in the order the compiler runs. This single-component sketch follows
YOLO26n. Adapt the inputs, importer settings and audit to the model:

```python
def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset")
        images = prepare_calibration_data(dataset, int(parameters["calibration_samples"]))
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): images}))

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True)  # fails before a long compile when the directory exists

    with temporary_build_dir() as build_dir:
        importer = onnx_source(str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW", flexible_batch_size=True)
        loaded = load_model(importer, target=gen2_target)

        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        mpk_dir = build_dir / "mpk"
        quantized.compile(output_path=str(mpk_dir), log_level=compiler_log_level())

        archive = find_one_mpk(mpk_dir)
        audit_float32_single_mla_mpk(archive, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPES[name] for name in OUTPUTS])
        return Path(shutil.copy2(archive, component_dir / archive.name))
```

`InputName` comes from `afe.apis.defines`, `convert_data_generator_to_iterable`
from `afe.core.utils`, and `DataGenerator` from `sima_utils.data.data_generator`.
`temporary_build_dir()`, `find_one_mpk(directory)`, `audit_float32_single_mla_mpk`,
and `run_in_subprocess` come from `model_utils.compile`. Standard float32
single-MLA MPKs call `audit_float32_single_mla_mpk` directly from `compile.py`
with their input and output shapes (defaulting to `output_kernel="pass_through"`),
accepting one ELF and one MLA plugin, no host plugin and no shared object, and
the exact float32 interface and terminal kernel. Reserve
`scripts/utils/compile_helpers.py` for non-float32 byte tables, custom manifest
layouts inspected with `read_mpk_manifest`, multi-component handoff, custom
fidelity pairing, or model-specific precision-hint helpers.

`main`, the last function in the file, only parses the command line, calls
`compile_model`, and reports the MPK path. A model with precision marks calls `apply_mixed_precision` on the
loaded ONNX and saves the marked copy in the temporary directory before
`onnx_source` reads it. A model with several components, such as RF-DETR Nano,
compiles them in order. A later component that calibrates uses inputs the
recipe prepares from the earlier components' results.

An ONNX recipe takes this interface:

```text
scripts/compile.py --model <verified-source> [--model <verified-source> ...] \
  --output-dir <new-directory> --build-profile <profile-id> \
  [--dataset <verified-calibration>] [--fidelity-dataset <verified-fidelity-dataset>]
```

A model with a conversion takes one `--model` per conversion output, in any
order, and the recipe receives them in `conversion.outputs` order. A model that
pins an ONNX under `compilation.source` takes that one file. A profile compiles
all its components in one invocation named after the profile, so the command
derives the invocation from `--build-profile`. The recipe does this:

- It builds only a declared build profile, and stops with an error that names
  any other.
- It reads its build profile from `model.yaml` and reuses the shared utilities
  in `tools/model_utils/` ([the folder](#the-folder)) directly without copying
  or wrapping them. Give `compare_with_onnx` float32 samples, channels last and
  without the batch axis, for a model with one input, and give
  `write_fidelity_report` an output directory that exists. A recipe whose ONNX
  takes channels last keeps its own comparison, because `compare_with_onnx`
  feeds the ONNX channels first. The quantized model's
  `execute()` returns a 4-D output channels last, `[1, H, W, C]`, in the ONNX's
  output order (Model Compiler 3.0.1, a two-output probe and a 12-output
  detector). `compare_with_onnx` pairs each output by its NCHW shape, else by
  its size, and only reshapes, so for 4-D outputs pair them by order, transpose
  each to NCHW, and pass the pairs to `write_fidelity_report`. The recipe itself
  stays in the model's scripts: `quantize.py` holds quantization settings,
  named BF16 regions, `require_mixed_precision`, and `quantize_cpu_graph`,
  `calibration.py` holds preprocessing and sample selection, and `compile.py`
  holds direct AFE calls and calls to shared `measure_fidelity`,
  `audit_float32_single_mla_mpk`, and `run_in_subprocess`.
  `utils/compile_helpers.py` holds the model-specific support mechanics beyond
  `tools/model_utils/` without any compiler import or AFE method call.
- `numerical_fidelity` lists every output. When one output packs values of
  different scales, such as pixel coordinates beside logits, its cosine follows
  the large values: negating every visibility and presence logit in BlazePose
  GHUM Heavy's landmark output leaves its cosine at 0.993. In that case the
  recipe also compares the small values as named parts of the output, such as
  `Identity.visibility`, and the compile test limits their absolute error. Limit
  the mean error when a good build's largest error already spans much of the
  range: BlazePose's `w16a16` visibility moved by up to 0.28 and by 0.028 on
  average. A score output of one value per sample gets a limit on its largest
  error, because a cosine over a few values ignores their scale.
  Fix the seeded selection before you see its result, and state which inputs it
  leaves out. A sigmoid is steep near 0.5: `w16a16` moved BlazePose's pose
  probability by at most 0.03 on the five selected crops, which the model scores
  above 0.97. On five crops from images that annotate one person, the kind its
  accuracy test scores, it moved by up to 0.38 and one landmark's presence by up
  to 0.33, both past the test's limits. The model scores three of those crops
  0.10, 0.75, and 0.81. A decision at a threshold of 0.5 can flip there, so
  report such inputs separately.
- The MPK audit identifies the model's outputs by their order and byte sizes,
  not by their names. The MPK's outputs are the plugin outputs in `*_mpk.json`
  that no other plugin reads, and the compiler names them after its last
  plugin: `pass_through_out_0` and `pass_through_out_1` in a `dino_resnet_50`
  build, `cast_4/assignment` in a `lightglue_superpoint` `w16a16` build. In
  both `dino_resnet_50` builds they came in the ONNX's output order. Check the
  order on your own build: by byte size when the outputs' sizes differ, and
  otherwise by comparing each MPK output with the ONNX's outputs on one input.
  A float32 output takes four bytes per value.
- When a compile fails without a clear error, compile again at `DEBUG`. Run a
  Models recipe with the environment variable `GITHUB_ACTIONS=true` set, which
  `compiler_log_level` reads. In your own recipe, pass
  `log_level=logging.DEBUG` to `quantize` and `compile`. Model Compiler 3.0.0.2
  then logs the quantization configuration and each MLA scheduling and memory
  decision. For ResNet-18 `w8a8` that is about 6,700 log lines in place of 70,
  with the compile time unchanged at about a minute.
- It passes `Model.compile` an extra keyword argument only when the compiler
  reads that argument and the value differs from its default. In Model
  Compiler 3.0.0.2, `Model.compile` accepts unknown keyword arguments through
  `**kwargs` without an error, so a leftover or misspelled one looks like a
  setting and changes nothing.
- It quantizes the published graph or a copy carrying that profile’s precision marks.
  It writes exactly one `<model-id>_<profile-id>_mpk.tar.gz` under
  `<output-dir>/<component-id>/` for each component, by passing
  `<model-id>_<profile-id>` to the compiler as the model name. A profile with
  several components adds `_<component-id>` to both.
- It runs quantize and compile inside `temporary_build_dir()`, or catches
  `SystemExit` around them itself. The Model Compiler can stop a failed
  quantization or compilation with `SystemExit()`, which ends the process with
  exit code 0 and leaves no MPK:

  ```python
  # Bad: a fatal compiler error exits 0, and the caller sees success.
  quantized = loaded.quantize(...)
  quantized.compile(output_path=str(mpk_dir))
  # Good: temporary_build_dir() raises RuntimeError for that exit.
  with temporary_build_dir() as build_dir:
      quantized = loaded.quantize(...)
      quantized.compile(output_path=str(build_dir / "mpk"))
  ```
- It writes `fidelity.json` in `<output-dir>` when `model.yaml` declares
  `numerical_fidelity`, and stops before compiling when `--fidelity-dataset` is
  missing.
- For several components, it also writes `<output-dir>/compile-outputs.json`
  with each component's MPK path and SHA-256 and its derived graph's SHA-256.
- It never downloads undeclared data. Download, checksum, MPK validation, and
  publication stay in shared tooling, out of model code.

## `quantize.py`

`quantize.py` is the one place that shows how a model quantizes. It is a module
that `compile.py` imports, with no command line. It holds `quantization_config`,
and for a model with precision marks or Q/DQ overrides, `apply_mixed_precision`
and `require_mixed_precision`:

```python
def quantization_config(parameters: dict) -> QuantizationParams:
    """The Model Compiler's quantization settings for one component's parameters."""


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """A marked copy of the component's graph for a mixed profile, or the graph unchanged."""


def require_mixed_precision(quantized, ...) -> None:
    """Verify that the Model Compiler kept the marked operations at their requested precision."""
```

- `quantization_config` takes the component's `parameters` from `model.yaml` and
  returns its activation and weight formats, calibration method, bias
  correction, and per-token setting. Each supported precision gets its own
  explicit branch, and any other value raises an error.
- `apply_mixed_precision` marks the operations of a region, such as attention,
  normalization or GELU, to run in another precision (or inserts profile-specific
  Q/DQ range pairs). It works on a copy, picks regions from the selected
  component's parameters or the actual profile ID, and returns the graph unchanged
  for a profile without marks. The published ONNX stays as `convert.py` wrote it.
  `compile.py` saves the marked copy in its temporary directory before the Model
  Compiler loads it, and after quantization calls `require_mixed_precision` from
  `quantize.py` (which imports `QuantizationPrecision` lazily inside the
  function) to check that the marked operations came out at their precision.
  `quantize.py` never imports `calibration.py`, `PIL`, `onnxsim`, `onnxruntime`,
  `afe`, or `sima_utils` at module top level.
  SegFormer B0's `w8a8_mixed` profile keeps attention, normalization and GELU
  in BF16 this way, while its `w8a8` profile, with the same precision
  parameter, has no marks.
- Leave every output of a model in one precision. An output that a BF16 region
  produces leaves the MPK through a cast, and one that INT8 operations produce
  through a dequantize. Neat Core 0.6.2 ran only one of the two after the model,
  so the application received only the outputs of that kind, with no error or
  warning.
  A YOLOE-26-seg-pf `w8a8_mixed` build with 9 BF16 heads and 3 INT8 heads
  compiled and passed its MPK audit, which lists all 12 outputs, and returned
  only the 3 dequantized ones on a DevKit with Core 0.6.2. Its model info showed
  `selected_post_kind = dequantize` and the post kernels `cast` and `dequantize`.
  Mark the last operations of every output in the same precision, and run one
  prediction on a DevKit before you measure the build.
  BoxDecode `YoloV26Seg` at least makes the same demand of the heads it
  decodes; other decode types were not checked. A YOLOE-26-seg
  detector with INT8 mask prototypes beside BF16 box, class and mask
  coefficient heads compiled, and BoxDecode `YoloV26Seg` refused it on the
  DevKit with `boxdecode selected carrier lineages mix incompatible source
  dtypes`. With the prototypes' last convolution and its SiLU BF16 as well, it
  decoded.

### CPU decoder weights

When a CPU decoder uses ONNX Runtime dynamic quantization, inspect the
inputs to each weight projection. A constant behind a `Transpose` or
`Reshape` can escape quantization. In `quantize_cpu_graph`, save a temporary
copy with ONNX Runtime's basic optimizations (`ORT_ENABLE_BASIC`). Check
that the constant transforms folded into initializers before passing that
copy to `quantize_dynamic`. Keep the original FP32 graph for the baseline.

If the same table supplies the token embedding and the output projection
and both should use 8-bit weights, quantize both `Gather` and `MatMul`.
Inspect both uses in the saved graph. Cohere Transcribe 2.0 Nano's decoder used a UINT8 lookup
table and an INT8 projection. All 37 constant-weight matrix products became
`MatMulInteger`. The 16 attention products reading runtime keys and values
remained floating-point `MatMul` operations. Trace the operands to distinguish
these cases. The counts depend on the graph.

### One configuration per precision

One `QuantizationParams` call per precision sets every field that build needs, so a reader sees
a build's settings in one place. The blocks below show that structure. Each model chooses its own
calibration method and options.

```python
# Bad: both builds share one chain, so no single place shows what w8a16 gets.
config = default_quantization.with_weight_quantization(int8_weights)
if precision == "w8a8":
    config = config.with_calibration(HistogramMSEMethod(calibration_bins))
else:
    config = config.with_activation_quantization(bfloat16_scheme()).with_calibration(SkipCalibration())
return config.with_per_token_quant(precision == "w8a16")
```

```python
# Good
if precision == "w8a8":
    return QuantizationParams(
        calibration_method=HistogramMSEMethod(calibration_bins),
        activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
        weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        biascorr_type=BiasCorrectionType.REGULAR,
    )
if precision == "w8a16":
    return QuantizationParams(
        calibration_method=SkipCalibration(),
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        per_token_quant=True,
    )
raise ValueError(f"unsupported precision: {precision}")
```

A build that skips calibration passes no data. A placeholder makes the build read as calibrated.

```python
# Bad: a zero image stands in for calibration data.
samples = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))
```

```python
# Good: compile.py
calibration_data = None
if "calibration_samples" in parameters:
    images = prepare_calibration_data(dataset, int(parameters["calibration_samples"]))
    calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): images}))
```

### Formats and scales

A quantized value is an integer code times a scale. A scale may vary only along an axis
the operation does not sum, because the integer sum is rescaled once, at the end. For a
convolution or MatMul the summed axis is the input channels, so weights take one scale per
output channel, and activations never take one per channel.

| Precision | Activations | Weights |
|---|---|---|
| INT8 | asymmetric, one scale per tensor, set by calibration | symmetric, one scale per output channel or per tensor |
| INT4 | rejected | symmetric blocks with a scale per output channel, BF16 activations only |
| BF16 | no scale, converted to INT8 on each call before an INT8-weight operation with one scale per tensor or per token with `per_token_quant=True` | no scale, BF16 activations only |
| INT16 | rejected | rejected |

- A per-token scale comes from the layer's input, one per position: a `[1, 56, 56, 256]`
  input gets 3136. It is computed on each call, so it needs BF16 activations.
- `with_activation_quantization(bfloat16_scheme())` also turns `per_token_quant` on. A
  `QuantizationParams(...)` call leaves it off until the build sets it.
- When a w8a8 transformer loses accuracy, run `--analyse-error`
  ([quantize_compile.md](quantize_compile.md)). Large error in the layers after a
  LayerNorm points to a few loud activation channels setting their tensor's one scale,
  and w8a16 removes that limit.
- Calibration can cut a transformer's rare large activations off. When a w8a8 transformer
  build loses accuracy with histogram MSE, compare it with min-max calibration, which keeps
  the whole range. On a DevKit, Depth Anything V2 Small's `w8a8_mixed` lost 5.1% AbsRel
  against FP32 with min-max and 8.4% with histogram MSE, at the same speed. Choose by
  measurement, because a wider range also makes every INT8 step larger.
- A calibrated INT8 output clips the values above its range, so a score output can stop
  rising at one value. Before you compare a w8a8 build's detections, look for a top score
  that repeats. On a DevKit and 500 COCO images, the five sizes of YOLOE-26-seg-pf's
  `w8a8` build, calibrated on 20 images without bias correction, gave 13% to 20% of their
  detections above a score of 0.25 one and the same score (0.737, 0.779, 0.751, 0.664 and
  0.500 for n, s, m, l and x), most likely the top of the INT8 stride-32 vocabulary
  logits. The `w8a8_mixed` builds, with every head in BF16, that convolution among them,
  repeated no score that way
  (no value held more than 0.5% of their detections) and reached 0.994 to 0.998 on the
  same images. Tied scores decide which name wins, so the mixed builds matched the FP32
  graph's names better (mAP50-95 with names 0.014 to 0.094 higher), while their box
  mAP50-95 names aside differed by -0.008 to +0.031.
- An INT8 output that carries a masking constant beside its real values gets one scale for
  both. YOLOE-26's prompted detectors give an unused prompt slot the logit −16384, and their
  calibration feeds fill 1 to 80 of the 80 slots. In their plain `w8a8` builds, without BF16
  heads, the manifest dequantizes each class-logit output with scale 0.015564 and zero point
  127, so its codes step by 64.25 logits from −16384 to 0, and every real logit rounds to 0
  or −64.25. The manifests of all five sizes, n to x, of YOLOE-26 and YOLOE-26-seg show
  that same scale with bias correction on, and so do those of size s without it. On a
  DevKit, all of them scored mAP50-95 0.0000 on the 5000 COCO val images, where their
  `w16a16_w8a8_mixed` builds, which keep the logits from the class embedding on BF16,
  scored box mAP50-95 0.279 to 0.448. Calibrated with all 80 slots filled instead, the
  YOLOE-26s build's class-logit steps were 0.18 to 0.31 logits and it scored 0.346, but its
  INT8 range then no longer reached the masking constant: with 1, 5 or 20 of the 80 prompts,
  every unused slot scored 0.137 (sigmoid −1.84) on every anchor and filled the 300
  detections, and its box mAP50-95 over those classes on 500 COCO images fell 0.09 to 0.12
  below the mixed build's. A masking constant of −64, close to the real logits' range (down
  to −45, −48 and −76 by level with all 80 slots filled), kept the unused slots at 0 with
  the calibration feeds of 1 to 80 prompts, but scored 0.330 against the mixed build's
  0.358. Before you benchmark an INT8 build of a graph that masks
  an output with a constant, read that output's dequantize step in the manifest, and score
  the build with fewer prompts than slots as well as with all of them.
- Measure `w8a16` before you ship it as a faster BF16. Its activations stay BF16 between
  operations, and how much faster than BF16 it runs depends on the model's size. On
  YOLOE-26's prompted detectors it ran 9% slower than BF16 at size n (242.9 against 267.6
  detector images/s, 6% slower with masks), 1% faster at s (8% with masks), and 17% to 73%
  faster at m, l and x (42.8 against 28.9 detector images/s at x). Its MLA stage took 4.07 against
  3.69 ms at n, 6.19 against 6.30 ms at s, and 23.3 against 34.5 ms at x. Prompt-free, it
  ran at BF16's speed at n and 6% to 72% faster from s to x. `w8a8` with BF16 heads stayed
  2.2 to 2.9 times faster than `w8a16` at m, l and x on all three models. Its accuracy was
  at or below that `w8a8` build's on both prompted detectors at every size (COCO box
  mAP50-95 against CI's `w8a8` builds, calibrated on 20 images: 0.004 lower at n, within
  what two calibrations differ by, and 0.006 to 0.010 lower at s to x), and it rose above
  it only on the prompt-free model (box mAP50-95 names aside 0.03 to 0.10 higher, against
  the FP32 graph's own detections on 500 COCO images).
- Bias correction (`biascorr_type=BiasCorrectionType.REGULAR`) changed only the MLA ELF of
  YOLOE-26's size s builds, and not their MLA time. On YOLOE-26-seg-pf's `w8a8_mixed`
  builds it raised agreement with the FP32 graph's detections on 500 COCO images at all five
  sizes (with names by 0.007 to 0.024), and it moved the prompted detectors' COCO mAP50-95
  at size s by under 0.001. On the plain `w8a8` build of the same model it raised agreement
  with names at four sizes and lowered it by 0.018 at size l. The m, l and x builds with and
  without it were calibrated on different hosts, which alone moves agreement by up to 0.010
  ([reproduce a published model](#reproduce-a-published-model)). Measure it on each
  profile, as any other option.
- INT8 rounds each weight on its own. When a depthwise filter has large weights that sum
  to about zero, rounding moves that sum, and the filter's output shifts with the
  brightness of its input. Look for such filters in the first layers of a w8a8 model, and
  run those layers BF16.
- A read-out that averages positions by their softmax probabilities, as stereo and depth
  models do, turns a small probability error into a large position error. In a w8a8 build,
  run it BF16 from the softmax to the output, weights included, and rewrite it as
  [`centred-softmax-readout`](optimization_patterns.md#centred-softmax-readout). On a DevKit,
  this and BF16 first layers cut LightStereo-S's `w8a8_mixed` loss against FP32 from 15.7% to
  7.4%.
- Consider BF16 for a masked softmax pooling. An INT8 build of YOLOE-26's visual prompt encoder, which
  pools features with a masked softmax over the example region, gave an embedding with cosine 0
  against the float one on Model Compiler 3.0.0. The likely cause is that the finite score
  outside the example region sets the softmax's INT8 range. That cause is not verified. The
  encoder ships BF16 in every profile. For the BF16 form of the mask, see
  [`binary-mask-simplification`](optimization_patterns.md#binary-mask-simplification).
- An `ai.sima` `AnnotatePrecision` node sets the precision of the operation before it, and
  one between a convolution or addition and its activation stops the two from fusing. Put
  one mark after the activation, and it covers both. A `ConvTranspose` and the
  `BatchNormalization` after it are quantized separately, so mark each. In LightStereo-S's
  `w8a8_mixed`, marking only the activations removed four separate BF16 `ClipOp`s.
- A BF16 mark right behind a graph input did not keep that input BF16 in an INT8
  build. Read the compiled MPK's manifest: it lists each input's quantize step and
  scale. YOLOE-26's mixed detectors mark their `text_embeddings` and
  `prompt_mask` inputs BF16, and their manifests show both quantized to INT8 on the
  DSP, `text_embeddings` with scale 402.971 and zero point 4 for YOLOE-26s and
  324.600 and 26 for YOLOE-26n, where the BF16 build casts them. Quantizing the
  FP32 graph's `text_embeddings` with those scales clipped 2 of 40960 values of the 80
  COCO class embeddings and moved mAP50-95 on 500 COCO images by −0.03 (s) and
  +0.03 (n) points. When an input needs finer steps than one INT8 scale gives,
  measure the loss this way, with the manifest's scale, before you change the recipe.

## Reproduce a published model

[Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md)
walks through YOLO26n `w8a8`. For another model, take the build profile,
conversion outputs, calibration set and fidelity set from that model's
`model.yaml`, not from YOLO26n (steps 3 and 4 note where they differ). Run each command from the root of a clone of the Models repository.
The clone must hold the shared modules these commands use, which
`ls tools/model_inputs tools/model_utils/compile.py` confirms. When
it prints an error, check out the branch or release this skill came from.

A rebuild matches the published build only when calibration reads the same
samples. A profile with a `calibration_dataset`, such as YOLO26n's `w8a8`,
calibrates on the registered archive, which needs Dataset Registry access.
Calibrated on other images, it is a different INT8 model, so compare its
accuracy and speed with the published results, not its bytes. A profile
without a `calibration_dataset`, such as YOLO26n's `w16a16`, reads no
calibration images.

A calibrated build also depends on the host that compiles it, so compare one
from another machine by its results, even when it read the same samples. The
same inputs and Model Compiler on two x86 hosts, one with AVX-512 and one
without, each with its own system libraries, gave calibrated builds whose
quantization scales differed in the sixth or seventh significant digit (one by
0.07%), so their MLA ELF and manifest differed too. On a DevKit, three such
builds of YOLOE-26n-seg-pf's `w8a8` matched the FP32 graph's detections on 500
COCO images within 0.007 of each other names aside and 0.010 with names: treat
smaller differences between calibrated builds of two hosts as noise. Limiting
the AVX-512 host's numeric libraries to AVX2 (`OPENBLAS_CORETYPE=Haswell`,
`ATEN_CPU_CAPABILITY=avx2`, `ONEDNN_MAX_CPU_ISA=AVX2`,
`MKL_ENABLE_INSTRUCTIONS=AVX2`, and `NPY_DISABLE_CPU_FEATURES` set to the
AVX-512 features) brought its scales within about 4e-7, relative, of the other
host's, but not equal. An uncalibrated build, YOLOE-26n's `w16a16_w8a16`, whose
three components are BF16 or `w8a16`, came out with byte-identical ELFs and
manifests on both hosts; only its archives differed, in the file metadata tar
keeps.

| You need | Check it |
| --- | --- |
| Python 3.12 and internet access, for the conversion | `python3.12 --version` |
| The Model Compiler at the version the repository's [`deps/manifest.json`](https://github.com/sima-neat/models/blob/main/deps/manifest.json) pins under `model-compiler`, active in the compile shell | `python -c 'import afe; print("Model Compiler Python APIs available")'` |
| A Modalix DevKit with PyNeat, for the measurements | `~/pyneat/bin/python -c 'import pyneat; print(pyneat.__version__)'` |

Once, with the Model Compiler environment active, install the clone's Python
tools into it from the repository root, and check where Python finds them:

```bash
python -m pip install --no-deps -e .
python -c "import model_utils; print(model_utils.__file__)"
```

The check prints a path under the clone's `tools/model_utils/`. The install
reads changes from the clone, so the `python` and `model-registry` commands
below need no `PYTHONPATH`. `--no-deps` leaves the compiler's packages
unchanged. It also skips `boto3`, which only registry publication uses. The
install has the same package name, `sima-neat-model-registry`, as the author
package `sima-cli neat install` puts in that environment: it replaces that
package, and a later `sima-cli` reinstall replaces it. Run the check again
after either one. The conversion in step 3 builds its own environment, and the
DevKit measurements use PyNeat's Python.

1. Pick a build profile declared in `models/yolo26n/model.yaml`.
2. Get the calibration images. Without SiMa access, create a folder named
   `cal2017` with at least 20 COCO images from outside `val2017`, and set
   `calibration` to the directory that holds it. On SiMa's private network or
   VPN, with Dataset Registry access as
   [Datasets](https://github.com/sima-neat/models/blob/main/docs/datasets.md#set-up-artifactory-access-first)
   describes, resolve the registered archive instead:

   ```bash
   calibration="$(model-registry fetch-calibration models/yolo26n \
     --build-profile w8a8 --component model --json | jq -r .path)"
   ```
3. Convert the checkpoint:

   ```bash
   scripts/run_model_conversion.sh models/yolo26n default build/yolo26n/onnx
   ```

   A model that pins its ONNX under `compilation.source`, such as `resnet_50`,
   has no `convert.py`, and this script stops for it. Fetch the verified file
   instead, and pass `"$model"` as `--model` in step 4:

   ```bash
   model="$(python -m model_registry fetch models/resnet_50 --json | jq -r .path)"
   ```

4. Compile, with the Model Compiler environment active:

   ```bash
   python models/yolo26n/scripts/compile.py \
     --model build/yolo26n/onnx/model.onnx \
     --output-dir build/yolo26n/w8a8 \
     --build-profile w8a8 \
     --dataset "$calibration"
   ```

   `compile.py` imports `model_utils` and `model_registry`, which read
   `model.yaml`, and `calibration.py` imports `model_inputs`, all from the
   install above. Its last line reads `Compiled MPK:`, followed by the path of
   `build/yolo26n/w8a8/model/yolo26n_w8a8_mpk.tar.gz`.

   To build `w16a16` instead, pass `--build-profile w16a16` with a new output
   directory, such as `build/yolo26n/w16a16`, and leave out `--dataset`:
   YOLO26n's `w16a16` reads no calibration images.

   A model that declares `numerical_fidelity` also takes
   `--fidelity-dataset "$fidelity"`. Set `fidelity` to a directory of the
   dataset that `numerical_fidelity.dataset` names, or, with the access step 2
   names, resolve the registered archive. ResNet-50, for example, calibrates
   and compares on the ImageNet 2012 calibration set (images under
   `cal2012/`), not on the COCO set of step 2:

   ```bash
   calibration="$(python -m model_registry fetch-calibration models/resnet_50 \
     --build-profile w8a8 --component model --json | jq -r .path)"
   fidelity="$(python -m model_registry fetch-fidelity-dataset models/resnet_50 \
     --build-profile w8a8 --component model --json | jq -r .path)"
   ```
5. Check the archive:

   ```bash
   python -m model_registry verify-mpk build/yolo26n/w8a8/model
   ```

   It prints `Valid artifact: yolo26n_w8a8_mpk.tar.gz`.
6. Measure the MPK on a DevKit with the `sima-benchmark-model` skill.

`scripts/run_model_compilation.sh` is the runner CI uses. For a model whose
`compilation.source` is `conversion`, it fetches the conversion outputs that CI
published and passes each as a `--model`. That fetch needs CI's registry
credentials. Call `compile.py` with your own conversion outputs instead.

| What you see | Fix |
| --- | --- |
| `No module named 'afe'` | Activate the Model Compiler environment. In the Neat SDK, run `activate-model-compiler`. |
| `No module named 'model_utils'`, `'model_registry'` or `'model_inputs'` | The clone is not installed in the active environment, or a `sima-cli` reinstall replaced it. Activate the Model Compiler environment and repeat the install and check above. |
| `FileExistsError` from `convert.py` or `compile.py` | Delete the output directory, or name a new one. |
| `pass one --model per conversion output: <names>` | Pass one `--model` for each name the message lists, as the conversion wrote them. |
| `pass one --model, the verified ONNX source, not <paths>` | For a model that pins its ONNX, pass that one `.onnx` file. |
| `model does not exist: <path>` | Pass the ONNX that step 3 wrote or fetched. |
| `argument --build-profile: invalid choice` | Pass a name the message lists, from `build_profiles`. |
| `<build-profile> requires --dataset`, such as `w8a8 requires --dataset` | The build's component declares `calibration_samples`. Pass the calibration dataset in the form the model's `calibration.py` reads. |
| `dataset does not exist: <path>` | Pass `--dataset` an existing calibration archive or directory. |
| `cannot select 20 calibration images from 0 cal2017 images` | Put at least 20 images in a folder named `cal2017`. |
| `model.yaml declares numerical_fidelity; pass --fidelity-dataset` | Pass the dataset that `numerical_fidelity.dataset` names. |
| `yolo26n: resolve conversion with plan-stages before compilation` | Pass your own conversion outputs to `compile.py` with `--model`. |

A model with `compilation.format: huggingface` is a language, vision-language,
or speech model. Its `scripts/compile.sh` compiles the pinned checkpoint through
`scripts/run_llima_compilation.sh` into a deployment folder, not an MPK.
