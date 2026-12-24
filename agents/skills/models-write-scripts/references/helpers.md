# Helpers

Read this before you write or refactor a model script, move code out of a stage script, add a
shared function, or import code from another stage. This page decides where code goes. Each helper
file has its own guide: [convert](convert-helpers.md), [surgery](surgery-helpers.md),
[compile](compile-helpers.md), [accuracy](accuracy-helpers.md) and
[performance](performance-helpers.md).

A stage script shows customers how things are done at SiMa (export, surgery, AFE quantization and
compilation, Neat graph setup, Core benchmarking, and dataset evaluation), and nothing else. Reuse
`tools/model_utils/` and `tools/model_inputs/` first, and move the model- or task-specific support
mechanics that remain to `scripts/utils/<stage>_helpers.py`. A model has no helper only when its
scripts hold no such mechanics.

## Contents

- [Where code goes](#where-code-goes)
- [Stage ownership](#stage-ownership)
- [Sharing across stages](#sharing-across-stages)
- [When to extract](#when-to-extract)
- [Read each script alone](#read-each-script-alone)
- [Moving a helper](#moving-a-helper)

## Where code goes

| Code | Home |
|---|---|
| model metadata (including `model.conversion_outputs`), lifecycle, CI and publication | `tools/model_registry/` |
| conversion command line and verified source | `tools/model_utils/convert.py` |
| generic, compiler-free ONNX graph and export utilities: `shapes`, `rename_value`, `prune`, `finalize_graph`, `fold_constants`, `validate_export`, `open_session`, `synthetic_input`, `GraphIndex`, `index_graph` (lazy-imports `onnxsim` and `onnxruntime`) | `tools/model_utils/onnx_graph.py` |
| compile mechanics: `parse_arguments`, `component_parameters`, `compiler_log_level`, `temporary_build_dir`, `find_one_mpk`, `read_mpk_manifest`, `audit_single_mla_mpk`, `audit_float32_single_mla_mpk`, `run_in_subprocess` | `tools/model_utils/compile.py` |
| ONNX-vs-quantized comparison and `fidelity.json`: `compare_with_onnx`, `write_fidelity_report`, `fidelity_report`, `measure_fidelity` | `tools/model_utils/fidelity.py` |
| generic accuracy-stage CLI (`parse_accuracy_args`), `--mpk` validation (`parse_mpk`, `parse_mpks`), `RunnerQueue`, `prefetched`, `log_progress`, and `save_accuracy_report` | `tools/model_report/accuracy.py` |
| generic performance-stage CLI (`parse_performance_args`, `parse_multi_performance_args`) and `--mpk` validation (`parse_mpk`, `parse_mpks`) | `tools/model_report/performance.py` |
| 720p benchmark frame helpers (`read_rgb`, `letterbox_to_720p`, `load_frame`, `FRAME_WIDTH`, `FRAME_HEIGHT`) | `tools/model_inputs/frame.py` |
| dataset, subset, and package inputs for the DevKit | `tools/model_inputs/` |
| measurements and report contracts | `tools/model_report/` |
| generic host versions of Neat's preprocessing and BoxDecode, for baselines only | `tools/model_report/preproc.py`, `tools/model_report/boxdecode.py` |
| ONNX Runtime sessions and reference files, for baselines only | `tools/model_report/onnx_baseline.py` |
| a baseline's sample selection, prediction steps, scoring call and model settings | the model's `baseline_accuracy.py` ([sharing host code](baseline-accuracy.md#sharing-host-code)) |
| one model's architecture-, framework-, task-, or pipeline-specific support mechanics for one stage beyond `tools/model_utils/`, `model_report.{accuracy,performance}`, and `frame.load_frame` (such as custom ONNX matchers, COCO row/stat builders, DOTA tiling, or dependent runner threads) | `models/<id>/scripts/utils/<stage>_helpers.py` |
| one model's architecture-specific ONNX graph matching, extraction, splicing and custom validation behind `surgery.py` | `models/<id>/scripts/utils/surgery_helpers.py` |
| one model's own algorithm, network part or dataset format | the documented script that owns the step, or its stage helper. Never a new file ([allowed files](#allowed-files)) |
| a trivial forwarding wrapper around `tools/model_utils/`, `tools/model_inputs/`, or a single 1-line call | inline in the stage script (never add a forwarding wrapper) |

`utils/` holds only `__init__.py` (docstring only) and whichever of the five stage helpers the
model needs. Delete `scripts/utils/__init__.py` (and `scripts/utils/`) when no stage helper remains.

### Allowed files

`scripts/` holds only the files that
[create the directory](../../../../docs/adding-a-model.md#2-create-the-directory) lists. Never add
another one, whatever its name or purpose. When code seems to fit none of them, simplify it with
`tools/model_inputs/` or `tools/model_utils/`, or put it in the script that owns the decision.
A new kind of file needs the owner's approval and a change to that list first.

[A test](../../../../tests/test_script_helpers.py) fails on any other file. It names the older models
that still hold one, such as LightStereo's `scene_flow.py`. They are no example to follow, and that
list only shrinks.

Follow [`coding-style.md`](../../../coding-style.md#every-script) in helper files too: a 1-line
module docstring naming the caller, no Google `Args:`/`Returns:` blocks, `#` comments only for
*why*, and zero semicolons in prose or comments.

## Stage ownership

Use a local helper for one script's support code. A caller of `surgery.py` also reaches
its graph helper. Keep both out of DevKit scripts because they can require ONNX.
[The ownership test](../../../../tests/test_script_helpers.py) follows direct and nested imports.
The table shows direct effects. A new compile run also changes the identity of its benchmarks.

| Helper | Reached by | Direct effect | What it never holds |
|---|---|---|---|
| [`utils/convert_helpers.py`](convert-helpers.md) | `convert.py` | conversion | source, reference, seeds, tolerances |
| [`utils/surgery_helpers.py`](surgery-helpers.md) | `surgery.py` and its host callers | compile, plus conversion when imported | the split, the rewrites and their order |
| [`utils/compile_helpers.py`](compile-helpers.md) | `compile.py`, `quantize.py`, `calibration.py` | compile | AFE imports, direct compiler calls and precision choices |
| [`utils/accuracy_helpers.py`](accuracy-helpers.md) | `accuracy.py`, `baseline_accuracy.py` | accuracy | split, metrics, empty results, denominators |
| [`utils/performance_helpers.py`](performance-helpers.md) | `performance.py` | performance | the clock, warmup, counts, exclusions |
| none | `inference.py` ([inference.md](inference.md)) | | |

A benchmark that imports `calibration.py` therefore keeps `utils/compile_helpers.py` out of that
import chain. Support code behind such a `calibration.py`, such as an annotation reader, stays in
`calibration.py` and reads through `model_inputs.images`. Follow [host imports](workflow.md#host-imports-stay-compiler-free)
for compiler-free and lean-venv boundaries across `tools/model_utils/onnx_graph.py`, `quantize.py`,
and `scripts/utils/`. `inference.py` imports no `model_utils`, `model_registry` or ordinary sibling.
Follow nested imports too: a compile helper that imports `inference.py` would depend on code the
compile fingerprint excludes.

Before a push, compare each build's fingerprints with the base
([stages and fingerprints](../../../rules.md#stages-and-fingerprints)). If an accuracy helper edit
changes a compile or conversion fingerprint, or no accuracy fingerprint, report it: the
fingerprint code and this table disagree.

## Sharing across stages

Host code two stages need, such as preprocessing, lives in the module that owns the decision, and
the other stage imports that module. CLIP ViT-B/16, SigLIP 2 and LightGlue import `calibration.py`
from `surgery.py` or `convert.py` so the converted graph and calibration share preprocessing.
Such a module:

- loads on a host without AFE, PyNeat or the exporter
  ([host imports](workflow.md#host-imports-stay-compiler-free))
- becomes an input of every stage that imports it: once `surgery.py` imports `calibration.py`, an
  edit to `calibration.py` reruns conversion as well as every build. Name that in the change.

```python
# Bad, in accuracy.py: an edit meant for compilation changes what accuracy scores,
# and the helper's ONNX Runtime import can fail on a DevKit.
from utils.compile_helpers import decode_image
```

```python
# Good: import the owner, as YOLO26n's accuracy.py does.
from calibration import decode_image
```

## When to extract

Ask two questions: **does this function teach a customer how SiMa runs the stage**, and **who
would want the next change**?

1. **Keep SiMa decisions and API calls in the stage script.** The customer should see the
   upstream load and export, the named graph rewrites, the calibration sample choice, the AFE
   quantize/execute/compile calls, the Neat graph setup, `Model.benchmark()` or the timed clock
   with `TelemetryMonitor`, and the `subset.sample` draw with scorer calls, even when sibling sizes
   agree. Keep `inference.py` standalone with zero `tools/` or `utils/` imports.
2. **Reuse `tools/model_utils/` and `tools/model_inputs/` first for generic mechanics.** Call the
   shared functions in [Where code goes](#where-code-goes) directly from the stage script. Pass
   each model's values explicitly and keep zero per-model switches or flags in `tools/`.
3. **Move the model- or task-specific support code that remains to `scripts/utils/<stage>_helpers.py`.**
   Omit `utils/accuracy_helpers.py` and `utils/performance_helpers.py` whenever
   `model_report.{accuracy,performance}` and `frame.load_frame` cover the script's non-SiMa plumbing, and
   delete `scripts/utils/` when no stage helper remains. Each stage's `*-helpers.md` guide lists
   the exact boundary.

Never set an arbitrary line target, and never add a trivial forwarding wrapper around
`tools/model_utils/`, `tools/model_inputs/`, or a 1-line call. Never move direct AFE calls, `Model.benchmark()`,
`perf_counter()` or `TelemetryMonitor`, or `subset.sample` into a helper:

```python
# Bad: boilerplate hides how SiMa runs the stage.
def validate_export(path): ...   # 35 lines of onnx.checker and TensorProto checks inline in convert.py
def parse_args(argv): ...        # 25 lines of argparse plumbing inline in performance.py
def coco_rows(...): ...          # format conversion and report assembly inline in accuracy.py

# Bad: the helper hides the SiMa API calls themselves.
return compile_everything(MODEL_DIR, arguments)

# Bad: a trivial forwarding wrapper around tools/model_utils/ adds a detour without removing mechanics.
def audit_mpk(archive):
    audit_float32_single_mla_mpk(archive, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPES[name] for name in OUTPUTS])

# Good: reuse tools/model_utils/ directly, and keep the SiMa steps visible in the script.
run_in_subprocess(compile_backbone, graph=backbone_graph, profile=profile, work=work)
run_in_subprocess(compile_decoder, graph=decoder_graph, profile=profile, work=work)
```

Sizes of one family repeat their local helpers on purpose. A fix then reaches one model at a time,
so check the siblings when you change one.

For example, the archive format is common, and YOLO26n supplies its own tensor shapes directly to
the shared float32 audit:

```python
# Bad. A YOLO26n adjustment here changes every ONNX compile fingerprint.
if model_id == "yolo26n":
    output_kernel = "pass_through"

# Good. YOLO26n supplies its expectations directly to the shared archive check.
audit_float32_single_mla_mpk(compiled, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPES[name] for name in OUTPUTS])
```

For tests, [keep each model's expectations local](../../models-write-tests/references/model-tests.md).
Test a shared contract once and exercise the real consumers when a change can break their wiring.

## Read each script alone

Do this for every stage script of the model you add or change, over the whole file. A diff shows
only the changed lines, so support code that was already inline goes unnoticed.

1. Open the script without its helpers and list its functions, classes and constants.
2. Write beside each one the SiMa step or model decision it shows a customer. Move each one that
   shows neither, such as numerical comparison loops, file or annotation parsing, row building,
   metric extraction, output pairing and frame loading. Move it to the stage's helper. Code
   behind a `calibration.py` that a benchmark imports stays there, as short as
   `model_inputs.images` makes it. Never add a file ([allowed files](#allowed-files)).
3. Split a function that mixes both. The step or decision stays, and the helper takes the script's
   decisions, such as seeds, tolerances and the split, as arguments.
4. Compare the list with the same script of a sibling model or one with the same task. For each
   function that stays here and is a helper there, move it or name the reason it differs. An older
   sibling that still holds support code inline is no reason to keep yours.

The check is done when every entry has a step or decision beside it. It also finds the opposite
fault: a SiMa step the list lacks is hidden in a helper.

## Moving a helper

1. Find every consumer, including indirect ones: `grep -rn "<name>" models tools tests`. Check FP32
   baselines and tests that import the function.
2. Move the implementation, every import, fingerprint references, author package copy rules and
   workflow path filters in the same change
   ([files that change together](../../../change-map.md#files-that-change-together)).
3. Search for the old name afterwards, and run the host import check for every model you touched.
4. Compare fingerprints before and after with compiler, sources and component receipts
   held fixed. Check a caller and an unrelated model. For shared files, count every
   affected profile by stage. A path change alone can invalidate a result. Report that
   direct impact separately from benchmarks triggered by a new compile run. Keep every
   file that can change the result in its fingerprint.
