# Helpers

Read this before you write or refactor a model script, move code out of a stage script, add a
shared function, or import code from another stage. This page decides where code goes. Each helper
file has its own guide: [convert](convert-helpers.md), [surgery](surgery-helpers.md),
[compile](compile-helpers.md), [accuracy](accuracy-helpers.md) and
[performance](performance-helpers.md).

A stage script exists to show customers how things are done at SiMa: upstream export, compiler
surgery, AFE quantization and compilation, Neat graph configuration, Core benchmarking, and
dataset evaluation. Pack any supporting function that does not teach that SiMa workflow into that
stage's `scripts/utils/<stage>_helpers.py` and import it, so every stage script stays short and
easy to follow in one pass.

## Contents

- [Where code goes](#where-code-goes)
- [Stage ownership](#stage-ownership)
- [Sharing across stages](#sharing-across-stages)
- [When to extract](#when-to-extract)
- [Moving a helper](#moving-a-helper)

## Where code goes

| Code | Home |
|---|---|
| model metadata (including `model.conversion_outputs`), lifecycle, CI and publication | `tools/model_registry/` |
| conversion command line and verified source | `tools/model_utils/convert.py` |
| compile mechanics: command line, component parameters, log level, `temporary_build_dir()`, `find_one_mpk(directory)`, `read_mpk_manifest`, `audit_single_mla_mpk` | `tools/model_utils/compile.py` |
| ONNX-vs-quantized comparison and `fidelity.json` | `tools/model_utils/fidelity.py` |
| dataset, frame and package inputs for the DevKit | `tools/model_inputs/` |
| measurements and report contracts | `tools/model_report/` |
| generic host versions of Neat's preprocessing and BoxDecode, for baselines only | `tools/model_report/preproc.py`, `tools/model_report/boxdecode.py` |
| ONNX Runtime sessions and reference files, for baselines only | `tools/model_report/onnx_baseline.py` |
| a baseline's sample selection, prediction steps, scoring call and model settings | the model's `baseline_accuracy.py` ([sharing host code](baseline-accuracy.md#sharing-host-code)) |
| one model's non-SiMa support mechanics for one stage (CLI parsing, file/dataset I/O, export/graph validation, MPK byte tables, runner queues, report assembly) | `models/<id>/scripts/utils/<stage>_helpers.py` |
| one model's low-level ONNX graph indexing, matching, splicing and validation behind `surgery.py` | `models/<id>/scripts/utils/surgery_helpers.py` |
| one model's own algorithm, network part or dataset format | a named module beside the scripts, such as LightStereo's `scene_flow.py` |
| a single 1-line call to an existing function | inline in the stage script (never add a forwarding wrapper) |

`utils/` holds only `__init__.py` and the five files below. A domain module such as
[`scene_flow.py`](../../../../models/lightstereo_s/scripts/scene_flow.py) or
[`keypoints.py`](../../../../models/superpoint_open/scripts/keypoints.py) stays outside it, because
its name says what it computes and it is not tied to one stage. It is a compile input, and an input
of each other stage that imports it.

MPK segment checks reuse `audit_single_mla_mpk` or `read_mpk_manifest` from `model_utils.compile`.
Pack byte-size tables, custom manifest checks, CLI parsing, file I/O and report assembly into
`scripts/utils/<stage>_helpers.py` so the stage script shows only the SiMa API calls, model
choices, sample selection and timing boundaries.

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
import chain. `utils/__init__.py` holds only its docstring. `inference.py` also imports no `model_utils`,
`model_registry` or ordinary sibling. Follow nested imports too. A compile helper
that imports `inference.py` would depend on code the compile fingerprint excludes.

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
2. **Pack non-SiMa mechanics into `scripts/utils/<stage>_helpers.py`.** This applies to simple
   single-component models as well as multi-component ones. Move CLI argument parsing, file and
   dataset parsing, `onnxsim.simplify` folding, ONNX export and opset checks, ONNX Runtime session
   and comparison plumbing, ONNX graph indexing and precision-hint insertion, child process
   lifecycle, MPK byte-size tables and manifest checks, fidelity report assembly, runner queues,
   prefetching, scoring geometry, and report formatting into the matching stage helper and import
   them. Each stage's `*-helpers.md` guide lists the exact boundary.
3. **Share in `tools/` only when every caller shares the exact contract.** Pass each model's
   values explicitly. If a shared function would need model IDs, special cases or flags to
   reproduce different recipes, keep that code in each model's local helper instead.

Never set an arbitrary line target, and never add a 1-line wrapper that only forwards identical
arguments to another function. Never move direct AFE calls, `Model.benchmark()`, `perf_counter()`
or `TelemetryMonitor`, or `subset.sample` into a helper:

```python
# Bad: boilerplate hides how SiMa runs the stage.
def validate_export(path): ...   # 35 lines of onnx.checker and TensorProto checks inline in convert.py
def parse_args(argv): ...        # 25 lines of argparse plumbing inline in performance.py
def coco_rows(...): ...          # format conversion and report assembly inline in accuracy.py

# Bad: the helper hides the SiMa API calls themselves.
return compile_everything(MODEL_DIR, arguments)

# Bad: a 1-line forwarding wrapper adds a detour without removing mechanics.
def load_graph(path):
    return onnx.load(path)

# Good: mechanics live in utils/<stage>_helpers.py, and the SiMa steps stay visible in the script.
run_in_subprocess(compile_backbone, graph=backbone_graph, profile=profile, work=work)
run_in_subprocess(compile_decoder, graph=decoder_graph, profile=profile, work=work)
```

Sizes of one family repeat their local helpers on purpose. A fix then reaches one model at a time,
so check the siblings when you change one.

For example, the archive format is common. YOLO26n owns its tensor sizes and terminal kernel.

```python
# Bad. A YOLO26n adjustment here changes every ONNX compile fingerprint.
if model_id == "yolo26n":
    output_kernel = "pass_through"

# Good. YOLO26n supplies its expectations to the shared archive check.
audit_single_mla_mpk(archive, input_bytes=INPUT_BYTES, output_bytes=OUTPUT_BYTES, output_kernel="pass_through")
```

For tests, [keep each model's expectations local](../../models-write-tests/references/model-tests.md).
Test a shared contract once and exercise the real consumers when a change can break their wiring.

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
