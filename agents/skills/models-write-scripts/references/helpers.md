# Helpers

Read this before you move code out of a model's script, add a shared function, or import code from
another stage. A helper earns its place when it owns real work that would otherwise hide the
recipe. The decisions a reader needs to see, such as the export, the quantization settings, the
calibration samples, the prediction and the timed loop, stay in the stage script.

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
| one model's support code that one stage uses | `models/<id>/scripts/utils/<stage>_helpers.py` |
| a few lines of support code | inline in the stage script |

MPK acceptance criteria, sample selection and timing boundaries stay in the model even when the
mechanics around them are shared: a model passes its own interface and output kernel to
`audit_single_mla_mpk`, or checks another layout itself with `read_mpk_manifest`
([compile.md](compile.md#audit-the-mpk)).

## Stage ownership

Each local helper file belongs to one stage, and only that stage's scripts reach it, directly or
through what they import. [`tests/test_script_helpers.py`](../../../../tests/test_script_helpers.py)
enforces this table. It lists direct fingerprint effects; a new converted artifact can also change
a build, and a new compile run changes its benchmarks' identity.

| Helper | Reached by | Direct effect |
|---|---|---|
| `utils/convert_helpers.py` | `convert.py` | conversion |
| `utils/compile_helpers.py` | `compile.py`, `quantize.py`, `calibration.py` | compile |
| `utils/accuracy_helpers.py` | `accuracy.py`, `baseline_accuracy.py` | accuracy |
| `utils/performance_helpers.py` | `performance.py` | performance |
| none | `surgery.py`, because `compile.py` may import it; `inference.py` ([inference.md](inference.md)) | |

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
# Bad, in accuracy.py: a compile helper may import AFE, so accuracy fails on a host,
# and an edit meant for compilation silently changes what accuracy scores.
from utils.compile_helpers import decode_image
```

```python
# Good: import the owner, as YOLO26n's accuracy.py does.
from calibration import decode_image
```

Move a function into `utils/` only when exactly one stage uses it.

## When to extract

Ask **who would want the next change?** Matching lines alone are a weak reason to share.

1. **One model.** Keep a decision in its script, even when today's sizes agree.
   The reader should see which inputs, precision, thresholds and outputs this model uses.
   Keep `inference.py` usable on its own. Benchmarks can import it.
2. **One stage of a complex model.** Keep short functions in the same file. Move
   supporting work to a local helper when it hides the steps a customer follows.
   [RF-DETR Nano](../../../../models/rf_detr_nano/scripts/utils/compile_helpers.py)
   isolates child processes for its components. Its compile script still shows their order.
3. **Several models with the same contract.** Share the operation when a fix should
   reach every caller together and the call stays simple. Pass each model's values
   explicitly. If the function needs a list of model IDs, special cases or flags to
   reproduce different recipes, leave those differences in the models.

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
