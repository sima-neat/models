# `utils/compile_helpers.py`

This optional helper holds model-specific non-AFE mechanics behind [`compile.py`](compile.md) and
[`quantize.py`](quantize.md) beyond `tools/model_utils/` ([helpers.md](helpers.md#where-code-goes)):
custom manifest audits, multi-component sample/reference/output handoff, custom fidelity pairing,
prompt caching, and model-specific precision-hint insertion. Every Model Compiler (AFE) call stays
in `compile.py` and `quantize.py`.

## Contents

- [Interface](#interface)
- [What goes here](#what-goes-here)
- [What stays in `compile.py`](#what-stays-in-compilepy)
- [Keep direct AFE calls in the recipe](#keep-direct-afe-calls-in-the-recipe)
- [Child processes](#child-processes)
- [When to omit it](#when-to-omit-it)
- [Checks](#checks)

## Interface

| | |
|---|---|
| Caller | `compile.py`. `quantize.py` and `calibration.py` may use it when no other stage imports them |
| Import | `from utils.compile_helpers import save_outputs, save_samples` |
| May import | NumPy, ONNX, `model_utils`, `model_registry.fetch`, and the constants of `surgery.py`. Never import `afe`, `sima_utils`, or `inference.py`. Never import `calibration.py`, `PIL`, `onnxsim`, or `onnxruntime` at module top level (keep lean conversion and host venvs import-safe) |
| Takes | module-level functions, paths, NumPy arrays and names. See the fidelity exception below |
| Returns | paths, NumPy arrays and manifests |
| Reruns | every build of the model |

## What goes here

Generic compile, fidelity, and ONNX utilities live in `tools/model_utils/`
([helpers.md](helpers.md#where-code-goes)). Keep only model-specific compile support here:

| Move | Preferred name |
|---|---|
| write one component's outputs for the next | `save_samples(path, names, samples)` |
| run converted multi-component ONNX graphs as the fidelity reference (using `open_session`) | `reference_outputs(...)` |
| pair saved multi-component outputs with that reference | `fidelity_samples(work)` |
| check a non-float32 or custom multi-segment archive layout (calling `audit_single_mla_mpk` or `read_mpk_manifest`) | `audit_mpk(archive, ...)` |
| custom multi-component fidelity pairing or error aggregation | `measure_fidelity(...)` or `OutputError` |
| copy audited multi-component MPKs and runtime assets and write `compile-outputs.json` | `save_outputs(...)` |
| model-specific precision-hint insertion behind `quantize.py` (`apply_mixed_precision`) | `insert_precision_hints`, `annotated_precisions` |
| model-specific layout conversion, output shape lookup, and prompt caching | `afe_layout`, `channels_first`, `select_output`, `prompt_cache` |

## What stays in `compile.py`

- `compile_model` and one function per distinct component, in the order they run
- every AFE call: import, wrapping the calibration data, `quantize`, `execute`, `compile`
- every read of a quantized model, such as counting operations by precision
- the precision requirements, fidelity thresholds and the call that checks each archive

## Keep direct AFE calls in the recipe

Keep calls to the compiler and reads of its objects visible in the recipe. For example,
[SuperPoint](../../../../models/superpoint/scripts/compile.py) executes the model and checks
recall and similarity. Its [helper](../../../../models/superpoint/scripts/utils/compile_helpers.py)
identifies the output tensors by shape and computes both scores.

```python
# Bad, in compile_helpers.py: the reader of compile.py cannot see that the decoder executes here.
def measure_fidelity(decoder, features, reference):
    outputs = [decoder.execute(inputs={InputName(FEATURES): value}, use_jax=True) for value in features]
    return list(zip(reference, outputs, strict=True))
```

```python
# Good, in compile.py: the execution is visible. The helper only reads the saved arrays.
for heads, expected in fidelity_samples(work):
    inputs = {InputName(name): value for name, value in decoder_feed(heads).items()}
    actual = model.execute(inputs=inputs, use_jax=True)
    compared.append(
        # Copied, because the compiler may reuse an output's storage on the next execute.
        {name: (target, np.array(value)) for name, target, value in zip(OUTPUTS, expected, actual, strict=True)}
    )
```

The same holds for a precision check: count the operations in `quantize.py`'s
`require_mixed_precision`, beside the counts it accepts.

When a single-input model uses the standard comparison, call
[`measure_fidelity`](../../../../tools/model_utils/fidelity.py) directly from `compile.py`
instead of writing a local helper wrapper:

```python
# In compile.py
from model_utils.fidelity import measure_fidelity

samples = fidelity_samples(arguments.fidelity_dataset)
measure_fidelity(MODEL_DIR, source, quantized, profile_id, samples, INPUT, OUTPUTS, output_dir)
```

If the comparison needs a custom `execute()` call, leave that call in `compile.py` and keep only
sample pairing or report aggregation in `utils/compile_helpers.py`.

## Child processes

The compiler keeps memory until its process ends. A model with several large components runs each
one in its own process with `run_in_subprocess` from `model_utils.compile`, as
[D-FINE Nano](../../../../models/dfine_n/scripts/compile.py) does:

```python
from model_utils.compile import run_in_subprocess

run_in_subprocess(compile_backbone, graph=backbone_graph, profile=profile, work=work, **backbone_inputs)
run_in_subprocess(compile_decoder, graph=decoder_graph, profile=profile, work=work, parameters=parameters["decoder"])
```

- `target` is a module-level function of `compile.py`, and its arguments are paths, strings and
  plain data. The `spawn` start method pickles both.
- The compiler can stop with a `SystemExit` that carries no failure code. `run_in_subprocess` turns
  it into an error, and the parent raises on a nonzero exit code.
- A child returns nothing. It writes files into the temporary build directory, and the parent checks
  that they exist.

## When to omit it

If a benchmark or baseline imports `calibration.py`, keep its path free of compile helpers.
For example, EdgeTAM computes calibration arrays in `calibration.py` and saves them from
`compile.py` for the worker processes.

- Every compile step already fits cleanly in `compile.py` using `tools/model_utils/`
  ([helpers.md](helpers.md#where-code-goes)), with no custom manifest check, multi-component
  handoff, or precision-hint plumbing.
- The components follow one identical procedure where a short visible loop over `compile_component`
  is clearer.
- The function would only forward arguments to `model_utils.compile`, `model_utils.fidelity`,
  `quantize`, or `compile`.

## Checks

- Trace any compiler object passed to the helper. Only the shared comparison may use it.
  The interface test rejects compiler imports and `.quantize()`, `.compile()`, and `.execute()`
  calls here, but cannot catch other compiler metadata reads on a passed object.
- Read `compile_model`. The component order, data handed over, quantization and audit are visible.
- `tests/build/test_compile.py` covers a child that raises, a child that exits early with
  `SystemExit(None)`, and a missing output file.
- `tests/test_script_helpers.py` passes, and an edit changes only the compile fingerprint. The new
  compile runs then rerun their benchmarks.
