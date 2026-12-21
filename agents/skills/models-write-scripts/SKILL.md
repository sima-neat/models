---
name: models-write-scripts
description: Writes, fixes or refactors the Python under models/<model_id>/scripts/ in sima-neat/models, from convert.py, surgery.py, calibration.py, quantize.py and compile.py to inference.py, accuracy.py, performance.py, baseline_accuracy.py and their helpers. Use for a focused script change or the script step of a model contribution. Excludes tests (models-write-tests), the rest of a contribution (models-add-model) and reviewing a diff (models-review-pr).
---

# Write or change a model script

Start with the model README and an active profile in `model.yaml`. Follow the examples
as a customer would. Each command should use the files the previous step actually wrote.
Check the [README](../../references/writing-model-readmes.md) again after the change.

## Before editing

1. Read [`coding-style.md`](../../coding-style.md) through
   [Every script](../../coding-style.md#every-script). It applies to every file below.
2. For an ONNX model, read [workflow.md](references/workflow.md) to see which script owns each
   step and which stages a file reruns. Before editing a script or moving code, read
   [helpers.md](references/helpers.md#when-to-extract). Keep each stage script focused on how
   things are done at SiMa (upstream export, compiler surgery, AFE quantization and compilation,
   Neat graph setup, Core benchmarking, and evaluation scoring). Pack mechanics that do not teach
   that flow into the stage's `scripts/utils/<stage>_helpers.py` and import them. Only
   `compile.py` and `quantize.py` use the Model Compiler (AFE). Check which stages and models a
   future edit would affect.
3. Read the guide for each script you will touch:

   | Script | Guide |
   |---|---|
   | `convert.py` | [convert.md](references/convert.md) |
   | `surgery.py` | [surgery.md](references/surgery.md) |
   | `calibration.py` | [calibration.md](references/calibration.md) |
   | `quantize.py` | [quantize.md](references/quantize.md) |
   | `compile.py` | [compile.md](references/compile.md) |
   | `compile.sh` | [LLiMa builds](../../references/llima-builds.md) |
   | `inference.py` | [inference.md](references/inference.md) |
   | `accuracy.py` | [accuracy.md](references/accuracy.md) |
   | `performance.py` | [performance.md](references/performance.md) |
   | `baseline_accuracy.py` | [baseline-accuracy.md](references/baseline-accuracy.md) |
   | `utils/convert_helpers.py` | [convert-helpers.md](references/convert-helpers.md) |
   | `utils/surgery_helpers.py` | [surgery-helpers.md](references/surgery-helpers.md) |
   | `utils/compile_helpers.py` | [compile-helpers.md](references/compile-helpers.md) |
   | `utils/accuracy_helpers.py` | [accuracy-helpers.md](references/accuracy-helpers.md) |
   | `utils/performance_helpers.py` | [performance-helpers.md](references/performance-helpers.md) |

4. Open a reference model for the operation you are writing. For a step none covers, look in a
   model of the same family, then one with the same task, and check that its inputs and outputs
   match before reusing its approach.
   - [YOLO26n](../../../models/yolo26n/scripts): one component with Neat's `YoloV26` box decoder.
   - [D-FINE Nano](../../../models/dfine_n/scripts): two components, named graph rewrites and all
     five stage helpers.
   - [RF-DETR Nano](../../../models/rf_detr_nano/scripts): the detector CLI, two components with
     a CPU step between them, and end-to-end timing that overlaps them.
   - [YOLO26n-obb](../../../models/yolo26n_obb/scripts/performance.py): one 720p frame through Neat's
     letterbox and oriented box decoder, measured by Core.
   - [YOLO-World S](../../../models/yolo_world_s/scripts): a caller-held prepared input.
   - [SegFormer B0](../../../models/segformer_b0_ade_512/scripts): a native class map,
     incremental scoring, and BF16 regions marked for one profile and checked after quantization.
   - [Nemotron 80 ms](../../../models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts): state that
     lasts one recording, and a conversion that rewrites in PyTorch.
   - [ViT-B/16](../../../models/vit_b_16/scripts/convert.py): a conversion of a pinned official
     ONNX.
   - [ResNet-50](../../../models/resnet_50/scripts/compile.py): a pinned ONNX with no conversion,
     numerical fidelity and a save/reload before compiling.
   When adapting a sibling, follow [Shape of the file](references/inference.md#shape-of-the-file)
   for attribution and variant checks. Verify the transform against that model's own reference.
5. List the callers that must keep working: the [change map rows](../../change-map.md#files-that-change-together),
   the [consumers of `inference.py`](../../change-map.md#check-every-consumer-of-a-models-inference),
   and any `baseline_accuracy.py` or test that imports the function. Check which stages the
   edit reruns ([stages and fingerprints](../../rules.md#stages-and-fingerprints)).
6. Before changing tests, follow [`models-write-tests`](../models-write-tests/SKILL.md).
   Open [Model tests](../models-write-tests/references/model-tests.md) even when copying
   a sibling's tests. Check which tests run on the host and which need a saved report.
   For a bug fix, first write a test that fails for the reported reason.

## Implement

1. Check the [Core version and graph](references/inference.md#check-the-graph) first.
   Prefer native Neat kernels. Check the cost and accuracy of any CPU replacement.
   Define the graph and prediction defaults in
   `inference.py`. Trace a real input through the CLI and both benchmarks. For stateful models,
   also check the next input and a reset. For two models, see [Composing models](references/inference.md#composing-models).
   - **Accuracy** can [prefetch and queue](references/accuracy.md#scheduling) independent samples.
     Compare their predictions with synchronous `infer()` on the same inputs.
   - **Performance** passes the configured graph to `model.benchmark()` for synchronous latency
     and asynchronous throughput. Check [which calls to measure](references/performance.md#what-to-time).
   - **Host baseline** keeps the evaluation steps and model choices in `baseline_accuracy.py`.
     [Share the math and ONNX utilities](references/baseline-accuracy.md#sharing-host-code).
2. Keep `main()` short and last. Use the [standard step names](references/workflow.md#standard-step-names)
   for the steps the model has. Keep every stage script concise by packing CLI parsing, file and
   dataset I/O, ONNX validation and indexing plumbing, subprocess or thread management, MPK byte
   tables, format conversion, and report assembly into `scripts/utils/<stage>_helpers.py`. Skip
   1-line wrappers that only forward identical arguments.
3. Keep each decision in the script that owns it ([workflow.md](references/workflow.md)):
   precision marks, Q/DQ range overrides, and post-quantization precision verification
   (`require_mixed_precision`) in `quantize.py`, never in `surgery.py` or `compile.py`, sample
   choice in `calibration.py`, and wrapping, quantizing, executing and compiling with AFE in
   `compile.py`. `calibration.py` returns plain arrays. It, `surgery.py` and every helper contain
   no compiler import. `quantize.py` imports AFE only inside functions (`quantization_config`,
   `require_mixed_precision`).
4. When a helper moves, update every caller in the same change, including baselines,
   siblings and tests, and search for the old name afterwards. Import a helper only from its own
   stage ([stage ownership](references/helpers.md#stage-ownership)).

## Verify

1. Run [both Ruff checks](../../../docs/local-development.md#check-python-formatting)
   and `python -m pytest` on the model's tests. Run
   `tests/test_inference_scripts.py` for an `inference.py` change. After a change to
   `calibration.py`, `surgery.py` or `quantize.py`, import it on a host without AFE
   ([host imports](references/workflow.md#host-imports-stay-compiler-free)).
2. **Check coding style even when Ruff passes.** Work through the applicable sections
   of [Coding style](../../coding-style.md) for each changed script. Read the module
   and each changed function in full. Trace one input through validation, processing
   and the result. Check the script against its guide's **Checks**. After any edits,
   reread the function and rerun the affected checks.
3. When inputs, outputs, commands or measurements change, check the
   [public guides with models-update-docs](../models-update-docs/SKILL.md) and the shipped
   [`sima-benchmark-model`](../../../skills/sima-benchmark-model/SKILL.md) references.
4. Report what changed, which stages it reruns, and what ran where. Name missing SDK or DevKit
   evidence as `not verified`. A change to what a model predicts or how it is timed needs the
   [measurement before adoption](../../rules.md#benchmark). For an accuracy scheduling change,
   report per build the stage wall time before and after and whether predictions matched.
