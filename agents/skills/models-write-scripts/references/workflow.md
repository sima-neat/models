# How an ONNX model's scripts fit together

Read this before you add, move or split a function between scripts. It shows which script owns
each step, what crosses each boundary, and which stages a file reruns. The per-script guides own
the detail. This page covers models whose `compilation.format` is `onnx`. For LLiMa deployment folders, follow
[LLiMa builds](../../../references/llima-builds.md) instead.

## Contents

- [The workflow](#the-workflow)
- [Names CI checks](#names-ci-checks)
- [What engineering review decides](#what-engineering-review-decides)
- [Boundaries that decide reruns](#boundaries-that-decide-reruns)
- [Host imports stay compiler-free](#host-imports-stay-compiler-free)
- [Customer walkthrough](#customer-walkthrough)

## The workflow

```text
model.yaml + verified source
  → convert.py → optional surgery.prepare_model → unmarked ONNX and assets
                                                  ↓
pinned ONNX without conversion (ResNet-50) → compile.py, one profile
  → optional quantize.apply_mixed_precision on a copy
  → AFE load
  → calibration.prepare_calibration_data when calibration_samples is declared
  → AFE quantize with quantize.quantization_config
  → check precision when applicable → compile → audit MPKs
  → package MPKs and runtime assets
  → inference.py class: customer input → Neat preprocessing where supported → model
      → Neat BoxDecode where supported → required CPU work → final prediction
      ├─ standalone CLI returns one prediction
      ├─ accuracy.py scores those predictions
      └─ performance.py times those same steps

host: baseline_accuracy.py scores the original FP32 model through host
      stand-ins for Neat's steps and accuracy.py's scoring
```

Read it as one chain: verified source → convert (+ surgery) → compile (+ calibration and
quantization) → standalone inference → accuracy and performance. The baseline sits beside
the chain on a host. Reuse the same defaults and scoring steps where possible. Before attributing
a score gap to quantization, compare the sample IDs, preprocessing, decoding and scoring. Document
any differences, such as a host resize that interpolates logits before choosing a class.

| Script | Owns | Guide |
|---|---|---|
| `convert.py` | loading the verified source, export, export checks, comparison with the upstream model, writing `conversion.outputs` | [convert.md](convert.md) |
| `surgery.py` | every structural graph change and the component interface constants | [surgery.md](surgery.md) |
| `calibration.py` | calibration and fidelity sample selection, host preprocessing, host steps between components | [calibration.md](calibration.md) |
| `quantize.py` | the quantization configuration per precision and profile-specific precision marks | [quantize.md](quantize.md) |
| `compile.py` | the AFE workflow for one build profile, precision and fidelity checks, the MPK audit | [compile.md](compile.md) |
| `inference.py` | the configured model and one prediction | [inference.md](inference.md) |
| `accuracy.py` | the scored protocol | [accuracy.md](accuracy.md) |
| `performance.py` | timing the whole prediction | [performance.md](performance.md) |

Shared and local helpers follow [helpers.md](helpers.md). Each file puts its entry function first, then `main()`, then helpers ([every script](../../../coding-style.md#every-script)).

## Names CI checks

The [shared interface test](../../../../tests/test_script_interfaces.py) checks names on existing
ONNX scripts. The [inference checks](../../../../tests/test_inference_scripts.py) exercise the
constructor, context manager, `infer` interface and CLI help. Review decides which operations a
model needs.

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
  same settings and describe the actual timed work.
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

Accuracy, the baseline and host tests import constants and preprocessing from `surgery.py`
and `calibration.py`, as
[`detr_resnet_50`'s baseline](../../../../models/detr_resnet_50/scripts/baseline_accuracy.py)
imports `calibration` and `surgery`. Those modules, and `quantize.py`, load without AFE, PyNeat or the
exporter:

- Import `afe.*`, `sima_utils.*`, `torch` and exporter packages inside the function that needs
  them.
- Module-level imports stay to what the repository's development environment installs, such as
  NumPy, ONNX, OpenCV and Pillow.
- Install the checkout from the repository root with `python -m pip install -e '.[dev]'`, then
  run `python -c "import calibration, surgery, quantize"` from the model's `scripts/` directory,
  removing any module the model omits. A `ModuleNotFoundError` for `afe`, `sima_utils`, `pyneat` or `torch` means
  that import belongs inside the function that needs it.

## Customer walkthrough

From the repository root, with a fresh output directory. Conversion runs in the environment
`scripts/run_model_conversion.sh` builds. Compilation runs in an activated Model Compiler
environment. The first time you use this checkout there, run
`python -m pip install --no-deps -e .`, then
`python -c "import model_utils; print(model_utils.__file__)"`, which prints a path under this
checkout's `tools/`. The compile command then needs no `PYTHONPATH`. `--no-deps` preserves the
compiler's packages and skips `boto3`, which only registry publication uses. The install shares
the name `sima-neat-model-registry` with the author package `sima-cli` installs there, so it
replaces that package, and a later `sima-cli` reinstall replaces it; repeat the check after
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
