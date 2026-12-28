# Model tests

- [Choose a test that will run](#choose-a-test-that-will-run)
- [What to check](#what-to-check)
- [Host imports](#host-imports)
- [Standalone inference](#standalone-inference)
- [Accuracy scheduling](#accuracy-scheduling)
- [Verify](#verify)

Keep real output checks and model-specific behavior under `models/<model_id>/tests/`.
CI selects the stage file in that folder. The [layout validator](../../../../tools/model_registry/model_tests.py)
also allows small files in `fixtures/`. Keep a local fixture beside the test that uses it.

Run the model folder alone. Keep each model’s actual outputs and numerical
choices covered there. A shared parser or an identical scheduling failure
needs one representative host case. Keep a separate case when the behavior differs.

Start with the smallest real call that can expose the failure. A shared parser's
error needs one repository test. A model's choice of calibration method needs
its own test. Read the actual profile and check the resulting configuration in
one place. Avoid separate tests for each step of the same decision.

```python
# Bad. A mock that returns a canned configuration tests itself.
assert configure(params) is configure.return_value

# Bad. Asserting source text, a local variable spelling, or a default option breaks on cleanups
# without catching a broken prediction.
assert "scores = sigmoid(logits)" in inference_path.read_text()

# Good. Exercise the model's real decision with only the compiler stubbed, or run the standard CLI
# and judge its output. Leave stable interface checks to the shared repository tests.
quantize.quantization_config(params)
options = defines.QuantizationParams.call_args.kwargs
assert options["calibration_method"] is defines.SkipCalibration.return_value
```

Share only setup that makes the local test easier to read. A fixture that needs
model switches, class discovery or a settings table is usually doing too much.

## Choose a test that will run

- Host tests use `load_script("inference")` or the appropriate script name to
  isolate sibling imports. Install stand-ins before loading the script, or patch the
  name on the module that imported it. Make small inputs locally, such as an ONNX graph,
  an archive with a manifest or a temporary package. Never download a model in a test.
- A test requesting `converted`, `compiled`, `accuracy` or `performance`, even
  indirectly, runs only with that stage's output. Use `build_profile` to check
  the measured profile. Host tests parametrized by `profile_id` skip undeclared profiles.
- A skipped stage skips its **entire file**. Place host checks in an enabled
  file. Return them to their own stage when the stage runs again.
- DevKit collection has the minimal test dependencies. Use
  `pytest.importorskip("onnx")` or the equivalent inside the individual test.
  A module-level skip would hide the report checks too.

## What to check

Start with the results a customer cares about. Compare accuracy on the declared
dataset and performance on the same timed workload, using the expected values
for that profile. Check the sample count and the metric's unit and direction.
A plausible score can hide a truncated run. If the dataset fixes the split size,
check it against that known size. Two reported counts can agree and both be wrong.
A declared subset must also fit in the available population.
For full COCO detection, keep one line beside the existing score check:
`assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000`.
Use the scored population for the actual task. YOLO pose models score the
2,346 labelled images, and BlazePose the 921 of them that annotate exactly one person.
For detection, include an image with no predictions and check that the scorer still
receives its ID. Use the compiled package to measure actual accuracy.

Add a small host test when you can name a different failure it would catch.
For example, a single-image command can fail even while the benchmark works.
Avoid rebuilding the full application with mocks. Use real inputs, one call
and observable results where possible.

| Script | Stage file | Useful evidence |
|---|---|---|
| `convert.py`, `surgery.py` | `build/test_conversion.py` or `build/test_compile.py` | Open the converted graph and its companion files. Check the actual interface, reference comparison and any fragile graph cut or split. |
| `calibration.py`, `quantize.py` | `build/test_compile.py` | Call `prepare_calibration_data` without the compiler and check the arrays: samples from the right split, in order, with the expected layout and dtype. Check that `compile.py` feeds them to the right input. Check the real profile's configuration and any graph markings. Preserve the source graph. |
| `compile.py` | `build/test_compile.py` | Check the package a customer receives, including component interfaces, precision and declared fidelity. Exercise model-specific failure paths such as a missing calibration dataset. |
| `inference.py` | An enabled benchmark file | [Standalone inference](#standalone-inference). |
| `accuracy.py`, `baseline_accuracy.py` | `benchmark/test_accuracy.py` | Check measured metrics, population, scorer inputs, baseline differences and any [scheduling](#accuracy-scheduling) that can change results. |
| `performance.py` | `benchmark/test_performance.py` | Check throughput, the input actually timed and [MLA statistics](../../../../docs/benchmarking.md#mla-profiling). For an image model, one sample is one 1280x720 RGB frame through the configured Neat graph, and `workload` names the CPU work outside it. Leave the choice of kernel to review. A failed prediction must prevent timing. Serialization can reorder the saved `components` mapping, so check its IDs by name with `set(...)` and test execution order in a functional test. |

For a dynamically quantized CPU decoder, test the
[weight projections](../../../../skills/sima-compile-model/references/model-recipe.md#cpu-decoder-weights)
in the shipped graph. Fail if a projection meant for INT8 still reads a
floating-point weight. Follow constant transforms to their source so a
transpose cannot hide a missed weight. Allow attention products whose two
operands come from runtime data. For a tied embedding, exercise both the
lookup and the transposed output projection in a small fixture, as in
[Cohere's compile tests](../../../../models/cohere_transcribe_2_0_nano/tests/build/test_compile.py).

Test the shared MPK parser's malformed archives once in the
[repository tests](repository-tests.md). In a model, check its own archive.

```python
# Bad. A corrupt file with the right extension passes.
assert list((compiled / "model").glob("*_mpk.tar.gz"))

# Good. Expect one archive and check its placement and tensor sizes directly with the shared audit
# (or the model's custom audit_mpk when it declares one).
(archive,) = (compiled / "model").glob("*_mpk.tar.gz")
surgery = load_script("surgery")
audit_float32_single_mla_mpk(
    archive, {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPES[name] for name in surgery.OUTPUTS]
)
```

Check model-specific handoffs through their callers. For example, RF-DETR
must keep equal proposal scores in order. Test code under `scripts/utils/`
through the stage script that calls it.

For seeded data, test the actual draw from a small fixture. A function that
always takes the first images also returns the same names twice.

```python
# Bad. A fixed prefix passes.
assert names == calibration.calibration_names(archive, 4)

# Good. This fixture has six numbered calibration images and a known seed.
assert [int(Path(name).stem) for name in names] == [3, 5, 1, 2]
```

Use the
[stage examples](../../../../docs/adding-a-model.md#set-up-teststestsyaml) for
`measured_shortfalls` and the [test rules](../../../rules.md#tests) for
published expectations, gates and exceptions. Declare compile and each conversion, accuracy or performance stage
listed in `model.yaml`. For a missing benchmark target, keep tests enabled and list only that
profile under `pending` with the reason and issue. Its check fails until the
reviewed result replaces that entry. Explain any `run_tests: false` with a
`skip_reason` and an issue.
When revisiting a missing baseline, check the latest published `develop` report
for every active profile. A skipped test can still have a report. Match the dataset,
sample count, metric and timing scope, then replay the reports against the new
expectations. Keep the historical comparison separate from evidence on the new build.

## Host imports

Calibration preprocessing, graph constants, decoding, datasets and scoring are
imported where the compiler or PyNeat is missing: by `accuracy.py` on a DevKit
and by the baseline. Where a compiler or DevKit module is not installed,
`load_script` installs a mock for it, so a plain load proves nothing. Block the
module before loading, as D-FINE N's `test_accuracy_helpers_load_without_pyneat`
does:

```python
monkeypatch.setitem(sys.modules, "pyneat", None)
accuracy = load_script("accuracy")
```

For AFE, set **every** `afe` and `sima_utils` entry in `sys.modules` to `None`.
Blocking only `afe` still lets `from afe.apis.defines import ...` return the
mocked submodule.

## Standalone inference

The benchmarks call the class directly. Run `inference.main()` with the documented
arguments and a small input. Check the printed prediction or open the saved
result. Use a real input file when you can. Replace unavailable hardware in the
test and let the script read its input. Check that the result is complete and
belongs to that input. For example, a sorted list of scores can still assign
the winning score to the wrong prompt.

```python
# Bad. A special mode changes the example just to make a test easy.
model = Classifier(package, test_mode=True)

# Good. Use the same entry point as the customer and check the predicted class.
inference.main(["--model-package-dir", str(package), "--input", str(image)])
assert "class=7 " in capsys.readouterr().out
```

On hardware, pick a photograph from the image split, such as `val2017/*.jpg`.
The first image anywhere in an archive can be a label mask. For a composed
example check that the producer and consumer use the correct packages.

[The import checks](../../../../tests/test_inference_scripts.py) already run on
every standalone script. [The benchmark checks](../../../../tests/test_model_report.py)
run each eligible single-component image performance command on a small
dataset with PyNeat replaced. They check the precheck, package lifetime,
timed input, options and report. They run the class's real constructor on a fake
archive, so a model whose class reads package files in its constructor, such as
`yoloe_26s_seg_pf`'s `model/vocabulary.npz`, ships small stand-ins in its
`tests/fixtures/package/`, laid out as the package holds them, which the checks
copy beside the archive. Avoid building another fake model for the same
sequence. Test real predictions, CLI execution, runtime-footgun guards (HWC
`uint8` input, capacity limits, `np.isfinite` outputs, cleanup on error) and
queued-vs-sync parity rather than asserting removed defensive trivia (mixed-build
prefixes, `.zip` hints, `bool` checks, or `writeable=False`). Keep local tests
for the actual saved outputs and any distinct risk, such as RF-DETR timing two
stages concurrently.

## Accuracy scheduling

When scheduling could change a score, use one uneven batch with input-dependent
predictions. Compare the IDs and results with synchronous `infer()`. A dropped
sample, a stale prediction or a stalled pipeline that still reports a rate is
worth catching. For a tiled evaluation, such as DOTA's, give each window different
content. Identical windows cannot reveal a wrong offset or a swapped result.
See the [scheduling contract](../../models-write-scripts/references/accuracy.md#scheduling).

## Verify

Run `python -m pytest models/<model_id>/tests` with the applicable family tests under `tests/` and
`model-registry validate models/<model_id>`. When moving tests, compare the cases
and skips collected per model before and after the move. Test edits leave stage
fingerprints unchanged, so replay affected saved outputs separately.

```bash
REGISTRY_PYTHON="$(command -v python)" scripts/run_model_tests.sh accuracy "$model_dir" "$report" "$profile"
```

Use the same form for performance. Conversion takes the first conversion
output and compile takes the build directory. Check the pytest count. An enabled
stage must exercise its output. A host test in the same file cannot substitute
for that check. Try one bad output and confirm the test fails for the right reason.
