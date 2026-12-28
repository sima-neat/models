# Comparable measurements

Two measurements compare only when everything that decides the result is the
same. The Models repository's published results fix each of these:

| Must match | Why | Where to check |
| --- | --- | --- |
| The MPK | Published results differ between build profiles. An INT8 build calibrated on other images is a different model. | the archive name, and its build profile |
| The runtime | The DevKit runs the platform version and Core package that `deps/manifest.json` pins. Component reports must share one runtime. | `runtime.pyneat` and `runtime.build` in the report |
| The DevKit variant | Two boards at the same clock speed can have different throughput. | Compare `cat /proc/device-tree/model` and the memory size with the reference board. |
| The MLA and CPU clocks | Throughput and power depend on both clocks, because the CPU feeds the MLA and runs postprocessing. Model outputs do not depend on them. | the two clock reads before the run, MLA 1 GHz and CPU 1.4 GHz |
| The workload | Preprocessing, the frame, decoding, and the steps after `Not timed` decide what one sample costs. An older oriented detection report can count two windows and their merge as one frame. A current one runs the whole frame once. | the report's `workload` line |
| For a `YoloV26Seg` segmenter, the score threshold and the frame | BoxDecode `YoloV26Seg` restores each kept detection's mask on the CPU (other decode types were not measured), and that time grows with the summed area of their mask crops, so a low threshold that keeps large boxes of low score can leave the CPU, not the MLA, setting the throughput. Over 24 runs of YOLOE-26n-seg on a DevKit, `YoloV26Seg` took about 1.91 ms plus 0.035 ms per 1000 cells of the 160×160 mask grid. At score 0.001 its `w16a16_w8a8_mixed` build kept 144,000 cells on the benchmark frame and ran 188.6 images/s, below the `w16a16` build's 225, although its MLA stage took 2.52 ms against 4.54 ms. At 0.01 it ran 415. | the score threshold and frame in `workload`, and the MLA stage time against `1000 / throughput_fps` |
| The timing method | Core measures throughput with several inputs in flight. Some older reports ran one prediction at a time and included its CPU work, so their rates are lower. | `One prediction at a time, without overlap` in the report's `workload` marks such an older report. Measure the build again with the current script instead of comparing it with a Core result. |
| The measurement settings | They size the latency pass and the throughput window. | Check the sample count and minimum duration in `performance.py`. |
| The scope | A whole-model report, a component measured alone, and an independent component measure different things. | a per-component report sets `scope: components` and holds `metrics` under each component. A whole-model report has no `scope` field and holds the whole model's `metrics` at its top level; with several components it also holds each component's `metrics` measured alone under `components`, using the same graph without the CPU work between components. Check each component's `workload` for the input it uses. Compare a component's numbers only with another component measured alone. |
| The telemetry source | An older Sentinel reports no DSP memory. | the presence of `ev74_memory_avg_mib` |
| For accuracy, the prediction pipeline | Native decoding can select different classes from a Python decoder even at the same detection limit. A mask's extent decides small objects: Ultralytics crops a mask to the pixel columns c with x1 <= c < x2 of its box, and rows alike. Boxes rounded to the nearest pixel shift a 36×14 pixel box by a column at each side, a mask IoU of 0.884 against Ultralytics' instead of 0.991 when rounded up. | Compare preprocessing, ranking, thresholds and box rounding in `accuracy.py` and any `inference.py` it imports at the measured revisions. |
| For accuracy, the dataset and its samples | A full split and a seeded subset can score differently. Match the dataset, split and selected samples. | each dataset's `split`, `evaluated_samples`, and `available_samples` |
| For a speculative decoding benchmark, the prompts | Generation speed depends on the prompts. A model page that shows "50 of 1,319" measured a seeded random subset, and the baseline measured the same prompts. | each dataset workload's `measured_samples`, `available_samples`, `selection`, and `seed` |

BoxDecode (Neat Core 0.6.2) suppresses overlapping boxes within each class only, and its
`ModelOptions` have no class-agnostic NMS option. A model whose upstream predict suppresses across
classes keeps more overlapping boxes of different classes on the DevKit. YOLOE's predict, for
example, applies class-agnostic NMS at IoU 0.5. State the difference in the model's README, as
YOLOE-26's does, and do not read it as quantization loss.

Results measured before the scripts took a dataset image used Core's synthetic
inputs without image preprocessing, and YOLO26 then decoded up to 100
detections at any score. Do not compare those results with current ones. Older
reports also counted MLA memory differently, including buffers the DSP hands to
the MLA.

## When your own timing disagrees

Core's benchmark runs warm-up inferences before each pass. Its latency pass
pushes one input and waits for that result before it pushes the next. Its
throughput pass pushes inputs on one thread while another thread pulls results,
so several inferences are in flight at once. `throughput_fps` can therefore be well above
`1000 / latency_avg_ms`.

```python
# Bad: compares a serial loop with the published throughput and reports a regression.
fps = len(latencies) / sum(latencies)

# Good: run the model's performance.py, and compare latency with latency and throughput with throughput.
```

A loop over `infer()` waits for each result, and also pays for the CPU steps the `workload`
names after `Not timed`. A loop that builds a new input for every inference, or feeds a model-sized tensor
in place of the 720p frame, also measures different CPU work. Compare the
model's performance script with the page, and report your own loop's number
apart from it, named for what it measured.

## Compare with a published model page

Open the model's page in the [Model Browser](https://developer.sima.ai/models/)
and select the build profile's tab. Compare these fields:

| Report | Field in `model-report.json` | Label on the model page |
| --- | --- | --- |
| performance | `metrics.throughput_fps` | Pipeline throughput |
| performance | `metrics.latency_avg_ms` | Pipeline latency |
| accuracy | `datasets["<source id>"].metrics.<metric>` | the metric's label, such as mAP 50–95 for `coco_map`, shown as a percentage |

The Accuracy table has a row for each dataset and a column for each of the first four
metrics. A number in brackets after a score, such as **(−1.34)**, is the score's
difference from the measured baseline that the line under the table names. The
page never compares with a score the model's authors published. It is not part of the score, so compare your result with the score before it.

The page's SoC power tile adds up separate power readings and a fixed 0.5 W
estimate, and matches no single field of the report, so compare throughput, latency, and accuracy.
The Inferences/Watt tile divides `throughput_fps` by that SoC power, so it is not the inverse of
`energy_per_inference_joules`, which uses SoM power ([performance metrics](metrics.md#performance-metrics)).

The **DevKit** card under Performance Details shows the MLA clock, the CPU clock,
and the SoM memory the published result ran with. Read the memory of your own
SoM with `cat /proc/device-tree/model`, which prints a name such as
`SiMa.ai Modalix SoM 16Gig Board`. Linux reports less in `MemTotal`: about
14 GB on that SoM.

## Compare with the expected values

Each published model's `tests/tests.yaml` in the Models repository holds the
expected values of each build profile, taken from the latest published results
and rounded to 4 decimal places for accuracy and 1 for throughput, or for the
`rtfx` a speech recognition model expects in its place. Check which pipeline
produced those values. For example, a YOLO26n score from ranking location-class
pairs in Python can differ from a score with native `YoloV26` decoding.

To reproduce an older score, use the original scripts, runtime, model package
and dataset. Record the image decoder and its version for each run. Even with
the same detection limits, a change in image decoding or resizing can change
the predictions.

When several steps change together, report the difference between the complete
pipelines. Isolate a step in a separate run before attributing a change to it.
For detection, compare precision and recall by object size as well as overall
mAP. A small change in mAP can hide a larger loss on small objects.

Check `tests/tests.yaml` for `run_tests` and `pending`. A disabled stage gives
a `skip_reason`, and a profile under `pending` fails its check until comparable
DevKit measurements are recorded under `expected`.
For a stage with tests enabled, compare each result with the right number.

- **DevKit regression.** Each accuracy metric can get up to 5% worse than
  that build's expected value. Throughput and `rtfx` can fall by up to 10%.
- **Reference accuracy.** The first metric in the reference that
  the build expects can get up to 8% worse. For ONNX, the only reference is the
  measured FP32 baseline on that dataset, and CI also flags a quantized score
  more than 2% better than the FP32 baseline (noting smaller gains up to 2%) so
  baseline or preprocessing mismatches are caught before release. Other formats
  can fall back to a published score for the evaluated split. The check skips
  entries with `accuracy_gate: false`. The model page shows only measured
  baselines.

For lower-is-better metrics such as depth error, a rise is a regression.
A model's performance test can check more,
such as MLA stats with status `ok` and a 1280x720 benchmark frame, so read its
`tests/benchmark/test_performance.py`.
