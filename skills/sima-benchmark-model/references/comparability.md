# Comparable measurements

Two measurements compare only when everything that decides the result is the
same. The Models repository's published results fix each of these:

| Must match | Why | Where to check |
| --- | --- | --- |
| The MPK | Published results differ between build profiles. An INT8 build calibrated on other images is a different model. | the archive name, and its build profile |
| The runtime | The DevKit runs the platform version and Core package that `deps/manifest.json` pins. Component reports must share one runtime. | `runtime.pyneat` and `runtime.build` in the report |
| The MLA and CPU clocks | Throughput and power depend on both clocks, because the CPU feeds the MLA and runs postprocessing. Model outputs do not depend on them. | the two clock reads before the run, MLA 1 GHz and CPU 1.4 GHz |
| The workload | Preprocessing, the frame, and decoder settings are part of the measurement. | the report's `workload` line |
| The measurement settings | They size the latency pass and the throughput window. | `num_samples` 1000 and `min_duration_ms` 60000 in the script |
| The scope | A whole-model report and a per-component report measure different things. | a per-component report sets `scope: components` and holds `metrics` under each component. A whole-model report has no `scope` field and holds `metrics` at its top level. |
| The telemetry source | An older Sentinel reports no EV74 memory. | the presence of `ev74_memory_avg_mib` |
| For accuracy, the dataset and its samples | A `--limit` run scores a subset. A score compares with a reference only for the same dataset `id`. | each dataset's `split`, `evaluated_samples`, and `available_samples` |
| For a speculative decoding benchmark, the prompts | Generation speed depends on the prompts. A model page that shows "50 of 1,319" measured a seeded random subset, and the baseline measured the same prompts. | each dataset workload's `measured_samples`, `available_samples`, `selection`, and `seed` |

Results measured before the scripts took a dataset image used Core's synthetic
inputs without image preprocessing, and YOLO26 then decoded up to 100
detections at any score. Do not compare those results with current ones. Older
reports also counted MLA memory differently, including buffers EV74 hands to
the MLA.

## When your own timing disagrees

In Core v0.6.2, the benchmark runs 100 warm-up inferences before each pass. Its latency pass
pushes one input and waits for that result before it pushes the next. Its
throughput pass pushes inputs on one thread while another thread pulls results,
so several inferences are in flight at once. A loop that runs one input at a
time therefore measures about `1000 / latency_avg_ms`, not `throughput_fps`. A
loop that builds a new input for every inference, or feeds a model-sized tensor
in place of the 720p frame, also measures different CPU work. Compare the
model's performance script with the page, and report your own loop's number
apart from it, named for what it measured.

## Compare with a published model page

Open the model's page in the [Model Browser](https://developer.sima.ai/models/)
and select the build profile's tab. Compare these fields:

| Report | Field in `model-report.json` | Label on the model page |
| --- | --- | --- |
| performance | `metrics.throughput_fps` | Throughput |
| performance | `metrics.latency_avg_ms` | Average latency |
| performance | the sum of `components.<component>.mla_stage_stats.stages[].mla_only_latency_us`, divided by 1000 | MLA-only latency, in ms |
| accuracy | `datasets["<source id>"].metrics.<metric>` | the metric's label, such as mAP 50–95 for `coco_map`, shown as a percentage |

Throughput and average latency are end to end: they cover the whole execution
graph, from input to result. The MLA-only latency covers only the compiled
model's runs on the MLA, so compare it with MLA-RT's `api.lat`, as
[MLA profiling](performance-script.md#mla-profiling) describes. The page's
MLA-only throughput (synchronous) is the batch in the execution plan divided by
that latency: the inferences per second when the MLA runs one synchronous run
after another. Throughput keeps several inputs in flight, so it can be higher.
A page whose report has no MLA-only latency shows SoC power in that tile. SoC power adds up
separate power readings and matches no single field of the report, so compare
throughput, latency, and accuracy.

The **DevKit** card under Performance Details shows the MLA clock, the CPU clock,
and the SoM memory the published result ran with. Read the memory of your own
SoM with `cat /proc/device-tree/model`, which prints a name such as
`SiMa.ai Modalix SoM 16Gig Board`. Linux reports less in `MemTotal`: about
14 GB on that SoM.

## Compare with the expected values

Each published model's `tests/tests.yaml` in the Models repository holds the
expected values of each build profile, taken from the latest published results
and rounded to 4 decimal places for accuracy and 1 for throughput. YOLO26n
expects `coco_map: 0.3808` for `w8a8` on `coco-2017-val`.

CI tests a stage's values only when its entry in `tests.yaml` leaves
`run_tests` at `true`. An entry with `run_tests: false` gives a `skip_reason`
instead. The Models tests fail an accuracy score more than 5% below its expected
value, and a throughput more than 10% below. They also fail an accuracy score
more than 8% below the model's reference score for that dataset: its FP32
baseline, else the score its authors published for the same split. A metric
whose better direction is lower may rise by that much instead. Every model
shares these limits. The reference check uses the first metric of that
reference that `tests.yaml` expects. A model's performance test can check more,
such as MLA stats with status `ok` and a 1280x720 benchmark frame, so read its
`tests/benchmark/test_performance.py`.
