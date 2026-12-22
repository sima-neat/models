---
name: sima-benchmark-model
description: Run standalone inference and measure a compiled model's performance and accuracy on a SiMa Modalix DevKit the way the Models repository does. Use to run or structure a model's standalone inference.py, benchmark an MPK's throughput, latency, power, or energy with PyNeat, write a performance or accuracy script, read a model-report.json, or compare a result with a published model page or an earlier run.
---

# SiMa Benchmark Model

Use PyNeat at `~/pyneat/bin/python` on the DevKit. The benchmark scripts
hand measurements to `model_report`, which writes `model-report.json`.
`model_report` is the Models repository's
[`tools/model_report`](https://github.com/sima-neat/models/tree/main/tools/model_report).
The report writer runs in PyNeat's environment with the Python standard library.

This skill measures MPKs. Compiling a model belongs to the `sima-compile-model`
skill. Whisper and other speech models use their own `performance.py` and `accuracy.py`.
Performance measures the first dataset in `model.yaml`, and accuracy scores every one. Language and vision-language models run MoLE
workloads instead, which
[DevKit performance](https://github.com/sima-neat/models/blob/main/docs/benchmarking.md#llima-text-and-image-performance)
describes, and [their accuracy](references/generation-accuracy.md) is scored
with MoLE too.

Choose the path that matches the request.

- **Get predictions.** If the model provides `scripts/inference.py`, follow
  [Run inference](references/inference-script.md) with the unzipped model package and
  Python dependencies. Otherwise check the model README for entry points.
  For predictions alone, skip clock setup, datasets and reports.
- **Write a benchmark.** Import the [inference class](references/inference-script.md#measure-performance-or-accuracy).
  Prefer native Neat operations supported by the installed Core. Use
  [`Model.benchmark()`](references/performance-script.md#what-one-sample-covers) for synchronous
  latency and asynchronous throughput. For [accuracy](references/accuracy.md), score the same
  graph's predictions before display filters. For a script-only request, skip setup and measurement.
- **Reproduce a result.** Use the scripts from the measured revision. Follow
  the steps for the requested stage. For accuracy alone, go from step 1 to
  step 5. For performance alone, stop after step 4. To read a saved report,
  start at step 4 for performance or use the [accuracy report fields](references/accuracy.md#the-accuracy-script).
  To compare existing reports, go to step 6.

## Steps

1. **Prepare the DevKit.**
   - To compare with published numbers, run the platform version and the Core
     package that the Models repository's
     [`deps/manifest.json`](https://github.com/sima-neat/models/blob/main/deps/manifest.json)
     pins as `platform-version` and `neat-core.install_target`. CI installs Core
     with `sima-cli neat install --env production --type minimal core@<ref>:<tag>`,
     where `<ref>` is the target after `core@`. When the target names no tag,
     CI installs the newest published tag of that ref. Core's board installer
     also installs Sentinel, the telemetry daemon that supplies power,
     temperature, CPU, and memory readings.
   - Read the two clocks that throughput depends on. Published results use the
     MLA at 1 GHz and the CPU at 1.4 GHz:

     ```bash
     cat /sys/class/devfreq/5000000.mla/cur_freq                  # expect 1000000000
     cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq  # expect 1400000
     ```

     When a clock reads lower, set it. Setting the CPU clock requires the
     `userspace` governor. The MLA command prints `1000000000` even when the
     DevKit keeps the lower clock, so read both clocks again afterwards:

     ```bash
     echo 1000000000 | sudo tee /sys/class/devfreq/5000000.mla/userspace/set_freq
     echo 1400000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_setspeed
     ```

     If the MLA clock stays low, `cat /sys/class/devfreq/5000000.mla/max_freq`
     shows the limit the DevKit started with. Restart it with `sudo reboot` and
     read the clock again, until it prints `1000000000`.
   - From the machine that holds the build, copy the model's scripts,
     `tools/model_report`, `tools/model_inputs`, and the MPKs to the DevKit's
     NVMe drive, which keeps large files off the root filesystem. The scripts
     import both `tools` folders. Run the command from the root of a clone of
     the Models repository that holds both, which
     `ls tools/model_report tools/model_inputs` confirms. When it prints an
     error, check out the branch or release this skill came from. Copy the
     whole model folder because the benchmark scripts can import siblings
     such as `inference.py`, `calibration.py`, and helpers under
     `scripts/utils/`.

     ```bash
     tar -czf - models/<model-id> tools/model_report tools/model_inputs <build-folder> \
       | ssh <user>@<devkit-address> 'mkdir -p /media/nvme/neat-tests/<run> && tar -xzf - -C /media/nvme/neat-tests/<run>'
     ```

   - When the model has an accuracy dataset, extract it under
     `/media/nvme/datasets/<source id>` as
     [accuracy](references/accuracy.md#get-the-dataset) describes. A
     performance run needs that split too, because it picks its benchmark image there.
     For a model with an inference class, check the
     [runtime dependencies](references/inference-script.md#run-a-detector).
     Read each report's `workload` to see which input and operations it times.

   Done when `~/pyneat/bin/python -c 'import pyneat; print(pyneat.__version__)'`
   prints a version, both clocks read their target, the run folder holds the
   MPKs, the scripts, `tools/model_report` and `tools/model_inputs`, and the dataset folder holds the
   split the scripts read.

2. **Choose the performance script.** A published model's
   own `scripts/performance.py` is the script CI runs, so reuse it as it is. For
   your own model, start from [the performance script](references/performance-script.md),
   which gives the single-component and multi-component shapes and the
   benchmark input rules. Done when the script takes `--mpk`, `--output`,
   `--dataset <source id>=<directory>` when the model has an accuracy dataset,
   and `--resources` when it declares supporting files, measures one fixed
   workload, and writes its report through `model_report` with a `workload`
   line.

3. **Run it.** From the run folder, install `requirements-performance.txt`
   into `site-packages` if present, as step 5 does for accuracy. Then run

   ```bash
   set -o pipefail
   export PYTHONPATH="$PWD/tools:$PWD/site-packages${PYTHONPATH:+:$PYTHONPATH}"
   ~/pyneat/bin/python models/<model-id>/scripts/performance.py \
     --mpk <path to the MPK> \
     --dataset <source id>=/media/nvme/datasets/<source id> \
     --output results/performance 2>&1 | tee performance.log
   ```

   A multi-component model takes one `--mpk <component>=<archive>` per
   component, in `model.yaml` order. Done when the command exits with 0 and
   `results/performance/` holds `model-report.json` and Core's evidence:
   `benchmark-report.json`, or, when `model.yaml` sets
   `performance: {scope: components}`, one `<component>-benchmark-report.json`
   per component and no `benchmark-report.json`. YOLO-World S, M and L, CLIP
   ViT-B/16 and SigLIP 2 ViT-B/16 set it. Keep the log. A missing report is
   not a successful benchmark.

4. **Read the report.** [Metrics](references/metrics.md) lists every metric
   with its unit, better direction, and source. Read `metrics`, `workload`,
   `runtime.pyneat`, and each component's `mla_layer_stats` and
   `mla_stage_stats` status. A model of several components also has each
   component's `metrics` measured alone under `components`; they are not a
   breakdown of the whole model's.

   A report with `"scope": "components"` measures each component on its own
   and has no top-level `metrics`, `workload` or `telemetry`; each sits under
   `components.<component>`. Metric values carry no unit; take units from
   [Metrics](references/metrics.md). Read it per component:

   ```bash
   ~/pyneat/bin/python - results/performance/model-report.json <<'EOF'
   import json, sys
   report = json.load(open(sys.argv[1]))
   for name, entry in report["components"].items():
       print(name, entry["workload"])
       for metric, value in entry["metrics"].items():
           print(f"  {metric}: {value}")
   EOF
   ```

   Done when you have `throughput_fps`, `latency_avg_ms`, `avg_power_watts`,
   and `energy_per_inference_joules`, or for a speech recognition model
   `rtfx`, `latency_avg_ms`, and `avg_power_watts`, with their units, the
   reason for any that is absent, the PyNeat version, and the workload line.
   For a component-scope report, you have them and the workload line for each
   component, and no combined value.

5. **Measure accuracy.** Run this step when the model has a
   `scripts/accuracy.py`. [Accuracy](references/accuracy.md) gives the script's
   arguments, the report it writes, and how to write one for your own model:

   ```bash
   ~/pyneat/bin/python -m pip install --no-deps --only-binary=:all: \
     --target site-packages -r models/<model-id>/scripts/requirements-accuracy.txt
   export PYTHONPATH="$PWD/tools:$PWD/site-packages${PYTHONPATH:+:$PYTHONPATH}"
   ~/pyneat/bin/python models/<model-id>/scripts/accuracy.py \
     --mpk model=<path to the MPK> \
     --dataset <source id>=/media/nvme/datasets/<source id> \
     --output results/accuracy
   ```

   The `pip` command needs internet access on the DevKit, and a model without
   `requirements-accuracy.txt` needs no `pip` command. `accuracy.py` takes
   `--mpk model=<path>` even for one component, while a single-component
   `performance.py` takes the bare path. `--limit <images>` gives a
   quick trial on a subset. Done when `results/accuracy/model-report.json` holds
   a result for each dataset, with every metric that dataset requires, from a
   run without `--limit`, or with `--limit` set to the `samples` of the
   datasets in the model's `model.yaml` when they set it, because CI passes
   that number.

6. **Compare with a baseline.** The baseline is the published model page, the
   expected values in the model's `tests/tests.yaml`, or an earlier run of your
   own. [Comparable measurements](references/comparability.md) lists what must
   match and the fields to compare, and
   [why your own timing disagrees](references/comparability.md#when-your-own-timing-disagrees)
   explains why a hand-written loop gives a lower number. Done when each compared pair matches on MPK,
   runtime, clocks, workload, prediction settings and dataset samples, or the mismatch is named
   beside the numbers, and each result states what it measured, in the form
   `<model-id> <profile>: throughput_fps <value>, MLA 1 GHz, CPU 1.4 GHz, PyNeat <version>`,
   with `rtfx <value>` for a speech recognition model.
