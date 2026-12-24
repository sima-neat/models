# Metrics

[`metrics.json`](https://github.com/sima-neat/models/blob/main/tools/model_report/metrics.json)
in `tools/model_report` is the one metric vocabulary. Each row gives a metric's
label, unit, better direction, and the Core report field or telemetry statistic
it comes from. A report's `metrics` hold one number per measured metric, under
these names.

## Performance metrics

Every Core performance report must hold the four required metrics. A speech
recognition report must hold `rtfx`, `latency_avg_ms`, and `avg_power_watts`
instead ([speech recognition metrics](#speech-recognition-metrics)). A missing
required metric fails the stage in CI.

| Metric | Label | Unit | Better | Comes from |
| --- | --- | --- | --- | --- |
| `latency_avg_ms` (required) | Pipeline latency | ms | lower | Core `latency_ms` |
| `latency_p50_ms` | Pipeline latency p50 | ms | lower | Core `latency_p50_ms` |
| `latency_p95_ms` | Pipeline latency p95 | ms | lower | Core `latency_p95_ms` |
| `latency_p99_ms` | Pipeline latency p99 | ms | lower | Core `latency_p99_ms` |
| `throughput_fps` (required) | Pipeline throughput | inferences/s | higher | Core `fps` |
| `avg_power_watts` (required) | SoM power | W | lower | mean of telemetry `power_som_watts` |
| `energy_per_inference_joules` (required) | Energy / inference | J/inference | lower | `avg_power_watts / throughput_fps` |
| `peak_power_watts` | Peak SoM power | W | lower | maximum of `power_som_watts` |
| `avg_mla_power_watts`, `peak_mla_power_watts` | MLA power | W | lower | mean and maximum of `power_mla_watts` |
| `avg_die_temperature_c`, `peak_die_temperature_c` | SoC temperature | °C | lower | the hottest on-die sensor at each sample |
| `avg_board_temperature_c`, `peak_board_temperature_c` | SoM temperature | °C | lower | the hotter of the top-side and bottom-side board sensors |
| `avg_cpu_usage_pct`, `peak_cpu_usage_pct` | CPU usage, all cores | % | lower | CPU usage averaged over all cores |
| `avg_cpu_core_usage_pct`, `peak_cpu_core_usage_pct` | CPU usage, busiest core | % | lower | the highest per-core average and the highest per-core peak, which can be different cores |
| `mla_memory_avg_mib`, `mla_memory_peak_mib` | MLA memory | MiB | lower | buffers from the MLA memory pool, plus shared buffers only the MLA uses |
| `ev74_memory_avg_mib`, `ev74_memory_peak_mib` | DSP memory | MiB | lower | buffers the DSP holds, such as the frames it preprocesses for the MLA |
| `avg_linux_memory_mib`, `peak_linux_memory_mib` | Board Linux memory used | MiB | neutral | Linux `MemTotal - MemAvailable` for the whole board |

How the numbers are filled:

- Core reports mean latency and its p50, p95, and p99, throughput in logical
  inferences per second, and average SoM power.
- Throughput counts every inference in a batch, so `model_report` derives
  energy per inference by dividing average power by throughput alone. The model
  page shows it in mJ/inference.
- The telemetry metrics come from Sentinel, each over the throughput pass. A
  telemetry field with one entry per core or sensor reports its busiest entry.
- Core writes 0 for a headline value it did not measure, and Sentinel gives 0
  samples for a reading it did not take. Those metrics are absent from the
  report. A report without `avg_power_watts` means Sentinel gave no power
  readings.
- MLA and DSP memory add up to the model's accelerator memory, because
  Sentinel gives each buffer one owner. Linux memory covers every process on the
  board, so it is board context, not the model's memory.
- DSP memory needs a Sentinel that reports `ev74_mem_allocated_mb`. With an
  older daemon the report has no DSP memory.
- Sentinel and the report's keys name the DSP `ev74`, as in
  `ev74_mem_allocated_mb` and `ev74_memory_avg_mib`. Core's execution plan
  writes the DSP as `EV74` and the CPU as `A65` in each step's `runs_on`.
- Individual temperature sensors and CPU cores are not metrics. They stay in
  the report's `telemetry`.

## Speech recognition metrics

A speech recognition model's performance report holds these metrics in place
of `throughput_fps` and `energy_per_inference_joules`:

| Metric | Label | Unit | Better | Comes from |
| --- | --- | --- | --- | --- |
| `rtfx` (required) | RTFx | × | higher | seconds of audio transcribed per second, end to end, run as fast as the DevKit allows |
| `feature_latency_ms` | Feature latency | ms | lower | mean time of one step's audio features on the CPU |
| `encoder_latency_ms` | Encoder latency | ms | lower | mean time of one step's encoder call with its tensors |
| `decoder_latency_ms` | Decoder latency | ms | lower | mean time of one step's token decoding and text on the CPU |

A step is what the model runs on one piece of audio that is ready, such as one
window or one chunk of a streaming model. `latency_avg_ms` and its percentiles
measure one step. Every step counts toward `rtfx`. Exclude the first step
from latency only when it sets up the model. Cohere Transcribe 2.0 Nano
times one clip per step and includes every step in the latency.
The three stage latencies add up to the mean step latency. A script that
cannot time stages separately, such as a client of a transcription server,
reports only the whole step's latency and `rtfx`.

An `rtfx` above 1 is faster than real time. `rtfx` is the number to compare
between speech models. The latency is not, because a step of one model holds a
different amount of audio from a step of another: a 2 s window against a 320 ms
chunk. The stage latencies show whether the encoder on the MLA or the frontend
and decoder on the CPU bound a model.

A model that works in chunks or sliding windows costs time in step with the
audio, so its `rtfx` barely depends on the request length. A model that
transcribes one fixed window per request, such as Whisper's 30 s window, pads
shorter audio with silence. Its encoder then costs the same for a 10 s and a
30 s request, and only its decoder grows with the text. Whisper's `rtfx` on a
DevKit rose 1.3 to 1.7 times between requests of about 10 s and of about 25 s.
Cohere Transcribe 2.0 Nano's, whose decoder dominates, rose from 9.3 to 11.4
between requests of about 10 s and requests that fill its 35 s clip.
Measure such a model on requests that fill its window, and give that length
with the result.

## Accuracy metrics

Accuracy scores use the metric's unit. A ratio runs from 0 to 1 unless its row
says it has no upper bound, `d1_all` is a percentage from 0 to 100, and `epe` is
in pixels. `model_report.from_accuracy()` rejects an unknown accuracy metric and
a value outside its bounds.

| Metrics | Reported by | Unit | Better |
| --- | --- | --- | --- |
| `top1_accuracy`, `top5_accuracy` | image classification and image-text embedding on ImageNet 2012 | ratio | higher |
| `knn_top1_accuracy` | image embedding on ImageNet 2012 | ratio | higher |
| `coco_map`, `coco_ap50`, `coco_ap75`, `coco_ap_small`, `coco_ap_medium`, `coco_ap_large`, `coco_ar1`, `coco_ar10`, `coco_ar100`, `coco_ar_small`, `coco_ar_medium`, `coco_ar_large` | object detection on COCO 2017 | ratio | higher |
| `coco_mask_map`, `coco_mask_ap50`, `coco_mask_ap75`, `coco_mask_ap_small`, `coco_mask_ap_medium`, `coco_mask_ap_large`, `coco_mask_ar1`, `coco_mask_ar10`, `coco_mask_ar100`, `coco_mask_ar_small`, `coco_mask_ar_medium`, `coco_mask_ar_large` | instance segmentation on COCO 2017 | ratio | higher |
| `coco_box_map`, `coco_box_ap50` | the boxes of instance segmentation models | ratio | higher |
| `coco_keypoint_map`, `coco_keypoint_ap50`, `coco_keypoint_ap75`, `coco_keypoint_ap_medium`, `coco_keypoint_ap_large`, `coco_keypoint_ar`, `coco_keypoint_ar50`, `coco_keypoint_ar75`, `coco_keypoint_ar_medium`, `coco_keypoint_ar_large` | pose estimation on COCO 2017 | ratio | higher |
| `coco_person_box_map`, `coco_person_box_ap50` | the person boxes of pose models | ratio | higher |
| `dota_obb_map50`, `dota_obb_map` | oriented object detection on DOTA v1.0 | ratio | higher |
| `keypoint_repeatability`, `homography_accuracy` | feature point detection on HPatches | ratio | higher |
| `pose_auc_5`, `pose_auc_10`, `pose_auc_20`, `match_precision`, `matching_score` | feature matching on YFCC100M | ratio | higher |
| `jf_mean`, `j_mean`, `f_mean` | video object segmentation on DAVIS 2017 | ratio | higher |
| `recall_at_1`, `recall_at_5`, `recall_at_10` | loop closure on Pittsburgh 30k | ratio | higher |
| `miou` | semantic segmentation on ADE20K | ratio | higher |
| `image_auroc` | anomaly detection on MVTec AD: the area under the ROC curve of the image score, defective against good test images | ratio | higher |
| `delta1` | depth estimation on NYU Depth V2 | ratio | higher |
| `abs_rel` | depth estimation on NYU Depth V2 | ratio, no upper bound | lower |
| `epe`, `d1_all` | stereo depth on Scene Flow | px, % | lower |
| `wer`, `wer_as_written`, `cer` | automatic speech recognition on FLEURS English and LibriSpeech test-other | ratio, no upper bound | lower |
| `cer` | automatic speech recognition on FLEURS Japanese (written without spaces, scored by CER alone) | ratio, no upper bound | lower |
| `gsm8k_exact_match` | text generation on GSM8K, by a language model | ratio | higher |
| `realworldqa_accuracy` | visual question answering on RealWorldQA, by a vision-language model | ratio | higher |
| `ifeval_prompt_strict_accuracy` | instruction following on IFEval, by a language model | ratio | higher |
| `ocrbench_accuracy` | text recognition and text questions on OCRBench, by a vision-language model | ratio | higher |
| `mmstar_accuracy` | multiple-choice questions about images on MMStar, by a vision-language model | ratio | higher |

## Language model metrics

For performance, language and vision-language models report these per workload instead:
`ttft_ms` (time to first token, ms, lower), `prefill_tps` (tokens/s, higher),
`decode_tps` (generation speed, tokens/s, higher), `draft_contribution_pct` (%,
higher), and `decode_speedup` (×, higher).
