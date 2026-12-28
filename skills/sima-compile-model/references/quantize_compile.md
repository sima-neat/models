# Quantize and Compile Models for SiMa Modalix

`scripts/quantize_compile.py` runs the standard local workflow. AFE selects the
Gen2 Modalix target and current layout, tessellation, any-shape-on-MLA, and
verification defaults. Gen1 is not supported.

The helper supports FP32 4D image inputs. For non-image or mixed-dtype models,
use the import API with matching input names, shapes, dtypes, and calibration
layout instead of this command.

## Commands

ONNX input names are inferred from the model. Do not pass `--input_names` for
ONNX. Runtime inputs use the order stored in the graph, excluding initializers.
Static shapes are inferred in that same order:

```bash
python3 scripts/quantize_compile.py \
  --model_path /abs/path/model.onnx \
  --model_format onnx \
  --build_dir /abs/path/build
```

For dynamic ONNX, pass one `--input_shapes` value per runtime input in graph
order. Without them, the script stops and names the input with a dynamic shape.

PyTorch requires explicit names, shapes, and NCHW layout:

```bash
python3 scripts/quantize_compile.py \
  --model_path /abs/path/model.pt \
  --model_format pytorch \
  --model_layout NCHW \
  --input_names input \
  --input_shapes 1,3,224,224 \
  --build_dir /abs/path/build
```

Pass an absolute `--build_dir`. Its default, `./build`, resolves inside this
skill's folder when you run the command from there.

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `--model_layout` | `NCHW` | Input tensor layout, `NCHW` or `NHWC`. |
| `--no-simplify` | simplification on | Skips ONNX preparation. Preparation runs `onnxsim` with the fixed input shapes, runs shape inference, sets IR version 8, and saves `<model>_prepared.onnx` beside the source. If preparation fails, the script logs the error and continues with the original model. |
| `--real_data` | off | Calibrates on images. Without it, the script calibrates on random placeholders. |
| `--dataset_images` | `./calib_images` | Folder of `.jpg`, `.jpeg`, `.png`, and `.bmp` calibration images. Every input receives the same images, resized to its own shape as `--resize` sets, with bilinear resampling. |
| `--resize` | `stretch` | How a calibration image reaches the input shape. `stretch` resizes it to the shape and ignores the aspect ratio. `letterbox` scales it to fit, centers it, and pads the rest with 114, Neat's default letterbox fill. Use the mode the deployed model's preprocessing uses: a YOLO detector letterboxes. |
| `--num_calib_samples` | `50` | The most images calibration reads, taken in sorted file-name order. |
| `--calib_method` | `mse` | Calibration method: `mse`, `min_max`, `entropy`, or `percentile`. |
| `--mean`, `--std` | `0 0 0`, `1 1 1` | RGB normalization applied after pixels are scaled to [0, 1]. |
| `--requant_mode` | `sima` | INT8 requantization mode, `sima` or `tflite`. |
| `--bf16-weights` | off | BF16 weights. BF16 weights also select BF16 activations. |
| `--bf16-activations` | off | BF16 activations with INT8 weights. |
| `--analyse-error` | off | Per-layer quantization error analysis (mean absolute error on the calibration data). |
| `--verify` | off | Runs the quantized and the floating-point model on one random input and logs each output's maximum and mean absolute difference. |
| `--no-compile` | compilation on | Quantizes and saves the model without compiling it. |
| `--batch_size` | `1` | Compilation batch size. |
| `--log_level` | `INFO` | Log level of the quantize and compile calls: `DEBUG`, `INFO`, or `WARNING`. When a compile fails without a clear error, run it again at `DEBUG`, which logs the quantization configuration and the MLA scheduling and memory decisions. |

INT8 quantization defaults to `--requant_mode sima` for faster quantization.
If the resulting accuracy is insufficient, retry with `--requant_mode tflite`.
It is slower but may improve accuracy. It does not always close a large INT8
loss: on Model Compiler 3.0.1.0 it raised BlazePose GHUM Heavy's `w8a8`
landmark cosine only from 0.83 to 0.91 on crops 1.25 times the person's box,
where `w16a16` kept 0.994.

Retry with `--calib_method min_max` too. `mse` may clip rare large activations,
and `min_max` keeps the whole range. With the same 10 calibration images, the
`w8a8_mixed` build of
[Depth Anything V2 Small 518×392](https://github.com/sima-neat/models/tree/develop/models/depth_anything_v2_small_392x518)
scored AbsRel 0.0596 on NYU Depth V2 with `mse` and 0.0576 with `min_max`,
against 0.0552 in FP32. A single outlier widens `min_max`'s range, so another
model can lose accuracy with it: measure both.

When a final sigmoid rounds many BF16 scores to 1, test exporting its input
(the logit) and applying sigmoid once on the CPU in FP32. Casting the rounded
probability to FP32 cannot separate tied scores. Check the decoded result
against the original graph and update consumers that expect a probability.
This changes the package's outputs, so keep the sigmoid when the package must
match the original model and its score stays within your accuracy limit.
BlazePose GHUM Heavy keeps it: on a DevKit its BF16 sigmoid gave 634 of 921
COCO val2017 crops a pose probability of 1, and keypoint mAP was 0.349 against
0.360 in FP32.

Every output costs time and memory, even one the application never reads,
because the model still computes and converts it. Restoring BlazePose GHUM
Heavy's 256x256 mask and 64x64x39 heatmap beside its three small outputs
lowered DevKit throughput from 416 to 369 fps, and raised latency from 4.4 to
7.1 ms and MLA memory from 46 to 71 MiB.

An application can skip most of that latency, the conversion after the MLA.
In Python, assign a `pyneat.InferenceTerminalPolicy()` with `mla_only = True`
to `options.inference_terminal` (in C++, `options.inference_terminal.mla_only = true`)
so the run returns the MLA's own outputs and converts only those it reads. On a
DevKit with the MLA at 1 GHz, one Python call on a 256x256 crop, including
reading the four outputs the pose needs, took 5.2 ms instead of 6.9 ms. The
three-output package took 4.1 ms. Before you rely on it, check the package's
`*_mpk.json` or Neat's `model.output_specs()` and `model.info()`:

- Without Neat image preprocessing, `mla_only` also skips the input cast, so
  non-image callers must supply BF16 inputs directly.
- The MLA's outputs keep its padding. BlazePose's 195 values arrive as 200, and
  its 64x64x39 heatmap as 64x64x40, so index with the padded size.
- A BF16 package returns BF16 values, and an INT8 package returns quantized
  integers that still need their scale and zero point. NumPy has no native BF16
  dtype, so on Core 0.6.2 convert BF16 outputs in Python via a `UInt16` view
  shifted to float32 (or read them through PyTorch).
- When the package detessellates after the MLA, the raw values are in the MLA's
  tile order. Keep the full route for such a package.

So keep the original model's outputs, and drop one only when no consumer needs
it and the remaining cost matters. State that such a package differs from the
original model.

## Weights set to zero

An INT8 compile can log, per convolution, "Saturation was detected for integer
convolution. Weights were set to zero to avoid numeric saturation." and suggest
bfloat16 quantization. When it does, measure the build's accuracy on its full
accuracy dataset before switching, because the warning alone does not mean a
loss, and the number of warned layers does not predict the size of the loss.
Switch only when that measured accuracy falls short. Small squeeze-and-excitation
convolutions draw most of these warnings.

Evidence, Model Compiler 3.0.1.0, `w8a8` with MSE calibration on 20 ImageNet
images, top-1 on all 50,000 ImageNet validation images: ten RegNetX and RegNetY
builds logged 0 to 20 warned layers each, 42 of RegNetY's 44 in
squeeze-and-excitation `fc1` or `fc2` convolutions, and every build stayed within
1.3% of its FP32 top-1. RegNetY-1.6GF, with 20 warned layers, lost 0.4 points;
RegNetY-3.2GF, with 7, lost 1.0.

## Outputs

The script writes into `<build_dir>/<model_basename>/`, named after the source
file. It saves the quantized model there, and a compile adds the compiled
archive and `quantization_manifest.json`, which records the effective
`activation_precision`, `weight_precision`, and `device`.

## QAT QDQ exports

For FP32 4D image QAT exports, use the default ONNX command with INT8 settings.
For non-image or mixed-dtype exports, use the import API as noted above.
Use the normal `load_model()` path and preserve QDQ hints. Do not set internal
`is_quantized=True`.
Omit `--real_data` to supply random calibration placeholders: AFE retains
QDQ scales and zero points instead of re-estimating those ranges. Inputs must
match the model's interface and valid domain. Regions quantized without QDQ
hints need representative calibration data. Accuracy checks need real data.

The [Model Compiler quantization guide](https://github.com/sima-neat/model-compiler/blob/661044476aafd629f3aa7cacb53ba2d4031e29b1/docs/guides/quantization.md)
describes QAT ONNX import and compilation in its QAT exports section.

## Memory errors

If compilation is killed or runs out of host memory, lower MLA simulator
parallelism and retry the same command:

```bash
export SIMA_MLA_SIM_PARALLEL=<lower-thread-count>
```

Lower values reduce peak memory but can increase compilation time. Do not
prescribe `1` by default.
