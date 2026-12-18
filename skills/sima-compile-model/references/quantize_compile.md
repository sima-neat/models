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
| `--num_calib_samples` | `50` | The most images calibration reads, taken in sorted file-name order. Which images calibrate moves the result: on a DevKit, YOLO26n `w8a8` with fixed class-logit ranges scored 0.3797 to 0.3838 COCO mAP over four random sets of 20 COCO images, and 0.3858 and 0.3905 over two disjoint sets of 100. Before you credit a calibration change, compare it with several random sets of the same size. |
| `--calib_method` | `mse` | Calibration method, such as `mse` or `entropy`. |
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
It is slower but may improve accuracy.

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

## Fix an output's INT8 range with a QDQ pair

Read each output's INT8 range in the compiled `*_mpk.json`: a
`dequantization_transform` stores a multiplier `m` and zero point `zp`, and the
range is `(-128 - zp) / m` to `(127 - zp) / m`. Compare each range with the
floating-point model's values on representative images.

Histogram MSE chooses the range with the smallest average error over all of a
tensor's values, so it can cut off the rare values that matter most. A YOLO
class-logit output holds hundreds of thousands of logits per image, almost all
strongly negative, and the few positive ones are the confident detections. On
Model Compiler 3.0.1.0, YOLO26n's `w8a8` 80x80 class-logit range ended at 0.00
(zero point 127), so no score from that grid exceeded sigmoid(0) = 0.5. Its
40x40 and 20x20 ranges reached down to -129.55 and -99.32, a step of 0.52 and
0.40 per code, so many logits near 0 also scored exactly 0.5. Calibrating it on
100 images instead of 20 still ended the 80x80 range at 0.00, so more images do
not replace a fixed range.

The host estimates below run the floating-point graph with ONNX Runtime on
1,000 COCO val2017 images, round only its outputs to the INT8 ranges under
test, and decode and score them as the model's accuracy script does. They leave
out the INT8 error inside the network.

When a range ends at 0, cuts off values that change the result, or has a step
much coarser than the values the decoder needs, put a QuantizeLinear and
DequantizeLinear (QDQ) pair after that output, with the scale and zero point of
the range you choose. The compiler [takes a QDQ pair's scale and zero point in
place of calibrating that
tensor](https://github.com/sima-neat/model-compiler/blob/661044476aafd629f3aa7cacb53ba2d4031e29b1/docs/guides/quantization.md).
For an asymmetric INT8 range `[low, high]` that contains 0, the ONNX scale is
`(high - low) / 255` and the zero point is `round(-128 - low / scale)`. With
Model Compiler 3.0.1.0, pairs on YOLO26n's three class-logit outputs of an
otherwise floating-point graph kept the MPK on one MLA segment, gave each
output the pair's range, and left the other outputs' ranges as calibration
chose them. Put the pair only in the graph that a build quantizes to INT8.

A fixed range mainly restores the scores above 0.5 and the ranking of the
detections that tied, not the COCO mAP, which keeps scores down to 0.001. In
the host estimate with the published YOLO26n `w8a8` ranges, 686 detections above
0.25 scored exactly 0.5. A pair on the 80x80 output alone left 495 of them, and
pairs on all three class-logit outputs left 78. With the ranges of two local
builds calibrated on the same images, one without and one with the pairs,
scoring only detections above 0.5 raised mAP from 0.2435 to 0.2686 and AP_small
from 0.0213 to 0.0483, against 0.2707 and 0.0494 for the floating-point
outputs, while COCO mAP moved only from 0.4065 to 0.4072.

Choose the range from the floating-point model's values on representative
images and from what reads the output. The step is `(high - low) / 255`, so a
wider range stores every value more coarsely, and a narrower one cuts values off
again. A class logit below about -7 scores under 0.001, so a decoder that keeps
scores above 0.001, as COCO evaluation does, keeps none of them, and the range
can end well above the most negative logit. YOLO26n's class logits took
`[-12, 4]`, a step of 0.063, above the largest floating-point logit on 1,000
COCO val2017 images (3.65). In the host estimate, `[-8, 4]`, `[-16, 4]`,
`[-12, 3]`, and `[-12, 5]` scored within 0.0002 mAP of it.

Before widening a range that ends below the floating-point maximum, test
whether the cut changes the result. YOLO26n's 40x40 and 20x20 box ranges ended
at 12.30 and 15.97 against floating-point maxima of 16.30 and 19.66, but in the
host estimate clipping alone did not change its mAP, and wider box ranges moved
it by only -0.0005 to +0.0005, so those ranges stayed as calibration chose
them.

## Memory errors

If compilation is killed or runs out of host memory, lower MLA simulator
parallelism and retry the same command:

```bash
export SIMA_MLA_SIM_PARALLEL=<lower-thread-count>
```

Lower values reduce peak memory but can increase compilation time. Do not
prescribe `1` by default.
