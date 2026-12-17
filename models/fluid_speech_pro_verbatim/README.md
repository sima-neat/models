# Fluid Speech Pro Verbatim

![Fluid Speech Pro Verbatim model hero](hero.png)

## Overview

Fluid Speech Pro Verbatim turns speech into word-for-word text, for meeting records, interviews, and captions. It keeps fillers such as "um" and repeated words, recognizes 25 European languages without being told which, and returns punctuated text. Every 2 seconds it reads a 14-second window, 10 seconds before and 2 seconds after the new audio, and keeps the text for the new 2 seconds only, so the first text arrives about 4 seconds after speech starts.

The package holds one compiled encoder and two small models, a predictor and a joiner, that turn its output into text. Those two run on the CPU, because each runs once per row or token in a loop that depends on its own output.

## Inputs

One 14-second window of 16 kHz mono audio as three float32 tensors.

| Input | Size | Holds |
| --- | --- | --- |
| `features` | 1×1400×128×1 (batch, frame, mel bin, channel) | Log-mel features, one frame per 10 ms |
| `padding_masks` | 1×1232×1×1 (batch, row, 1, channel) | 1 for audio and 0 for padding, in three parts from rows 0, 704, and 1056 |
| `attention_bias` | 1×1×176×1 (batch, 1, row, channel) | 0 for each output row of audio, -10000 for the others |

Preprocessing:

1. Apply preemphasis 0.97, then a 512-point transform with a 400-sample symmetric Hann window and a 160-sample hop, using the filters and window in `frontend.npz`.
2. Take the log of the 128 mel energies, and normalize each bin over the window's frames.
3. Pad a shorter window's n frames to 1,400 with zeros.
4. Set the first n/2, n/4, and n/8 values, rounded up, of the three `padding_masks` parts to 1, and `attention_bias` to -10000 from row n/8, rounded up.
5. Move the window forward by 2 seconds for each call.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `encoded` | 1×175×640 (batch, row, value), float32 | One row per 80 ms of the window |

Postprocessing:

1. Keep the 25 rows of `encoded` that cover the new 2 seconds.
2. For each kept row, run `joiner_cpu_int8.onnx`, and read `token_logits` and `duration_logits`.
3. After each token other than blank, token 8192, run `predictor_cpu_int8.onnx` on it with `hidden` and `cell`, and keep `prediction`, `next_hidden`, and `next_cell`.
4. Move forward by the predicted number of rows, and carry what is left over into the next window.
5. Turn the tokens into text with `tokenizer.json`.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
