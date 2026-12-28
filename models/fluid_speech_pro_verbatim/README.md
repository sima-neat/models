# Fluid Speech Pro Verbatim

![Fluid Speech Pro Verbatim model hero](hero.png)

## Overview

Fluid Speech Pro Verbatim turns speech into word-for-word text, for meeting records, interviews, and captions. It keeps fillers such as "um" and repeated words, recognizes 25 European languages without being told which, and returns punctuated text. Text for each 2 seconds of speech arrives about 4 seconds after it starts.

A predictor and a joiner turn the encoder's output into text on the CPU.

## Inputs

One 14-second window of 16 kHz mono audio, moved forward 2 seconds per call, as three float32 tensors.

| Input | Size | Holds |
| --- | --- | --- |
| `features` | 1×1400×128×1 (batch, frame, mel bin, channel) | Log-mel features |
| `padding_masks` | 1×1232×1×1 (batch, row, 1, channel) | 1 for audio and 0 for padding, in three parts from rows 0, 704, and 1056 |
| `attention_bias` | 1×1×176×1 (batch, 1, row, channel) | 0 for rows of audio, -10000 for the others |

Preprocessing:

1. Scale the samples to -1 to 1, then subtract 0.97 times the previous sample from each later sample.
2. Pad 256 zeros at each end, and take the power spectra of 512-sample frames every 160 samples, windowed by `frontend.npz`'s centered `window`.
3. Apply its `mel_filters`, add 2^-24, take the log, and keep the first n = ⌊samples ÷ 160⌋ frames.
4. Subtract each bin's mean over the n frames, and divide by its sample standard deviation plus 0.00001.
5. Pad the n frames to 1,400 with zeros.
6. Set the first ⌈n/2⌉, ⌈n/4⌉, and ⌈n/8⌉ values of the three `padding_masks` parts to 1, and `attention_bias` to -10000 from row ⌈n/8⌉.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `encoded` | 1×175×640 (batch, row, value), float32 | One row per 80 ms of the window |

Postprocessing:

1. Run `predictor_cpu_int8.onnx` once per recording on blank, token 8192, with zero `hidden` and `cell`, then on each other token with the last `next_hidden` and `next_cell`.
2. Keep the 25 rows for the new 2 seconds, from row (new audio start − window start) ÷ 1,280, fewer at the end.
3. Run `joiner_cpu_int8.onnx` on each row with the last `prediction`; take the top token and top duration, 0 to 4 rows.
4. Repeat step 3 on the row while the token is not blank and the duration 0, at most `max_symbols_per_step` of `runtime_config.json` times. Then advance by the duration, at least 1 row, even into the next window.
5. Decode the tokens with `tokenizer.json`, skipping special tokens.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
