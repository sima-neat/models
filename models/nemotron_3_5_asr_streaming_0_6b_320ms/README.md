# Nemotron 3.5 ASR Streaming 0.6B 320 ms

![Nemotron 3.5 ASR Streaming 0.6B 320 ms model hero](hero.png)

## Overview

Nemotron 3.5 ASR Streaming turns speech into text as it arrives, for live captions, voice interfaces, and dictation. It recognizes many languages, chosen with a prompt or detected automatically, and returns punctuated text that grows every 320 ms. It keeps a memory of earlier audio, so feed each recording in order.

A predictor and a joiner turn the encoder's output into text on the CPU.

## Inputs

One 320 ms chunk of 16 kHz mono audio with 240 ms lookahead, as 79 BF16 tensors.

| Input | Size | Holds |
| --- | --- | --- |
| `features` | 1×32×128 (batch, frame, mel bin) | Log-mel features |
| `language_one_hot` | 1×1×128 | 1 at the language prompt's index |
| `subsampling_mask`, `attention_bias` | 1×48×1×1, 1×4×64×1 | Which rows and memory slots hold audio |
| `sub0`, `sub1`, `sub2` | 136, 256×68, 256×36 | Downsampling memory |
| `keys`, `values`, `conv` of layers `b00` to `b23` | 8×56×128 (head, frame, value) twice, 1024×8 | Attention and convolution memory |

Preprocessing:

1. Scale the samples to -1 to 1, apply preemphasis 0.97, and pad 256 zeros before the recording. Take the power spectra of 512-sample frames every 160 samples, windowed by `frontend.npz`'s centered `window`, apply its `mel_filters`, add 2^-24, and take the log.
2. Pass 25 frames after 7 zero frames on a recording's first call, and 32 frames later.
3. Set `language_one_hot` from the prompts in `processor_config.json`; `auto` detects the language.
4. On a recording's first call, zero every memory input and rows 0, 1, 2, and 32 of `subsampling_mask`. Set its other rows, and every row later, to 1.
5. Set `attention_bias` to -10000 in its first 56 slots, less 4 per earlier call, and 0 elsewhere.
6. Set `sub0` to the previous call's last feature frame between 2 and 6 zeros.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `encoded` | 1×4×640 (batch, row, value) | One row per 80 ms, for the joiner |
| `sub/next_sub1`, `sub/next_sub2`, `b00/next_keys` to `b23/next_conv` | 74 BF16 tensors, shaped as their inputs | The next call's memory |

Postprocessing:

1. Pass each memory output unchanged as the next call's matching input.
2. Run `predictor_cpu_int8.onnx` once per recording on blank, token 13087, with zero 2×1×640 `hidden` and `cell`, then on each other token with the last `next_hidden` and `next_cell`.
3. Convert `encoded` to float32. For each row, run `joiner_cpu_int8.onnx` with the last `prediction` and take the top token, until blank or 10 tokens.
4. Decode the tokens with `tokenizer.json`, skipping special tokens.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
