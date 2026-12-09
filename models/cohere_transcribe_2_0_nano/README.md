# Cohere Transcribe 2.0 Nano

![Cohere Transcribe 2.0 Nano model hero](hero.png)

## Overview

Cohere Transcribe 2.0 Nano turns recorded speech, such as meetings and voice notes, into punctuated text. It transcribes 14 languages. The application names each recording's language and splits recordings longer than 35 seconds into clips.

The compiled encoder reads each clip once, and a CPU decoder writes one token per call.

## Inputs

One clip of up to 35 seconds of 16 kHz mono audio, as float32.

| Input | Size | Holds |
| --- | --- | --- |
| `features` | 1×3500×128×1 (batch, frame, mel bin, channel) | Log-mel frames, one per 10 ms |
| `padding_masks` | 1×3088×1×1 (batch, row, 1, channel) | 1 for audio, 0 for padding; parts start at rows 0, 1760, 2640 |
| `attention_bias` | 1×1×448×1 (batch, 1, row, channel) | 0 for audio rows, else -10000 |

Preprocessing:

1. Keep a recording of up to 35 seconds whole. Otherwise end each clip at the quietest, by root mean square, of the 1,600-sample stretches that tile its last 5 of 35 seconds, and start the next clip there.
2. Apply preemphasis 0.97, then a 512-point transform with the 400-sample Hann window, 160-sample hop and mel filters in `frontend.npz`.
3. Take log(mel energy + 2^-24) for 128 bins, and normalize each bin over the clip.
4. Zero-pad a clip's n frames to 3,500.
5. Set the first n/2, n/4, and n/8 values, rounded up, of the three `padding_masks` parts to 1, and `attention_bias` past those n/8 rows to -10000.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `cross_states` | 1×438×8192 (batch, row, value), float32 | Decoder attention keys and values, one row per 80 ms |

Postprocessing:

1. Start with the prompt `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`, `<|verbatim|>`, and the language token such as `<|en|>`, from `tokenizer.json`.
2. Split `cross_states` into each decoder layer's keys, then values, as 8 heads of 128: `cross_keys` 4×8×128×438 (layer, head, value, row) and `cross_values` 4×8×438×128.
3. Feed each token to `decoder_cpu_int8.onnx` with its `position`, zeroed `past_keys` 4×4×128×512 and `past_values` 4×4×512×128, `self_bias` of 512 values at -10000, both cross inputs, and `cross_bias` at 0 for the first n/8 rows, rounded up, and -10000 after. Write `next_keys` and `next_values` into slot `position`, and set `self_bias` there to 0.
4. After the prompt, take the largest `logits` entry as the next token, until token 3 or 512 tokens in all.
5. Decode the tokens after the prompt, and join clip texts with a space, or none for Japanese and Chinese.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
