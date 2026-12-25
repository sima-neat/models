# Cohere Transcribe 2.0 Nano

![Cohere Transcribe 2.0 Nano model hero](hero.png)

## Overview

Cohere Transcribe 2.0 Nano turns recorded speech, such as meetings and voice notes, into punctuated text. It transcribes 14 languages. The application names each recording's language and splits recordings longer than 35 seconds into clips.

The compiled encoder reads each clip once, and a CPU decoder writes one token per call.

## Inputs

Use 16 kHz mono float32 audio.

| Input | Size | Holds |
| --- | --- | --- |
| `features` | 1×3500×128×1 (batch, frame, mel bin, channel) | Log-mel frames, one per 10 ms |
| `padding_masks` | 1×3088×1×1 (batch, row, 1, channel) | Three masks starting at rows 0, 1760, 2640 |
| `attention_bias` | 1×1×448×1 (batch, 1, row, channel) | 0 for audio, -10000 for padding |

Preprocessing:

1. While over 35 seconds remain, compare 49 consecutive 100 ms windows starting at 30.0, 30.1, …, 34.8 seconds into the remaining audio. Split at the start of the first window with minimum root mean square amplitude.
2. Right-pad each clip with zeros to at least 320 samples. Set n = ⌊samples/160⌋. Apply 0.97 preemphasis, then pad both ends with 256 zeros.
3. Compute n 512-point power spectra with a centered 400-sample Hann window and 160-sample hop. Use the window and mel filters from `frontend.npz`.
4. Compute ln(mel energy + 2^-24). Subtract each bin's mean and divide by its sample standard deviation plus 1e-5. Zero-pad to 3,500 frames.
5. Set the masks' first ⌈n/2⌉, ⌈n/4⌉ and ⌈n/8⌉ entries respectively to 1, the rest to 0. Mark ⌈n/8⌉ audio rows in `attention_bias`.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `cast_3/cross_states` (`cross_states` in `runtime_config.json`) | 1×438×8192 (batch, row, value), float32 | Decoder attention keys and values, one row per 80 ms |

Postprocessing:

1. Prompt with `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`, `<|verbatim|>` and the language token (e.g. `<|en|>`) from `tokenizer.json`.
2. Split each `cross_states` row by layer, then keys and values, then head. Arrange `cross_keys` as 4×8×128×438 (layer, head, value, row) and `cross_values` as 4×8×438×128.
3. Initialize `past_keys` 4×4×128×512 and `past_values` 4×4×512×128 to zero, `self_bias` 1×1×512 to -10000 and `cross_bias` 1×1×438 to the first 438 entries of `attention_bias`.
4. Run `decoder_cpu_int8.onnx` with each `token` (1×1), its zero-based `position` (1), caches, biases and cross inputs. Store `next_keys` and `next_values` at `position` and clear that `self_bias` entry.
5. After the prompt, choose argmax(`logits`) until token 3 or 512 tokens including the prompt. Decode generated tokens. Join clip texts with spaces except in Japanese and Chinese.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
