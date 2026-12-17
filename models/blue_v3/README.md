# BlueV3

![BlueV3 model hero](hero.png)

## Overview

BlueV3 reads text aloud for voice assistants, announcements and narration.
The package includes the Noa voice. Each call produces up to 13.4 seconds
of mono audio at 44.1 kHz. Your application converts text to phonemes and
runs two small text models on the CPU. The vector estimator turns noise
into speech features over eight steps. The vocoder turns those features
into a waveform.

## Inputs

One English phrase with up to 192 phoneme and language tag characters.

Preprocessing:

1. Use the BlueTTS English frontend to normalize and phonemize the phrase. Wrap the result in `<en>` and `</en>`.
2. Map each character through `char_to_id` in `blue_v3/vocab.json`. Split longer phrases at word boundaries.
3. Load `style_dp`, `style_ttl` and `speed_scale` from `blue_v3/noa.json`.
4. Run `duration_predictor_style.onnx` with `text_ids`, an all-ones `text_mask` and `style_dp`. Divide the seconds by the English speed scale.
5. Run `text_encoder.onnx` on the same IDs and mask with `style_ttl`.

## Between the components

1. Truncate seconds × 44,100 to whole samples, then divide by 3,072 and round up to whole frames. Split the phrase if it exceeds 192 frames.
2. Draw 144 standard normal values per frame. Zero-pad the frames and text embeddings to 192. Set each mask to one for valid positions and zero elsewhere.
3. From `blue_v3_runtime_data.npz`, concatenate rows (frames − 1) and (characters − 1) of `rope_sin_cos_by_length` for `rope_tables`.
4. For each step k from 0 to 7, set `time_sinusoidal` to the sines then cosines of (k / 8) × 1,000 × `time_frequencies`.
5. Run the vector estimator once per step. Slot 0 uses the text embedding, voice and `conditional_style_key`. Slot 1 uses `unconditional_text`, `unconditional_style_value` and `unconditional_style_key`. Share the remaining inputs.
6. After each call, add (4 × slot 0 velocity − 3 × slot 1 velocity) / 8 to the valid frames.
7. Pass the final frames to the vocoder as `latent`.

## Outputs

`wav_frames` holds 1,152 blocks of 512 samples.

Postprocessing:

1. Flatten the blocks in order and keep 3,072 samples per valid frame.
2. Join split phrases with 4,410 zero samples between chunks.
3. If the absolute peak exceeds 0.95, multiply the waveform by 0.95 divided by that peak.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model). For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
