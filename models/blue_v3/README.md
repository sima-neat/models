# BlueV3

![BlueV3 model hero](hero.png)

## Overview

BlueV3 reads text aloud for voice assistants, announcements and narration.
Each call produces up to 13.4 seconds of mono audio at 44.1 kHz in the
Noa voice. Extract the full package ZIP. Your application uses the files
in `blue_v3/` to convert text to phonemes and run two text models on the CPU.

## Inputs

One English phrase of up to 192 token IDs, including language tags.

Preprocessing:

1. Use `blue-onnx==3.1.0` and `polyg2p==0.1.0`. Normalize with `prepare_text_for_synthesis(text, lang="en", mark_slow=False)`.
2. Use `TextProcessor(release={"model": "bluev3-702000"}, frontend_dir="blue_v3")` to phonemize with `lang="en"`. Strip the returned language tags.
3. Set `tokenizer = UnicodeProcessor("blue_v3/vocab.json")` and `tokenizer.release = True`. Split with `chunk_text` so `tokenizer([chunk], ["en"])[0][0]` has at most 192 IDs including one `<en>` and `</en>` pair.
4. Load `style_dp`, `style_ttl` and `speed_scale` from `blue_v3/noa.json`.
5. Run `duration_predictor_style.onnx` with `text_ids`, an all-ones `text_mask` and `style_dp`. Divide the seconds by the English speed scale.
6. Run `text_encoder.onnx` on the same IDs and mask with `style_ttl`.

## Between the components

1. Truncate seconds × 44,100 to whole samples, then divide by 3,072 and round up to whole frames. Split the phrase if it exceeds 192 frames.
2. Draw 144 standard normal values per frame. Zero-pad the frames and text embeddings to 192. Set each mask to one for valid positions and zero elsewhere.
3. From `blue_v3_runtime_data.npz`, concatenate rows (frames − 1) and (token count − 1) of `rope_sin_cos_by_length` for `rope_tables`.
4. For each step k from 0 to 7, set `time_sinusoidal` to the sines then cosines of (k / 8) × 1,000 × `time_frequencies`.
5. Run the vector estimator once per step. Slot 0 uses the text embedding, voice and `conditional_style_key`. Slot 1 uses `unconditional_text` repeated over all 192 positions, `unconditional_style_value` and `unconditional_style_key`. Share the remaining inputs.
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
