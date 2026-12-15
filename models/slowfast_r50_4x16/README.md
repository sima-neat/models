# SlowFast R50 4x16

![SlowFast R50 4x16 model hero](hero.png)

## Overview

SlowFast R50 4x16 recognizes the human action in a short video clip and sorts it into one of the 400 Kinetics-400
classes, such as dribbling basketball, playing guitar, or riding a bike. Use it to tag and search video, to index
sports and activity footage, or to flag actions on a camera stream. It returns one score for each class for a clip
of about two seconds, and your application reports the most likely ones. It labels the whole clip: it does not
locate the person or the moment of the action.

## Inputs

One 32-frame clip of normalized RGB frames, float32 from -2.0 to about 2.44, passed as two tensors that stack their
frames along the height, so frame t's row h is row t × 224 + h. For a NumPy clip of shape (32, 224, 224, 3), `fast`
is `clip.reshape(32 * 224, 224, 3)` and `slow` is `clip[[0, 10, 20, 31]].reshape(4 * 224, 224, 3)`. The model
restores the frames itself.

| Input | Size | Holds |
| --- | --- | --- |
| `slow` | 896×224×3 (height, width, channel) | frames 0, 10, 20, and 31 |
| `fast` | 7168×224×3 (height, width, channel) | all 32 frames |

Preprocessing:

1. For a video at f frames per second, take the window of 64 × f / 30 frames centered in the video, starting at frame floor((frame count − window) / 2), or at frame 0 when the video is shorter.
2. Take 32 frames evenly spaced from the window's first frame to its last, rounding each position down and repeating the last frame past the end of a short video.
3. Resize each frame with bilinear resampling so the shorter side is 256.
4. Crop the center 224×224.
5. Divide by 255.
6. Subtract 0.45 from each channel and divide by 0.225.
7. Stack the 32 frames as `fast`, and frames 0, 10, 20, and 31 of them as `slow`.

## Outputs

One output, `logits`, of size 400, with one score for each Kinetics-400 class.

Postprocessing:

1. Apply a softmax to `logits` to get class probabilities.
2. Take the highest probability as the action, or the five highest as the top-5 actions.

Class index i is the i-th Kinetics-400 class name in alphabetical order, from abseiling (0) to zumba (399).

## Building applications

Run the package with the [Neat Model
API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example
apps](https://developer.sima.ai/examples).
