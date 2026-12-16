# ArcFace W600K R50

![ArcFace W600K R50 model hero](hero.png)

## Overview

ArcFace W600K R50 turns a face into an embedding, a list of 512 numbers, so that
two images of the same person get similar embeddings and images of different
people do not. Use it to verify a person against an enrolled photo, to recognize
people from a gallery, or to group the faces in a photo collection. Your
application compares the embedding of a new face with the stored ones and takes
the closest as a match when it is similar enough. The model returns no identity
itself, and it needs the face found, aligned and cropped first, with a face
detector that returns five landmarks.

## Inputs

One 112×112×3 (height, width, channel) RGB image of a face aligned to the five-point template, with values from -1 to 1.

Preprocessing:

1. Detect the face and its five landmarks: left eye, right eye, nose tip, left mouth corner, right mouth corner.
2. Estimate the similarity transform that maps the landmarks to (38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655) and (70.7299, 92.2041), in pixels of a 112×112 crop.
3. Warp the image to 112×112 with that transform, filling pixels outside the image with black.
4. Convert the crop to RGB.
5. Divide by 127.5 and subtract 1.

## Outputs

| Output | Size | Holds |
| --- | --- | --- |
| `embedding` | 512 values | the identity embedding, not scaled to unit length |

Postprocessing:

1. Divide the embedding by its L2 norm.
2. Compare two faces by the dot product of their unit embeddings, their cosine similarity: 1 for identical embeddings and lower for faces that are less alike.
3. Treat the two faces as the same person when the similarity is above a threshold chosen on your own data; the face-recognizer example uses 0.55, and asks for a 0.12 margin over the second-best match.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
