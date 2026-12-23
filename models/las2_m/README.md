# LAS2-M

![LAS2-M model hero](hero.png)

## Overview

LAS2-M is the medium network of Lite Any Stereo V2. It uses the two images of a
stereo camera to estimate how far away each pixel is, and is trained to work on
scenes it has not seen. Use it for obstacle avoidance, 3D measurement, and
navigation. It returns a disparity map for the left image: for each pixel, how
many pixels to the left the same point appears in the right image. Nearer
surfaces have larger disparity, and your application turns disparity into
distance with the camera's focal length and baseline. The pair must be
rectified. It covers disparities up to 188 pixels.

## Inputs

One 704×640×3 (height, width, channel) RGB frame, `stereo`, normalized with the ImageNet mean and standard deviation. It holds a rectified pair, one view above the other, with each scene point on the same row of both views. The builds whose name ends in `iw960` or `iw1280` take a frame of 960 or 1280 columns instead: the same views stretched in width only.

Preprocessing:

1. Scale or crop each image to 640×352. For an `iw960` or `iw1280` build, stretch it to that width.
2. Join the two: the left image in the first 352 rows, the right image in the last 352. Two images stored one after the other in memory already have this layout.
3. Divide by 255.
4. Subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225).

## Outputs

`disparity` holds one value per pixel of the 640×352 left image, in pixels, from about 0 to 188. Rounding can make a value slightly negative.

Postprocessing:

1. If you scaled your images, resize the map to your left image and multiply each value by its width divided by 640, or by 960 or 1280 for those builds.
2. A pixel at column x with disparity d matches column x − d of the same row in the right image.
3. For d above 0, depth = focal length in pixels × baseline / d.
4. Treat disparities near 0 as too far away to measure.

## Building applications

Run the package with the [Neat Model API](https://developer.sima.ai/software/develop-apps/development-workflow/model).
For complete applications, start from the [Neat example apps](https://developer.sima.ai/examples).
