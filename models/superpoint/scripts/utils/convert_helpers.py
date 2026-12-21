"""Provide convert.py with SuperPoint transformers keypoint and descriptor comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
from keypoints import BORDER, HEIGHT, WIDTH, decode


def compare_with_reference(
    model: Any,
    image: np.ndarray,
    logits: np.ndarray,
    descriptors: np.ndarray,
    *,
    score_rtol: float = 1e-4,
    score_atol: float = 1e-6,
    descriptor_tolerance: float = 1e-4,
) -> tuple[int, float]:
    """Require the decode of the exported heads to give transformers' keypoints, scores and descriptors."""
    import torch

    with torch.inference_mode():
        pixels = torch.from_numpy(np.repeat(image[None, None], 3, axis=1))
        keypoints, scores, expected_descriptors, mask = model(pixels, return_dict=False)[:4]

    expected_keypoints = (keypoints[0, mask[0].bool()].numpy() * [WIDTH, HEIGHT]).round().astype(np.float32)
    # transformers removes the border at the top and left only: it checks the bottom and right edges against
    # the image size times 8 again. The decode removes all four sides, as Magic Leap's code does.
    kept = (expected_keypoints[:, 0] < WIDTH - BORDER) & (expected_keypoints[:, 1] < HEIGHT - BORDER)
    count = int(kept.sum())

    threshold = model.keypoint_decoder.keypoint_threshold
    actual_keypoints, actual_scores, actual_descriptors = decode(logits[0], descriptors[0], threshold)
    if count == 0 or not np.array_equal(actual_keypoints, expected_keypoints[kept]):
        raise AssertionError(f"keypoints differ: {len(actual_keypoints)} decoded, {count} from transformers")

    np.testing.assert_allclose(actual_scores, scores[0, mask[0].bool()].numpy()[kept], rtol=score_rtol, atol=score_atol)
    expected_descriptors = expected_descriptors[0, mask[0].bool()].numpy()[kept]
    error = float(np.abs(actual_descriptors - expected_descriptors).max())
    if error > descriptor_tolerance:
        raise AssertionError(f"descriptors differ by up to {error:.2e}")

    return count, error
