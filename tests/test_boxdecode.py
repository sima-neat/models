"""The baselines' host stand-ins for Neat's preprocessing and BoxDecode."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL")

from model_report import boxdecode, preproc  # noqa: E402

STRIDES = (8, 16, 32)


def heads(channels: int, fill: float = 0.0) -> list[np.ndarray]:
    """One 640x640 input's NCHW heads."""
    return [np.full((1, channels, 640 // stride, 640 // stride), fill, np.float32) for stride in STRIDES]


def test_letterbox_rounds_the_shorter_side_up_and_pads_the_bottom() -> None:
    # 640 * 721 / 1280 = 360.5 becomes 361 rows, and the odd padding row goes below them.
    prepared = preproc.letterbox(np.full((721, 1280, 3), 200, np.uint8), 640)

    expected = np.full((640, 640, 3), 114, np.uint8)
    expected[139:500] = 200
    np.testing.assert_array_equal(prepared, expected, strict=True)


def test_center_crop_floors_the_longer_side_and_rounds_the_offset_to_even() -> None:
    rows = np.repeat(np.arange(11, dtype=np.uint8), 8 * 3).reshape(11, 8, 3)

    # An 8-pixel shorter side keeps the size, and the offset (11 - 4) / 2 = 3.5 rounds to 4.
    assert preproc.center_crop(rows, 8, 4)[:, 0, 0].tolist() == [4, 5, 6, 7]


def test_yolox_suppresses_overlaps_within_a_class_only() -> None:
    boxes, objectness, logits = heads(4), heads(1), heads(2, -20)
    boxes[0][0, 2:] = np.log(15)
    # Class 1 at (244, 244), a weaker copy, and class 0 7680 pixels away in x and y. Separating the classes by a
    # 7680-pixel offset would lay the class 1 box over the class 0 box.
    for column, center, label, logit in [(30, 244, 1, 3), (31, 244, 1, 2), (32, 244 + 7680, 0, 1)]:
        boxes[0][0, :2, 30, column] = center / 8 - column, center / 8 - 30
        logits[0][0, label, 30, column] = logit

    interleaved = [head for level in zip(boxes, objectness, logits, strict=True) for head in level]
    rows = boxdecode.decode_yolox(interleaved, STRIDES, boxdecode.Selection(1000, 0.001, 0.65))

    np.testing.assert_allclose(rows[:, :4], [[184, 184, 304, 304], [7864, 7864, 7984, 7984]], rtol=1e-5)
    assert rows[:, 5].tolist() == [1, 0]


def test_yolo26_keeps_overlapping_boxes_up_to_top_k() -> None:
    logits = heads(80, -20)
    logits[0][0, 7, 30, 30:33] = [2, 1, 0]

    rows = boxdecode.decode_ltrb(heads(4, 7.5), logits, STRIDES, boxdecode.Selection(2, 0.001))

    np.testing.assert_allclose(rows[:, :4], [[184, 184, 304, 304], [192, 184, 312, 304]])


@pytest.mark.parametrize(("logits", "score"), [(False, 0.75), (True, 1 / (1 + np.exp(-0.75)))])
def test_dfl_takes_the_expected_bin_and_the_best_class_of_each_cell(logits: bool, score: float) -> None:
    class_heads = heads(80, -20)
    class_heads[0][0, [7, 9], 30, 30] = 0.75, 0.5

    selection = boxdecode.Selection(300, 0.001, 0.7)
    rows = boxdecode.decode_dfl(heads(64), class_heads, STRIDES, selection, logits=logits)

    # Uniform bins put each edge 7.5 cells from the center.
    np.testing.assert_allclose(rows, [[184, 184, 304, 304, score, 7]])


def test_restore_rounds_the_origin_and_extent_separately() -> None:
    boxes = boxdecode.restore(np.array([[10, 150, 100, 200.3, 0.5, 3]]), 640, 1280, 721)

    # y runs from 20.5 to 121.1: the origin rounds to 21 and the extent of 100.6 to 101.
    np.testing.assert_array_equal(boxes, [[20, 21, 200, 122, 0.5, 3]])


@pytest.mark.parametrize(
    ("softmax", "score"), [(False, 1 / (1 + np.exp(-2))), (True, np.exp(2) / (np.exp(2) + np.e + 2))]
)
def test_ssd_decodes_the_best_foreground_class_of_each_anchor(softmax: bool, score: float) -> None:
    # One 2x2 grid with two anchors per cell and four classes, the first being background.
    boxes, logits = np.zeros((1, 8, 2, 2), np.float32), np.zeros((1, 8, 2, 2), np.float32)
    logits[0, 0::4] = 9
    # The second anchor of the cell at row 1, column 0 scores class 2 above class 3.
    logits[0, 4:, 1, 0] = [0, 0, 2, 1]
    # In y, x, height, width order: the center moves right by 0.1 of the width, and the height doubles.
    boxes[0, 4:, 1, 0] = [0, 1, np.log(2) / 0.2, 0]
    priors = [np.array([[0.1, 0.1], [0.2, 0.1]])]

    rows = boxdecode.decode_ssd(
        [boxes], [logits], priors, 100, boxdecode.Selection(1, 0.001, 0.5), box_order=(1, 0, 3, 2), softmax=softmax
    )

    np.testing.assert_allclose(rows, [[17, 65, 37, 85, score, 2]], rtol=1e-6)


def test_restore_stretched_scales_each_axis_and_clips_to_the_image() -> None:
    boxes = boxdecode.restore_stretched(np.array([[-5, 10.2, 150, 301, 0.5, 3]]), 300, 1200, 600)

    # y starts at 20.4 and ends at the image edge, so the extent is 579.6.
    np.testing.assert_array_equal(boxes, [[0, 20, 600, 600, 0.5, 3]])
