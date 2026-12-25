"""Checks of skills/sima-compile-model/scripts/quantize_compile.py, whose compiler imports are replaced."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")
SCRIPT = Path(__file__).resolve().parents[1] / "skills/sima-compile-model/scripts/quantize_compile.py"
COMPILER_IMPORTS = [
    "afe.apis.defines",
    "afe.load.importers.general_importer",
    "afe.apis.loaded_net",
    "afe.apis.error_handling_variables",
    "afe.apis.release_v1",
    "afe.core.utils",
    "sima_utils.data.data_generator",
    "onnx",
    "onnxsim",
    "torch",
]


@pytest.mark.parametrize(
    ("image_size", "input_size", "picture"),
    [
        # Left, top, width and height that Neat Core 0.6.2 gives a centered letterbox. 640 x 800 / 427 is 1199.06.
        ((640, 427), (1344, 800), (72, 0, 1200, 800)),
        ((500, 333), (640, 640), (0, 106, 640, 427)),
        ((333, 500), (640, 640), (106, 0, 427, 640)),
        # Exact sizes, the first two without padding and the last two with an odd pixel of it.
        ((640, 480), (640, 480), (0, 0, 640, 480)),
        ((640, 480), (1280, 960), (0, 0, 1280, 960)),
        ((640, 425), (640, 640), (0, 107, 640, 425)),
        ((425, 640), (640, 640), (107, 0, 425, 640)),
    ],
)
def test_the_letterbox_places_the_picture_as_neat_does(
    image_size: tuple[int, int],
    input_size: tuple[int, int],
    picture: tuple[int, int, int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in COMPILER_IMPORTS:
        parts = name.split(".")
        for end in range(1, len(parts) + 1):
            monkeypatch.setitem(sys.modules, ".".join(parts[:end]), MagicMock())
    spec = importlib.util.spec_from_file_location("quantize_compile", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    boxed = np.array(script.ModelProcessor.letterbox(Image.new("RGB", image_size, "white"), *input_size))

    left, top, width, height = picture
    expected = np.full((input_size[1], input_size[0], 3), script.LETTERBOX_FILL, np.uint8)
    expected[top : top + height, left : left + width] = 255
    np.testing.assert_array_equal(boxed, expected)
