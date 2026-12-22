"""Provide surgery.py with CLIP ViT-B/16 encoder extraction and deterministic probe archiving."""

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import onnx


def split_encoders(
    export: Path,
    output_dir: Path,
    graph_files: Mapping[str, str],
    component_graphs: Mapping[str, Mapping[str, Mapping[str, tuple[int, ...]]]],
) -> dict[str, Path]:
    extractor = onnx.utils.Extractor(onnx.load(export))
    paths = {component: output_dir / filename for component, filename in graph_files.items()}

    for component, path in paths.items():
        graph = component_graphs[component]
        model = extractor.extract_model(list(graph["inputs"]), list(graph["outputs"]))
        onnx.checker.check_model(model)
        onnx.save(model, path)

    return paths


def write_deterministic_npz(output: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write arrays as a deterministic ZIP without ZIP64 fields so identical inputs keep the pinned SHA-256."""
    # zipfile dates each member 1980-01-01, so the same arrays give the same bytes. np.savez does too, but it adds
    # ZIP64 fields, so its bytes differ from the file TEXT_PROBE_SHA256 pins.
    with zipfile.ZipFile(output, "w") as archive:
        for name, array in arrays.items():
            with archive.open(zipfile.ZipInfo(f"{name}.npy"), "w") as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)
