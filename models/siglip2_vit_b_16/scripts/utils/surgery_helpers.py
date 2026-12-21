"""Provide surgery.py with SigLIP 2 ViT-B/16 encoder extraction."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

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
