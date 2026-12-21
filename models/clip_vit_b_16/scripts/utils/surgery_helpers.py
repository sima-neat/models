"""Provide surgery.py with CLIP ViT-B/16 ONNX folding, interface validation, encoder extraction and probe archiving."""

from __future__ import annotations

import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


def fold_constants(path: Path, interface: Mapping[str, list[int]], inputs: Sequence[str]) -> None:
    """Fold constant ONNX expressions in place and validate the simplified graph."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={name: interface[name] for name in inputs},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded CLIP export")

    onnx.save(model, path)


def validate_export(
    path: Path, interface: Mapping[str, list[int]], inputs: Sequence[str], outputs: Sequence[str]
) -> None:
    """Require one self-contained float32 ONNX graph with the declared opset, inputs and outputs."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    if [value.name for value in model.graph.input] != list(inputs) or [
        value.name for value in model.graph.output
    ] != list(outputs):
        raise ValueError(f"Expected inputs {tuple(inputs)} and outputs {tuple(outputs)} in that order")

    for value in [*model.graph.input, *model.graph.output]:
        tensor = value.type.tensor_type
        if (
            tensor.elem_type != onnx.TensorProto.FLOAT
            or [d.dim_value for d in tensor.shape.dim] != interface[value.name]
        ):
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def split_encoders(
    export: Path,
    output_dir: Path,
    graph_files: Mapping[str, str],
    component_graphs: Mapping[str, Mapping[str, Mapping[str, tuple[int, ...]]]],
) -> dict[str, Path]:
    """Extract each encoder from the combined export into its own validated graph in output_dir."""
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
