"""Low-level ONNX graph edits, constant folding and seeded input helpers for EdgeTAM's surgery.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx


def apply_seeded_inputs(
    component: str,
    inputs: dict[str, np.ndarray],
    rng: np.random.Generator,
    seed: int,
    *,
    shapes: dict[str, list[int]],
    memory_slots: int,
    object_pointers: int,
    prompt_points: int,
    point_types: list[str],
) -> None:
    """Populate a component's non-feature inputs (masks, prompts or probabilities) in place."""
    if component == "memory_attention":
        # Three filled memory slots and three object pointers.
        inputs["memory_mask"] = (np.arange(memory_slots) < 3).astype(np.float32)[None]
        inputs["object_pointer_mask"] = (np.arange(object_pointers) < 3).astype(np.float32)[None]
        return

    if component == "mask_decoder":
        # A tracked frame, a click and a box, in turn by seed.
        kinds = [[], ["foreground"], ["box_top_left", "box_bottom_right"]][seed % 3]
        kinds = [*kinds, *["padding"] * (prompt_points - len(kinds))]
        inputs["point_coords"] = rng.uniform(-1, 1, shapes["point_coords"]).astype(np.float32)
        types = np.zeros(shapes["point_types"], np.float32)
        types[0, [point_types.index(kind) for kind in kinds], 0, range(prompt_points)] = 1
        inputs["point_types"] = types
        return

    if component == "memory_encoder":
        # Mask probabilities in [0, 1].
        inputs["mask"] = rng.uniform(0, 1, shapes["mask"]).astype(np.float32)
        return

    raise ValueError(f"unsupported EdgeTAM component for seeded inputs: {component!r}")


def fold_constants(path: Path, component: str) -> None:
    """Fold constant subgraphs with onnxsim without graph optimizations that alter attention heads."""
    import onnxsim

    # Fold only: onnxsim's graph optimizations turn MatMul+Add into Reshape+Gemm+Reshape, which the compiler
    # mishandles before an attention's head split.
    simplified, valid = onnxsim.simplify(onnx.load(path), perform_optimization=False)
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified {component}")
    onnx.save(simplified, path)


def append_add_initializer(
    model: onnx.ModelProto,
    *,
    input_name: str,
    output_name: str,
    initializer_name: str,
    array: np.ndarray,
    node_name: str,
) -> onnx.ModelProto:
    """Append an Add node adding a constant initializer to a graph output and rename that output, in place."""
    outputs = {value.name: value for value in model.graph.output}
    if input_name not in outputs:
        raise ValueError(f"graph has no output named {input_name!r}: {list(outputs)}")
    tensor = onnx.numpy_helper.from_array(np.asarray(array, dtype=np.float32), initializer_name)
    model.graph.initializer.append(tensor)
    model.graph.node.append(onnx.helper.make_node("Add", [input_name, initializer_name], [output_name], name=node_name))
    outputs[input_name].name = output_name
    return model
