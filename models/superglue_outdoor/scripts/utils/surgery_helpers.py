"""Initializer deduplication behind SuperGlue outdoor's surgery.py."""

from __future__ import annotations

import onnx


def share_initializers(model: onnx.ModelProto) -> onnx.ModelProto:
    """Point every use of identical weights at one initializer since folding copies shared layers once per image."""
    first: dict[tuple[str, tuple[int, ...], bytes], str] = {}
    renamed: dict[str, str] = {}
    kept = []
    for initializer in model.graph.initializer:
        array = onnx.numpy_helper.to_array(initializer)
        key = (array.dtype.str, array.shape, array.tobytes())
        if key in first:
            renamed[initializer.name] = first[key]
        else:
            first[key] = initializer.name
            kept.append(initializer)
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = renamed.get(name, name)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return model
