"""Make EfficientSAM ViT-T's image encoder and prompt decoder static graphs the MLA can compile.

The encoder is folded at a fixed 1x3x1024x1024 input, so its own resize to 1024x1024 is a no-op and is removed. The
decoder becomes a static graph: the prompt encoding (sin and cos of the points, plus an embedding per point type)
runs in the graph on one points tensor of normalized coordinates and one-hot point types; the prompt's shape logic
folds away; its one-group normalizations become global average pools; and the final resize to the image size moves to
the CPU. Both graphs are checked against the original files before prepare_model returns them.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from calibration import MAX_POINTS, POINT_COLUMNS, POINT_TYPES, prompt_inputs
from onnx import numpy_helper, shape_inference

COMPONENT_IDS = ("image_encoder", "prompt_decoder")
SOURCE_FILES = {"image_encoder": "efficientsam_ti_encoder.onnx", "prompt_decoder": "efficientsam_ti_decoder.onnx"}
COMPONENT_GRAPHS = {
    "image_encoder": {
        "inputs": {"batched_images": (1, 3, 1024, 1024)},
        "outputs": {"image_embeddings": (1, 256, 64, 64)},
    },
    "prompt_decoder": {
        "inputs": {"image_embeddings": (1, 256, 64, 64), "points": (1, MAX_POINTS, POINT_COLUMNS)},
        "outputs": {"iou_predictions": (1, 1, 3), "low_res_masks": (1, 3, 256, 256)},
    },
}
TOKENS = "/mask_decoder/Concat_8_output_0"
OUTPUT_TOKENS = 5
# A box on a 1024x1024 image: the decoder's prompt-shape logic folds at this prompt, and its values do not matter.
FOLDING_PROMPT = {
    "batched_point_coords": np.asarray([[[[180.0, 140.0], [620.0, 760.0]]]], np.float32),
    "batched_point_labels": np.asarray([[[2.0, 3.0]]], np.float32),
    "orig_im_size": np.asarray([1024, 1024], np.int64),
}
# Prompts the decoder check runs on both graphs: (points, point types, (height, width)).
CHECK_PROMPTS = [
    ([(180.0, 140.0), (620.0, 760.0)], ["box_top_left", "box_bottom_right"], (1024, 1024)),
    ([(40.0, 30.0), (600.0, 420.0)], ["box_top_left", "box_bottom_right"], (480, 640)),
    ([(320.0, 240.0)], ["positive"], (480, 640)),
    ([(100.0, 700.0), (500.0, 200.0)], ["positive", "negative"], (900, 600)),
    (
        [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0), (70.0, 80.0), (90.0, 99.0), (5.0, 9.0)],
        ["positive", "negative", "positive", "positive", "negative", "positive"],
        (100, 120),
    ),
]
# The inputs of the authors' files; the decoder's prompt inputs become the folding prompt's constants.
SOURCE_INPUTS = {"image_encoder": ["batched_images"], "prompt_decoder": ["image_embeddings", *FOLDING_PROMPT]}


def _session(model: onnx.ModelProto | Path) -> ort.InferenceSession:
    payload = model.SerializeToString() if isinstance(model, onnx.ModelProto) else str(model)
    return ort.InferenceSession(payload, providers=["CPUExecutionProvider"])


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported EfficientSAM ViT-T graph: {message}")


def _validate_source(source: Path, component_id: str) -> None:
    """The authors' file has the inputs the recipe rewrites and the outputs it keeps."""
    graph = onnx.load(source).graph
    inputs, outputs = [value.name for value in graph.input], {value.name for value in graph.output}
    _require(inputs == SOURCE_INPUTS[component_id], f"{component_id} inputs {inputs}")
    kept = {"image_encoder": {"image_embeddings"}, "prompt_decoder": {"iou_predictions"}}[component_id]
    _require(kept <= outputs, f"{component_id} outputs {sorted(outputs)}")
    if component_id == "prompt_decoder":
        # decoder_graph replaces the Concat that builds the tokens and reads the masks from the /Resize input.
        tokens = [node.op_type for node in graph.node if TOKENS in node.output]
        _require(tokens == ["Concat"], f"{TOKENS} comes from {tokens}, not one Concat")
        resize = [node.op_type for node in graph.node if node.name == "/Resize"]
        _require(resize == ["Resize"], f"/Resize is {resize}, not one Resize")


def _known_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    """Every tensor whose shape shape inference fully knows."""
    inferred = shape_inference.infer_shapes(model).graph
    shapes = {}
    for value in [*inferred.value_info, *inferred.input, *inferred.output]:
        dims = value.type.tensor_type.shape.dim
        if dims and all(dim.HasField("dim_value") for dim in dims):
            shapes[value.name] = [dim.dim_value for dim in dims]
    for item in inferred.initializer:
        shapes[item.name] = list(item.dims)
    return shapes


def _fold(model: onnx.ModelProto, shapes: dict[str, list[int]] | None = None) -> onnx.ModelProto:
    """Fold the graph at fixed shapes. Shape nodes of tensors with a known shape become constants first, so the
    result does not depend on how much the installed onnxsim folds on its own."""
    from onnxsim import simplify  # only the Model Compiler's environment has onnxsim

    folded, valid = simplify(
        model, overwrite_input_shapes=shapes, dynamic_input_shape=False, perform_optimization=False
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded graph")
    for _ in range(8):
        known = _known_shapes(folded)
        replaced = 0
        for node in list(folded.graph.node):
            if node.op_type == "Shape" and node.input[0] in known:
                attributes = {
                    attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in node.attribute
                }
                value = known[node.input[0]][attributes.get("start", 0) : attributes.get("end", None)]
                constant = onnx.helper.make_node(
                    "Constant", [], list(node.output), value=numpy_helper.from_array(np.asarray(value, np.int64))
                )
                folded.graph.node.insert(list(folded.graph.node).index(node), constant)
                folded.graph.node.remove(node)
                replaced += 1
        if not replaced:
            break
        folded, valid = simplify(folded, dynamic_input_shape=False, perform_optimization=False)
        if not valid:
            raise RuntimeError("onnxsim could not validate the folded graph")
    return _drop_unused_constants(folded)


def _drop_unused_constants(model: onnx.ModelProto) -> onnx.ModelProto:
    """Drop the initializers that no node reads; folding keeps the constants of the nodes it folded away."""

    def read(graph: onnx.GraphProto) -> set[str]:
        names = {value.name for value in graph.output}
        for node in graph.node:
            names.update(node.input)
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    names |= read(attribute.g)
        return names

    used = read(model.graph)
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return model


def _remove_leftovers(model: onnx.ModelProto) -> onnx.ModelProto:
    """Inline If nodes with a constant condition, drop Tiles that repeat by ones and Resizes to their input's own shape,
    and drop nodes no output depends on; folding leaves these for the MLA to reject."""
    graph = model.graph
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    inferred = shape_inference.infer_shapes(model).graph
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*inferred.value_info, *inferred.input]
    }
    renames: dict[str, str] = {}
    for node in list(graph.node):
        if node.op_type == "If" and node.input[0] in constants:
            taken = "then_branch" if bool(constants[node.input[0]].reshape(-1)[0]) else "else_branch"
            branch = next(attribute.g for attribute in node.attribute if attribute.name == taken)
            if len(branch.node) != 1 or branch.node[0].op_type != "Identity":
                raise RuntimeError(f"{node.name}: the {taken} is not a single Identity")
            source = branch.node[0].input[0]
            inner = {item.name: item for item in branch.initializer}
            if source in inner:
                value = numpy_helper.to_array(inner[source])
                graph.initializer.append(numpy_helper.from_array(value, node.output[0]))
                constants[node.output[0]] = value
            else:
                renames[node.output[0]] = source
            graph.node.remove(node)
        elif node.op_type == "Tile" and node.input[1] in constants and np.all(constants[node.input[1]] == 1):
            renames[node.output[0]] = node.input[0]
            graph.node.remove(node)
        elif node.op_type == "Resize" and len(node.input) == 4 and node.input[3] in constants:
            if constants[node.input[3]].tolist() == shapes.get(node.input[0]):
                renames[node.output[0]] = node.input[0]
                graph.node.remove(node)
    for node in graph.node:
        for index, name in enumerate(node.input):
            while name in renames:
                name = renames[name]
            node.input[index] = name
    needed = {output.name for output in graph.output}
    for node in reversed(list(graph.node)):
        if any(name in needed for name in node.output):
            needed.update(name for name in node.input if name)
    kept = [node for node in graph.node if any(name in needed for name in node.output)]
    del graph.node[:]
    graph.node.extend(kept)
    return model


def _group_norms_as_pools(model: onnx.ModelProto) -> onnx.ModelProto:
    """Rewrite the upscaling's normalization so the MLA can run it.

    EfficientSAM normalizes all of a feature map's values together (a group norm with one group), exported as
    Reshape to one row, InstanceNormalization, and Reshape back. AFE turns that into one layer norm over a million
    values, which the MLA cannot take. Every channel has the same size, so per-channel GlobalAveragePools averaged over
    the channels give the same mean and variance.
    """
    graph = model.graph
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    producers = {name: node for node in graph.node for name in node.output}
    for norm in [node for node in graph.node if node.op_type == "InstanceNormalization"]:
        flatten = producers[norm.input[0]]
        (restore,) = [node for node in graph.node if norm.output[0] in node.input]
        scale, bias = constants.get(norm.input[1]), constants.get(norm.input[2])
        # The rewrite is exact only when the first Reshape folds every channel into one group: [N, 1, -1].
        grouped = constants.get(flatten.input[1]) if flatten.op_type == "Reshape" else None
        if (
            flatten.op_type != "Reshape"
            or restore.op_type != "Reshape"
            or scale is None
            or bias is None
            or grouped is None
            or grouped.shape != (3,)
            or grouped[1] != 1
            or not np.all(scale == 1)
            or not np.all(bias == 0)
        ):
            raise RuntimeError(f"{norm.name} is not the one-group normalization this recipe rewrites")
        epsilon = next(onnx.helper.get_attribute_value(item) for item in norm.attribute if item.name == "epsilon")
        source, target, prefix = flatten.input[0], restore.output[0], norm.name.replace("/", "_")
        graph.initializer.append(numpy_helper.from_array(np.asarray(epsilon, np.float32), f"{prefix}_epsilon"))
        nodes = [
            onnx.helper.make_node("GlobalAveragePool", [source], [f"{prefix}_channel_means"]),
            onnx.helper.make_node("ReduceMean", [f"{prefix}_channel_means"], [f"{prefix}_mean"], axes=[1], keepdims=1),
            onnx.helper.make_node("Sub", [source, f"{prefix}_mean"], [f"{prefix}_centred"]),
            onnx.helper.make_node("Mul", [f"{prefix}_centred", f"{prefix}_centred"], [f"{prefix}_squares"]),
            onnx.helper.make_node("GlobalAveragePool", [f"{prefix}_squares"], [f"{prefix}_channel_variances"]),
            onnx.helper.make_node(
                "ReduceMean", [f"{prefix}_channel_variances"], [f"{prefix}_variance"], axes=[1], keepdims=1
            ),
            onnx.helper.make_node("Add", [f"{prefix}_variance", f"{prefix}_epsilon"], [f"{prefix}_shifted"]),
            onnx.helper.make_node("Sqrt", [f"{prefix}_shifted"], [f"{prefix}_deviation"]),
            onnx.helper.make_node("Div", [f"{prefix}_centred", f"{prefix}_deviation"], [target]),
        ]
        position = list(graph.node).index(flatten)
        for node in (flatten, norm, restore):
            graph.node.remove(node)
        for offset, node in enumerate(nodes):
            graph.node.insert(position + offset, node)
    return model


def _rename(model: onnx.ModelProto, mapping: dict[str, str]) -> onnx.ModelProto:
    graph = model.graph
    for value in [*graph.input, *graph.output, *graph.value_info]:
        value.name = mapping.get(value.name, value.name)
    for node in graph.node:
        node.input[:] = [mapping.get(name, name) for name in node.input]
        node.output[:] = [mapping.get(name, name) for name in node.output]
    return model


def encoder_graph(source: Path) -> onnx.ModelProto:
    """The encoder at a fixed 1x3x1024x1024 input, checked against the original file."""
    shapes = {name: list(shape) for name, shape in COMPONENT_GRAPHS["image_encoder"]["inputs"].items()}
    model = _fold(_remove_leftovers(_fold(onnx.load(source), shapes)))
    image = np.random.default_rng(0).uniform(0, 1, shapes["batched_images"]).astype(np.float32)
    expected = _session(source).run(None, {"batched_images": image})[0]
    actual = _session(model).run(None, {"batched_images": image})[0]
    if actual.shape != expected.shape or np.abs(actual - expected).max() > 1e-3:
        raise RuntimeError(f"the folded encoder differs from the original: {np.abs(actual - expected).max()}")
    onnx.checker.check_model(model)
    return model


def positional_encoding(coords: np.ndarray, gaussian: np.ndarray) -> np.ndarray:
    """EfficientSAM's point encoding of normalized coordinates: sin and cos of 2*pi*((2c - 1) @ G)."""
    projected = 2 * np.pi * ((2 * coords - 1) @ gaussian)
    return np.concatenate([np.sin(projected), np.cos(projected)], -1)


def _original_decoder(source: Path, extra_outputs: tuple[str, ...] = ()) -> tuple[ort.InferenceSession, str]:
    model = onnx.load(source)
    low_res = next(node for node in model.graph.node if node.name == "/Resize").input[0]
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in (low_res, *extra_outputs))
    return _session(model), low_res


def _original_decode(
    session: ort.InferenceSession,
    embeddings: np.ndarray,
    points: list[tuple[float, float]],
    types: list[str],
    size: tuple[int, int],
) -> dict[str, np.ndarray]:
    """The original decoder's outputs for a prompt; it takes labels -1 to 3 for padding, negative, positive and the
    two box corners, and pads the prompt itself."""
    feeds = {
        "image_embeddings": embeddings,
        "batched_point_coords": np.asarray([[points]], np.float32),
        "batched_point_labels": np.asarray([[[POINT_TYPES.index(kind) - 1.0 for kind in types]]], np.float32),
        "orig_im_size": np.asarray(size, np.int64),
    }
    return dict(zip([output.name for output in session.get_outputs()], session.run(None, feeds)))


def prompt_constants(source: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The point-encoding matrix, the decoder's output tokens, and each point type's embedding.

    The export folds the type embeddings into constants, so they are read back from the tokens it builds: for each
    point type, a token row minus the point encoding of its point.
    """
    gaussian = next(
        numpy_helper.to_array(item)
        for item in onnx.load(source).graph.initializer
        if item.name.endswith("positional_encoding_gaussian_matrix")
    )
    session, _ = _original_decoder(source, (TOKENS,))
    embeddings = np.zeros(COMPONENT_GRAPHS["prompt_decoder"]["inputs"]["image_embeddings"], np.float32)
    point, size = (300.0, 200.0), (1024, 1024)
    table: dict[int, np.ndarray] = {}
    output_tokens = None
    for index, kind in enumerate(POINT_TYPES[1:], start=1):
        tokens = _original_decode(session, embeddings, [point], [kind], size)[TOKENS][0]
        encoding = positional_encoding(prompt_inputs([point], [kind], size)["points"][0, :, :2], gaussian)
        table[index] = tokens[OUTPUT_TOKENS] - encoding[0]
        table[0] = tokens[OUTPUT_TOKENS + 1] - encoding[1]  # the first padding row
        output_tokens = tokens[:OUTPUT_TOKENS]
    return gaussian, output_tokens, np.stack([table[index] for index in range(len(POINT_TYPES))])


def decoder_graph(source: Path) -> onnx.ModelProto:
    """The prompt decoder as a static graph on (image_embeddings, points), checked against the original file on
    several prompts."""
    gaussian, output_tokens, table = prompt_constants(source)
    model = onnx.load(source)
    graph = model.graph
    low_res = next(node for node in graph.node if node.name == "/Resize").input[0]
    # The tokens become an input and the prompt inputs constants, so only the mask decoder remains after folding.
    graph.node.remove(next(node for node in graph.node if TOKENS in node.output))
    tokens_shape = [1, OUTPUT_TOKENS + MAX_POINTS, output_tokens.shape[1]]
    graph.input.append(onnx.helper.make_tensor_value_info(TOKENS, onnx.TensorProto.FLOAT, tokens_shape))
    kept = [value for value in graph.input if value.name not in FOLDING_PROMPT]
    del graph.input[:]
    graph.input.extend(kept)
    graph.initializer.extend(numpy_helper.from_array(value, name) for name, value in FOLDING_PROMPT.items())
    outputs = [value for value in graph.output if value.name == "iou_predictions"]
    masks = onnx.helper.make_tensor_value_info(
        low_res, onnx.TensorProto.FLOAT, list(COMPONENT_GRAPHS["prompt_decoder"]["outputs"]["low_res_masks"])
    )
    del graph.output[:]
    graph.output.extend([*outputs, masks])
    shapes = {
        "image_embeddings": list(COMPONENT_GRAPHS["prompt_decoder"]["inputs"]["image_embeddings"]),
        TOKENS: tokens_shape,
    }
    model = _fold(_remove_leftovers(_fold(_remove_leftovers(_fold(model, shapes)))))
    model = _rename(_group_norms_as_pools(model), {TOKENS: "tokens", low_res: "low_res_masks"})

    # The prompt encoding, in front of the mask decoder. Constant MatMuls read each points row's coordinates and its
    # type's embedding; the other columns meet zero rows.
    graph = model.graph
    prompt_nodes = [
        onnx.helper.make_node("MatMul", ["points", "prompt_coordinate_columns"], ["prompt_coords"]),
        onnx.helper.make_node("Mul", ["prompt_coords", "prompt_two"], ["prompt_doubled"]),
        onnx.helper.make_node("Sub", ["prompt_doubled", "prompt_one"], ["prompt_centred"]),
        onnx.helper.make_node("MatMul", ["prompt_centred", "prompt_gaussian"], ["prompt_projected"]),
        onnx.helper.make_node("Mul", ["prompt_projected", "prompt_two_pi"], ["prompt_angles"]),
        onnx.helper.make_node("Sin", ["prompt_angles"], ["prompt_sin"]),
        onnx.helper.make_node("Cos", ["prompt_angles"], ["prompt_cos"]),
        onnx.helper.make_node("Concat", ["prompt_sin", "prompt_cos"], ["prompt_encoding"], axis=-1),
        onnx.helper.make_node("MatMul", ["points", "prompt_type_embeddings"], ["prompt_type_rows"]),
        onnx.helper.make_node("Add", ["prompt_encoding", "prompt_type_rows"], ["prompt_rows"]),
        onnx.helper.make_node("Concat", ["prompt_output_tokens", "prompt_rows"], ["tokens"], axis=1),
    ]
    coordinate_columns = np.zeros((POINT_COLUMNS, 2), np.float32)
    coordinate_columns[0, 0] = coordinate_columns[1, 1] = 1.0
    type_embeddings = np.zeros((POINT_COLUMNS, table.shape[1]), np.float32)
    type_embeddings[2 : 2 + len(POINT_TYPES)] = table
    graph.initializer.extend(
        [
            numpy_helper.from_array(coordinate_columns, "prompt_coordinate_columns"),
            numpy_helper.from_array(np.asarray(2.0, np.float32), "prompt_two"),
            numpy_helper.from_array(np.asarray(1.0, np.float32), "prompt_one"),
            numpy_helper.from_array(np.asarray(2 * np.pi, np.float32), "prompt_two_pi"),
            numpy_helper.from_array(gaussian.astype(np.float32), "prompt_gaussian"),
            numpy_helper.from_array(type_embeddings, "prompt_type_embeddings"),
            numpy_helper.from_array(output_tokens[None].astype(np.float32), "prompt_output_tokens"),
        ]
    )
    inputs = [value for value in graph.input if value.name != "tokens"]
    inputs.append(
        onnx.helper.make_tensor_value_info(
            "points", onnx.TensorProto.FLOAT, list(COMPONENT_GRAPHS["prompt_decoder"]["inputs"]["points"])
        )
    )
    del graph.input[:]
    graph.input.extend(inputs)
    nodes = [*prompt_nodes, *graph.node]
    del graph.node[:]
    graph.node.extend(nodes)
    model = _fold(model)
    onnx.checker.check_model(model)
    _check_decoder(source, model)
    return model


def _check_decoder(source: Path, model: onnx.ModelProto) -> None:
    """The static decoder gives the original's masks and scores on every check prompt."""
    original, low_res = _original_decoder(source)
    static = _session(model)
    names = [output.name for output in static.get_outputs()]
    embeddings = np.random.default_rng(1).normal(0, 1, COMPONENT_GRAPHS["prompt_decoder"]["inputs"]["image_embeddings"])
    embeddings = embeddings.astype(np.float32)
    for points, types, size in CHECK_PROMPTS:
        expected = _original_decode(original, embeddings, points, types, size)
        actual = dict(
            zip(names, static.run(None, {"image_embeddings": embeddings, **prompt_inputs(points, types, size)}))
        )
        for name, reference in (("low_res_masks", expected[low_res]), ("iou_predictions", expected["iou_predictions"])):
            # Relative to the output's range: the rewritten normalization sums in a different order than the original.
            difference = float(np.abs(actual[name] - reference).max()) / max(1.0, float(np.abs(reference).max()))
            if actual[name].shape != reference.shape or difference > 1e-3:
                raise RuntimeError(
                    f"the static decoder's {name} differs from the original for {types}: {difference:.2e}"
                )
            logging.info("decoder check %s %s: max difference %.2e of the output's range", types, name, difference)


def graph_paths(directory: Path) -> dict[str, Path]:
    return {component_id: directory / f"{component_id}.onnx" for component_id in COMPONENT_IDS}


def prepare_model(source: Path, output_dir: Path) -> dict[str, Path]:
    """Write the static encoder and decoder graphs; source is the encoder file, with the decoder file beside it."""
    sources = {component_id: source.parent / name for component_id, name in SOURCE_FILES.items()}
    for component_id, path in sources.items():
        _validate_source(path, component_id)
    paths = graph_paths(output_dir)
    output_dir.mkdir(parents=True)
    onnx.save(encoder_graph(sources["image_encoder"]), paths["image_encoder"])
    onnx.save(decoder_graph(sources["prompt_decoder"]), paths["prompt_decoder"])
    return paths
