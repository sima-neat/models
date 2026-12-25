"""Turn BlueV3's guided Euler step into one rank-four velocity prediction and decode fixed-size PCM frames.

The two text models stay on the CPU at their natural length. Only their attention Einsums become MatMuls.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from runtime_inputs import ROPE_TABLE_KEY
from vector_contract import COMPILED_INPUT_SHAPES, COMPILED_OUTPUT_SHAPES, LATENT_CHANNELS, MAX_SEQUENCE_LENGTH

DENOISING_STEPS = 8
LATENT_LENGTH = MAX_SEQUENCE_LENGTH
PCM_PER_FRAME = 512
EXPANDED_LENGTH = LATENT_LENGTH * 6
VECTOR_INPUTS = {
    "noisy_latent": ("B", 144, "T_lat"),
    "text_emb": ("B", 256, "T_text"),
    "style_ttl": ("B", 50, 256),
    "latent_mask": ("B", 1, "T_lat"),
    "text_mask": ("B", 1, "T_text"),
    "current_step": ("B",),
    "total_step": ("B",),
    "cfg_scale": (1,),
}
VOCODER_INPUTS = {"latent": (1, LATENT_CHANNELS, 1, LATENT_LENGTH)}
VOCODER_OUTPUTS = {"wav_frames": (1, PCM_PER_FRAME, 1, EXPANDED_LENGTH)}


def _require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported BlueV3 graph: {message}")


def _check_shapes(values, expected):
    actual = {}
    for value in values:
        tensor = value.type.tensor_type
        _require(tensor.elem_type == TensorProto.FLOAT, f"expected float32 for {value.name}")
        actual[value.name] = tuple(dim.dim_value or dim.dim_param for dim in tensor.shape.dim)
    _require(actual == expected, f"expected {expected}, found {actual}")


def _values(shapes):
    return [helper.make_tensor_value_info(name, TensorProto.FLOAT, dims) for name, dims in shapes.items()]


def _save(model, path):
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    onnx.checker.check_model(model, full_check=True)
    for value in model.graph.value_info:
        dims = value.type.tensor_type.shape.dim
        _require(len(dims) == 4 and all(dim.dim_value for dim in dims), f"expected static rank four for {value.name}")
    onnx.save(model, path)


class VectorField:
    """Rewire the pinned ONNX layers in NCHW order. Each call computes one guidance branch.

    Time and rotary encodings move to the host. Text and style attention keep each head on the height axis
    so an Einsum can reduce channels without a batch transpose. Only LayerNorm uses channels last.
    """

    def __init__(self, source):
        self.layers = {node.name: node for node in source.graph.node}
        self.weights = {value.name: numpy_helper.to_array(value) for value in source.graph.initializer}
        self.nodes = []
        self.initializers = []
        self.opsets = source.opset_import
        self.ir_version = source.ir_version

    def layer(self, path, op):
        name = f"/vf/{path}/{op}"
        node = self.layers.get(name)
        _require(node is not None and node.op_type == op, f"expected {op} at {name}")
        return node

    def constant(self, name, value):
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(self, name, op, *inputs, **attributes):
        self.nodes.append(helper.make_node(op, inputs, [name], name=name, **attributes))
        return name

    def split(self, name, value, count, width, axis):
        sizes = self.constant(f"{name}/sizes", [width] * count)
        outputs = [f"{name}/{index}" for index in range(count)]
        self.nodes.append(helper.make_node("Split", [value, sizes], outputs, name=name, axis=axis))
        return outputs

    def slice(self, name, value, start, end, axis):
        starts = self.constant(f"{name}/start", [start])
        ends = self.constant(f"{name}/end", [end])
        axes = self.constant(f"{name}/axis", [axis])
        return self.node(name, "Slice", value, starts, ends, axes)

    def runtime_data(self):
        # Both latent and text attention normalize positions by their own valid length.
        theta = self.weights["vf.main_blocks.3.attn.theta"]
        positions = self.weights["vf.main_blocks.3.attn.increments"][:, :LATENT_LENGTH].astype(np.float32)
        lengths = np.arange(1, LATENT_LENGTH + 1, dtype=np.float32)[:, None, None]
        angles = positions / lengths * theta
        rope = np.concatenate([np.sin(angles), np.cos(angles)], axis=2).transpose(0, 2, 1)
        time = self.layers["/vf/time_encoder/sinusoidal/Constant_2"]
        _require(time.op_type == "Constant", "expected the sinusoidal time frequencies")
        return {
            ROPE_TABLE_KEY: np.ascontiguousarray(rope[:, None, :, None, :]),
            "time_frequencies": numpy_helper.to_array(time.attribute[0].t).reshape(32),
            "conditional_style_key": self.weights["tile"],
            "unconditional_text": self.weights["u_text"],
            "unconditional_style_value": self.weights["u_ref"],
            "unconditional_style_key": self.weights["u_key"],
        }

    def convolution(self, path, value):
        conv = self.layer(path, "Conv")
        attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
        kernel = self.weights[conv.input[1]]
        weights = self.constant(conv.input[1], kernel[:, :, None, :])
        bias = [self.constant(key, self.weights[key]) for key in conv.input[2:]]
        return self.node(
            path,
            "Conv",
            value,
            weights,
            *bias,
            kernel_shape=[1, kernel.shape[-1]],
            group=attrs["group"],
            dilations=[1, *attrs["dilations"]],
            strides=[1, 1],
            pads=[0] * 4,
        )

    def projection(self, path, value, op):
        linear = self.layer(path, op)
        weights = self.weights[linear.input[1]]
        if op == "MatMul":
            weights = weights.T
            bias = self.layer(path, "Add").input[0]
        else:
            bias = linear.input[2]
        kernel = self.constant(path + "/weights", weights[:, :, None, None])
        return self.node(path, "Conv", value, kernel, self.constant(bias, self.weights[bias]), kernel_shape=[1, 1])

    def time_projections(self):
        value = self.projection("time_encoder/mlp/mlp.0/linear", "time_sinusoidal", "Gemm")
        softplus = self.node("time/softplus", "Softplus", value)
        mish = self.node("time/mish", "Mul", value, self.node("time/tanh", "Tanh", softplus))
        encoded = self.projection("time_encoder/mlp/mlp.2/linear", mish, "Gemm")
        # All four projections read the same time embedding. Stack their filters for a single pointwise Conv.
        layers = [self.layer(f"main_blocks.{i}/linear/linear", "Gemm") for i in (1, 7, 13, 19)]
        weights = np.concatenate([self.weights[layer.input[1]] for layer in layers])
        bias = np.concatenate([self.weights[layer.input[2]] for layer in layers])
        features = self.node(
            "time/projections",
            "Conv",
            encoded,
            self.constant("time/weights", weights[:, :, None, None]),
            self.constant("time/bias", bias),
            kernel_shape=[1, 1],
        )
        return self.split("time/blocks", features, 4, 512, axis=1)

    def normalize(self, path, value):
        norm = self.layer(path + "/norm/norm", "LayerNormalization")
        params = [self.constant(key, self.weights[key]) for key in norm.input[1:]]
        nhwc = self.node(path + "/channels_last", "Transpose", value, perm=[0, 2, 3, 1])
        result = self.node(path + "/norm", "LayerNormalization", nhwc, *params, axis=-1, epsilon=1e-6)
        return self.node(path + "/channels_first", "Transpose", result, perm=[0, 3, 1, 2])

    def pad(self, path, value, width):
        # GatherElements reads the last valid frame for the padded tail. The mask difference selects
        # that frame even when its index varies between sentences.
        self.layer(path, "GatherElements")
        self.layer(path, "Pad")
        weighted = self.node(path + "/boundary", "Mul", value, "last_frame")
        last = self.node(path + "/last", "ReduceSum", weighted, "time_axis", keepdims=1)
        delta = self.node(path + "/delta", "Sub", last, value)
        tail = self.node(path + "/tail", "Mul", "invalid", delta)
        filled = self.node(path + "/filled", "Add", value, tail)

        # Static constant padding stays on the accelerator. Add the replicated edges at the two margins.
        first = self.slice(path + "/left", filled, 0, 1, axis=3)
        final = self.slice(path + "/right", filled, LATENT_LENGTH - 1, LATENT_LENGTH, axis=3)
        sizes = self.constant(path + "/pads", [0, 0, 0, width] * 2)
        padded = self.node(path + "/zeros", "Pad", filled, sizes, mode="constant")
        basis = np.zeros((1, 1, 1, LATENT_LENGTH + 2 * width), np.float32)
        basis[..., :width] = 1.0
        left = self.node(path + "/prefix", "Mul", first, self.constant(path + "/left_mask", basis))
        right = self.node(path + "/suffix", "Mul", final, self.constant(path + "/right_mask", basis[..., ::-1]))
        start = self.node(path + "/start", "Add", padded, left)
        return self.node(path + "/padded", "Add", start, right)

    def convnext(self, path, value):
        conv = self.layer(path + "/dwconv", "Conv")
        dilation = next(a.ints[0] for a in conv.attribute if a.name == "dilations")
        residual = self.node(path + "/input", "Mul", value, "latent_mask")
        padded = self.pad(path, residual, 2 * dilation)
        spatial = self.convolution(path + "/dwconv", padded)
        masked = self.node(path + "/masked", "Mul", spatial, "latent_mask")
        expanded = self.convolution(path + "/pwconv1", self.normalize(path, masked))
        scaled = self.node(path + "/scaled", "Div", expanded, "sqrt_two")
        erf = self.node(path + "/erf", "Erf", scaled)
        shift = self.node(path + "/shift", "Add", erf, "one")
        product = self.node(path + "/product", "Mul", expanded, shift)
        gelu = self.node(path + "/gelu", "Mul", product, "half")
        projected = self.convolution(path + "/pwconv2", gelu)
        gamma = self.weights["vf." + path.replace("/", ".") + ".gamma"]
        scale = self.constant(path + "/gamma", gamma.reshape(1, 512, 1, 1))
        update = self.node(path + "/update", "Mul", scale, projected)
        result = self.node(path + "/residual", "Add", residual, update)
        return self.node(path, "Mul", result, "latent_mask")

    def rotary(self, path, value, sin, cos):
        first = self.slice(path + "/first", value, 0, 32, axis=1)
        second = self.slice(path + "/second", value, 32, 64, axis=1)
        real = self.node(
            path + "/real",
            "Sub",
            self.node(path + "/ac", "Mul", first, cos),
            self.node(path + "/bs", "Mul", second, sin),
        )
        imag = self.node(
            path + "/imag",
            "Add",
            self.node(path + "/as", "Mul", first, sin),
            self.node(path + "/bc", "Mul", second, cos),
        )
        return self.node(path, "Concat", real, imag, axis=1)

    def heads(self, path, value, count, width):
        projected = self.projection(path + "/linear", value, "MatMul")
        pieces = self.split(path + "/split", projected, count, width, axis=1)
        return self.node(path, "Concat", *pieces, axis=2)

    def attention(self, path, value, *, text):
        residual = self.node(path + "/input", "Mul", value, "latent_mask")
        layer = path + ("/attn" if text else "/attention")
        count, width = (8, 64) if text else (2, 128)
        query = self.heads(layer + "/W_query", residual, count, width)
        key = self.heads(layer + "/W_key", "text_emb" if text else "style_key", count, width)
        values = self.heads(layer + "/W_value", "text_emb" if text else "style_ttl", count, width)
        if text:
            query = self.rotary(path + "/query", query, *self.rope[:2])
            key = self.rotary(path + "/key", key, *self.rope[2:])
        else:
            key = self.node(path + "/key", "Tanh", key)
        scores = self.node(path + "/scores", "Einsum", query, key, equation="nchw,nchq->nqhw")
        logits = self.node(path + "/scaled", "Div", scores, "attention_scale")
        if text:
            padding = self.node(path + "/padding", "Sub", "one", "text_mask")
            bias = self.node(path + "/bias", "Mul", padding, "negative")
            logits = self.node(path + "/masked", "Add", logits, bias)
        weights = self.node(path + "/weights", "Softmax", logits, axis=1)
        context = self.node(path + "/context", "Einsum", weights, values, equation="nchw,nqhc->nqhw")
        heads = self.split(path + "/heads", context, count, 1, axis=2)
        merged = self.node(path + "/merged", "Concat", *heads, axis=1)
        projected = self.projection(layer + "/out_fc/linear", merged, "MatMul")
        update = self.node(path + "/update", "Mul", projected, "latent_mask")
        result = self.node(path + "/residual", "Add", update, residual)
        return self.node(path, "Mul", self.normalize(path, result), "latent_mask")

    def shared_inputs(self):
        self.constant("time_axis", [3])
        self.constant("zero", np.zeros((1, 1, 1, 1), np.float32))
        for name, value in (
            ("one", 1),
            ("sqrt_two", np.sqrt(2)),
            ("half", 0.5),
            ("negative", np.finfo(np.float32).min),
            ("attention_scale", 16),
        ):
            self.constant(name, np.float32(value))
        shifted = self.slice("shift", "latent_mask", 1, LATENT_LENGTH, axis=3)
        self.node("next_mask", "Concat", shifted, "zero", axis=3)
        self.node("last_frame", "Sub", "latent_mask", "next_mask")
        self.node("invalid", "Sub", self.constant("mask_one", np.ones((1, 1, 1, 1), np.float32)), "latent_mask")

    def graph(self):
        self.rope = self.split("rotary", "rope_tables", 4, 32, axis=1)
        self.shared_inputs()
        times = self.time_projections()
        value = self.node("input", "Mul", self.convolution("proj_in/net", "noisy_latent"), "latent_mask")
        for stage, time in enumerate(times):
            index = 6 * stage
            for block in range(4):
                value = self.convnext(f"main_blocks.{index}/convnext.{block}", value)
            addition = self.node(f"time_add_{index}", "Add", value, time)
            value = self.node(f"time_mask_{index}", "Mul", addition, "latent_mask")
            value = self.convnext(f"main_blocks.{index + 2}/convnext.0", value)
            value = self.attention(f"main_blocks.{index + 3}", value, text=True)
            value = self.convnext(f"main_blocks.{index + 4}/convnext.0", value)
            value = self.attention(f"main_blocks.{index + 5}", value, text=False)
        for block in range(4):
            value = self.convnext(f"last_convnext/convnext.{block}", value)
        self.node("velocity", "Mul", self.convolution("proj_out/net", value), "latent_mask")
        graph = helper.make_graph(
            self.nodes,
            "blue_v3_velocity",
            _values(COMPILED_INPUT_SHAPES),
            _values(COMPILED_OUTPUT_SHAPES),
            self.initializers,
        )
        return helper.make_model(graph, opset_imports=self.opsets, ir_version=self.ir_version)


def _lift_conv(node, weights):
    kernel = weights[node.input[1]]
    value = numpy_helper.to_array(kernel)
    _require(value.ndim == 3, f"expected Conv1D weights at {node.name}")
    # DepthToSpace leaves six rows after the 144-channel affine. Fold them into the first kernel.
    if node.name == "/voc/embed/net/Conv":
        _require(value.shape[1:] == (24, 7), f"unexpected embedding filter {value.shape}")
        value = value.reshape(value.shape[0], 4, 6, 7)
    else:
        value = value[:, :, None, :]
    kernel.CopyFrom(numpy_helper.from_array(value, kernel.name))
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    _require(attrs["pads"] == [0, 0], f"expected unpadded Conv at {node.name}")
    return helper.make_node(
        "Conv",
        node.input,
        node.output,
        name=node.name,
        group=attrs["group"],
        kernel_shape=list(value.shape[2:]),
        dilations=[1, *attrs["dilations"]],
        strides=[1, *attrs["strides"]],
        pads=[0] * 4,
    )


def _causal_pad(node, weights):
    mode = next(a.s for a in node.attribute if a.name == "mode")
    pads = numpy_helper.to_array(weights[node.input[1]])
    _require(
        mode == b"edge" and pads.shape == (6,) and not pads[[0, 1, 3, 4, 5]].any(),
        f"expected left edge padding at {node.name}",
    )
    # All twelve pads are causal. Repeating the first frame preserves the exact boundary samples.
    first = node.name + "/first"
    return [
        helper.make_node("Slice", [node.input[0], "start", "end", "axis", "step"], [first], name=first),
        helper.make_node(
            "Concat", [first] * int(pads[2]) + [node.input[0]], node.output, name=node.name + "/repeat", axis=3
        ),
    ]


def _vocoder(source):
    from onnxsim import simplify

    _check_shapes(source.graph.input, {"latent": ("B", 144, "T_lat")})
    _check_shapes(source.graph.output, {"waveform": ("B", "T_wav")})
    model, ok = simplify(source, check_n=0, overwrite_input_shapes={"latent": [1, LATENT_CHANNELS, LATENT_LENGTH]})
    _require(ok, "could not simplify the fixed vocoder")
    weights = {item.name: item for item in model.graph.initializer}
    for key in ("std", "mean"):
        value = numpy_helper.to_array(weights[key]).reshape(1, LATENT_CHANNELS, 1, 1)
        weights[key].CopyFrom(numpy_helper.from_array(value, key))
    for key, tensor in weights.items():
        if key.endswith(".gamma"):
            value = numpy_helper.to_array(tensor).reshape(1, 512, 1, 1)
            tensor.CopyFrom(numpy_helper.from_array(value, key))
    for key, value in (("start", 0), ("end", 1), ("axis", 3), ("step", 1)):
        weights[key] = numpy_helper.from_array(np.array([value], np.int64), key)

    # Replace the temporal shuffle with DepthToSpace. Omit the final flatten because the compiler
    # returns HWC data, already ordered as consecutive groups of 512 samples.
    replaced = {
        "/Reshape": "Reshape",
        "/Transpose": "Transpose",
        "/Reshape_1": "Reshape",
        "/voc/head/Transpose": "Transpose",
        "/Reshape_2": "Reshape",
    }
    nodes = []
    for node in model.graph.node:
        if node.name in replaced:
            _require(node.op_type == replaced.pop(node.name), f"unexpected operator at {node.name}")
            continue
        if node.name == "/Add":
            _require(node.op_type == "Add", "expected vocoder denormalization")
            nodes.append(node)
            nodes.append(
                helper.make_node("DepthToSpace", node.output, ["expanded"], name="expand", blocksize=6, mode="CRD")
            )
        elif node.op_type == "Pad":
            if node.name == "/voc/embed/net/Pad":
                node.input[0] = "expanded"
            nodes.extend(_causal_pad(node, weights))
        elif node.op_type == "Conv":
            if node.name == "/voc/head/layer2/Conv":
                node.output[0] = "wav_frames"
            nodes.append(_lift_conv(node, weights))
        elif node.op_type == "Transpose":
            _require(list(node.attribute[0].ints) == [0, 2, 1], f"unexpected transpose at {node.name}")
            nodes.append(helper.make_node("Transpose", node.input, node.output, name=node.name, perm=[0, 3, 2, 1]))
        else:
            nodes.append(node)
    _require(not replaced, f"missing vocoder shuffle or flatten nodes: {list(replaced)}")
    used = {value for node in nodes for value in node.input}
    graph = helper.make_graph(
        nodes,
        "blue_v3_vocoder",
        _values(VOCODER_INPUTS),
        _values(VOCODER_OUTPUTS),
        [tensor for name, tensor in weights.items() if name in used],
    )
    return helper.make_model(graph, opset_imports=source.opset_import, ir_version=source.ir_version)


def _vector(source, output, tables):
    _check_shapes(source.graph.input, VECTOR_INPUTS)
    _check_shapes(source.graph.output, {"denoised_latent": ("B", 144, "T_lat")})
    field = VectorField(source)
    np.savez(tables, **field.runtime_data())
    _save(field.graph(), output)


def _text_model(source, attention_layers):
    """Replace the relative-position Einsums, which ONNX Runtime runs slowly on the DevKit's Arm cores.

    With q the query position and k the key position, bhqd,qkd->bhqk is a MatMul of [b, q, h, d] and [q, d, k],
    and bhqk,qkd->bhqd is a MatMul of [b, q, h, k] and [q, k, d]. ONNX Runtime 1.29.0 on a Modalix DevKit
    returns the same bits. On four threads the text encoder takes 120 ms instead of 185 ms.
    """
    nodes = []
    replaced = []
    for node in source.graph.node:
        if node.op_type != "Einsum":
            nodes.append(node)
            continue

        equation = helper.get_attribute_value(node.attribute[0]).decode()
        _require(equation in ("bhld,ljd->bhlj", "bhlj,ljd->bhld"), f"unexpected Einsum {equation} at {node.name}")
        value, table = node.input
        if equation == "bhld,ljd->bhlj":
            nodes.append(
                helper.make_node("Transpose", [table], [node.name + "/table"], node.name + "/table", perm=[0, 2, 1])
            )
            table = node.name + "/table"
        swapped, product = node.name + "/swapped", node.name + "/product"
        nodes += [
            helper.make_node("Transpose", [value], [swapped], swapped, perm=[0, 2, 1, 3]),
            helper.make_node("MatMul", [swapped, table], [product], product),
            helper.make_node("Transpose", [product], node.output, node.name + "/restored", perm=[0, 2, 1, 3]),
        ]
        replaced.append(equation)

    _require(
        len(replaced) == 2 * attention_layers and len(set(replaced)) == 2,
        f"expected two Einsums in each of {attention_layers} attention layers, found {replaced}",
    )
    del source.graph.node[:]
    source.graph.node.extend(nodes)
    onnx.checker.check_model(source, full_check=True)
    return source


def prepare_model(source, output_dir):
    """Write the rewritten estimator, vocoder, runtime tables, duration predictor and text encoder."""
    vector, vocoder, duration, encoder = source
    output_dir.mkdir(parents=True, exist_ok=False)
    derived_vector = output_dir / "velocity.onnx"
    derived_vocoder = output_dir / "decoder.onnx"
    tables = output_dir / "tables.npz"
    _vector(onnx.load(vector), derived_vector, tables)
    _save(_vocoder(onnx.load(vocoder)), derived_vocoder)
    derived_duration = output_dir / "duration.onnx"
    derived_encoder = output_dir / "encoder.onnx"
    onnx.save(_text_model(onnx.load(duration), attention_layers=2), derived_duration)
    onnx.save(_text_model(onnx.load(encoder), attention_layers=4), derived_encoder)
    return derived_vector, derived_vocoder, tables, derived_duration, derived_encoder
