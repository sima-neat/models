from __future__ import annotations

import io
import json
import math
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
from model_registry.artifact import validate_compile_outputs
from model_registry.compile_script import component_parameters
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError
from model_registry.fingerprints import _compile_input_files
from model_registry.model import load_model as load_metadata
from model_registry.runtime_files import read_runtime_files
from onnx import TensorProto, helper, numpy_helper

OPSET = onnx_opset_version()
# Chunk profiles small enough to export in seconds, each with a 4-frame attention memory: the 1-frame chunks this
# model ships, and 2-frame chunks, whose frames each read their own relative positions.
TINY_PARAMETERS = [
    pytest.param({"precision": "w8a16", "chunk_ms": 80, "lookahead": 0}, id="1-frame chunks"),
    pytest.param({"precision": "w8a16", "chunk_ms": 160, "lookahead": 1}, id="2-frame chunks"),
]
TINY_PROCESSOR = {
    "feature_extractor": {
        "feature_size": 16,
        "sampling_rate": 16000,
        "hop_length": 160,
        "n_fft": 512,
        "win_length": 400,
        "preemphasis": 0.97,
    },
    "supported_num_lookahead_tokens": [0, 1],
}
# Float32 rounding between the rewritten and the upstream order of operations, on values of about 1.
TOLERANCE = 1e-5


def _checkpoint_config(model_dir: Path) -> tuple[SimpleNamespace, dict[str, Any]]:
    """The pinned checkpoint's configuration, as surgery.chunk_sizes reads it from transformers."""
    document = json.loads((model_dir / "tests/fixtures/checkpoint_config.json").read_text(encoding="utf-8"))
    encoder = SimpleNamespace(**document["config"]["encoder_config"])
    return SimpleNamespace(**{**document["config"], "encoder_config": encoder}), document["processor_config"]


def test_each_declared_profile_gives_the_shipped_encoder_interface(
    model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    config, processor_config = _checkpoint_config(model_dir)

    for profile in load_metadata(model_dir)["build_profiles"]:
        parameters = component_parameters(model_dir, profile["id"], "model")
        sizes = surgery.chunk_sizes(parameters, config, processor_config)

        inputs, outputs = sizes.encoder_inputs(), sizes.encoder_outputs()
        assert (sizes.chunk_frames, sizes.history_frames) == (1, 56)
        assert (sizes.first_mel_frames, sizes.mel_frames) == (1, 8)
        assert sizes.first_chunk_zero_mask_rows == [0, 1, 2, 32]
        assert list(inputs.items())[:9] == [
            ("features", (1, 8, 128)),
            ("sub0", (1, 1, 1, 136)),
            ("sub1", (1, 256, 1, 68)),
            ("sub2", (1, 256, 1, 36)),
            ("subsampling_mask", (1, 1, 48, 1)),
            ("b00/keys", (1, 128, 8, 56)),
            ("b00/values", (1, 128, 8, 56)),
            ("b00/conv", (1, 1024, 8)),
            ("attention_bias", (1, 1, 1, 64)),
        ]
        assert list(inputs)[-2:] == ["b23/conv", "language_one_hot"] and inputs["language_one_hot"] == (1, 1, 128)
        assert (len(inputs), len(outputs)) == (79, 75)
        assert list(outputs.items())[:2] == [("encoded", (1, 1, 640)), ("sub/next_sub1", (1, 256, 1, 68))]
        assert all(outputs[output] == inputs[name] for output, name in sizes.state_feedback().items())


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("valid", None),
        ("untrained lookahead", "lookahead 5 is not one of the trained lookaheads"),
        ("chunk of another length", "chunk_ms 160 is not lookahead 0 plus one frame"),
        ("other subsampling", "subsampling factor, kernel and stride"),
        ("attention biases", "attention projections have biases"),
        ("memory of a partial chunk", "58 cached frames are not a whole number of 4-frame chunks"),
        ("more mel bins", "mel bins do not fit sub0"),
    ],
)
def test_chunk_sizes_rejects_what_the_rewrites_do_not_support(
    model_dir: Path, load_script: Callable[[str], ModuleType], case: str, message: str | None
) -> None:
    surgery = load_script("surgery")
    config, processor_config = _checkpoint_config(model_dir)
    parameters = {"precision": "w8a16", "chunk_ms": 80, "lookahead": 0}
    if case == "untrained lookahead":
        parameters.update(lookahead=5, chunk_ms=480)
    elif case == "chunk of another length":
        parameters["chunk_ms"] = 160
    elif case == "other subsampling":
        config.encoder_config.subsampling_factor = 4
    elif case == "attention biases":
        config.encoder_config.attention_bias = True
    elif case == "memory of a partial chunk":
        # Any memory holds a whole number of 1-frame chunks, so this case needs the 4-frame chunks of lookahead 3.
        parameters.update(lookahead=3, chunk_ms=320)
        config.encoder_config.sliding_window = 59
    elif case == "more mel bins":
        config.encoder_config.num_mel_bins = processor_config["feature_extractor"]["feature_size"] = 160

    if message is None:
        assert surgery.chunk_sizes(parameters, config, processor_config).lookahead == 0
    else:
        with pytest.raises(ValueError, match=f"Unsupported Nemotron checkpoint: .*{message}"):
            surgery.chunk_sizes(parameters, config, processor_config)


def _tiny_model() -> Any:
    """A randomly initialized upstream model with two blocks, small enough to trace in seconds."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Nemotron3_5AsrConfig(
        encoder_config={
            "model_type": "nemotron_asr_streaming_encoder",
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "num_mel_bins": 16,
            "subsampling_conv_channels": 4,
            "sliding_window": 5,
            "attention_bias": False,
            "convolution_bias": True,
            "scale_input": True,
        },
        decoder_hidden_size=8,
        num_decoder_layers=2,
        vocab_size=11,
        blank_token_id=10,
        num_prompts=4,
        prompt_intermediate_size=12,
        default_prompt_id=1,
    )
    model = transformers.Nemotron3_5AsrForRNNT(config).eval()
    # The default initialization leaves biases at zero, which would hide a bias a rewrite drops.
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    return model


def _upstream_trace(surgery: ModuleType, model: Any, sizes: Any, features: list[np.ndarray]) -> dict[str, Any]:
    """Upstream's streaming run over consecutive chunks: what each replaced module took and returned per chunk."""
    trace: dict[str, Any] = {"subsampling": [], "blocks": [[] for _ in model.encoder.layers]}
    scale = model.encoder.input_scale
    hooks = [
        model.encoder.subsampling.register_forward_hook(
            # The encoder scales this tensor in place afterwards, so the hook keeps a scaled copy.
            lambda module, arguments, output: trace["subsampling"].append(output.clone() * scale)
        )
    ]
    for index, layer in enumerate(model.encoder.layers):
        hooks.append(
            layer.register_forward_hook(
                lambda module, arguments, output, index=index: trace["blocks"][index].append(
                    (arguments[0].clone(), output.clone())
                )
            )
        )
    trace["encoded"] = surgery.upstream_chunks(model, sizes, features)
    for hook in hooks:
        hook.remove()
    return trace


@pytest.mark.parametrize("parameters", TINY_PARAMETERS)
def test_subsampling_step_matches_upstream_on_consecutive_chunks(
    load_script: Callable[[str], ModuleType], parameters: dict[str, Any]
) -> None:
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    model = _tiny_model()
    sizes = surgery.chunk_sizes(parameters, model.config, TINY_PROCESSOR)
    features = surgery.parity_features(sizes, chunks=3)
    trace = _upstream_trace(surgery, model, sizes, features)
    shapes = sizes.encoder_inputs()
    state_names = (surgery.FEATURE_STATE, *surgery.SUBSAMPLING_STATES)
    states = [torch.zeros(shapes[name]) for name in state_names]
    step, _, _ = surgery.encoder_parts(model, sizes)

    for index, chunk in enumerate(features):
        inputs = {name: torch.from_numpy(value) for name, value in surgery.chunk_inputs(sizes, index, chunk).items()}
        with torch.inference_mode():
            hidden, *next_states = step(inputs[surgery.FEATURES], *states, inputs[surgery.SUBSAMPLING_MASK])
        states = [torch.from_numpy(surgery.feature_state(sizes, chunk)), *next_states]

        torch.testing.assert_close(hidden, trace["subsampling"][index], rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("parameters", TINY_PARAMETERS)
def test_block_step_matches_upstream_while_its_memory_fills_and_slides(
    load_script: Callable[[str], ModuleType], parameters: dict[str, Any]
) -> None:
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    model = _tiny_model()
    sizes = surgery.chunk_sizes(parameters, model.config, TINY_PROCESSOR)
    # The 4-frame memory is full after the chunks that fill it, so the last two chunks drop its oldest frames.
    features = surgery.parity_features(sizes, chunks=sizes.history_frames // sizes.chunk_frames + 2)
    trace = _upstream_trace(surgery, model, sizes, features)

    _, blocks, _ = surgery.encoder_parts(model, sizes)
    for layer, step in enumerate(blocks):
        states = [torch.zeros(shape) for shape in sizes.block_inputs(layer).values()]
        for index, chunk in enumerate(features):
            bias = torch.from_numpy(surgery.chunk_inputs(sizes, index, chunk)[surgery.ATTENTION_BIAS])
            hidden, expected = trace["blocks"][layer][index]
            with torch.inference_mode():
                actual, *states = step(hidden, *states, bias)

            torch.testing.assert_close(actual, expected, rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("parameters", TINY_PARAMETERS)
def test_projection_step_matches_the_upstream_projectors(
    load_script: Callable[[str], ModuleType], parameters: dict[str, Any]
) -> None:
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    model = _tiny_model()
    sizes = surgery.chunk_sizes(parameters, model.config, TINY_PROCESSOR)
    hidden = torch.randn(1, sizes.chunk_frames, sizes.hidden_size)
    prompt = torch.nn.functional.one_hot(torch.tensor([[2]]), sizes.language_prompts).float()
    with torch.inference_mode():
        fused = model.prompt_projector(torch.cat([hidden, prompt.expand(1, sizes.chunk_frames, -1)], dim=-1))
        expected = model.encoder_projector(fused)

        _, _, projection = surgery.encoder_parts(model, sizes)
        actual = projection(hidden, prompt)

    torch.testing.assert_close(actual, expected, rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("parameters", TINY_PARAMETERS)
def test_exported_graphs_match_upstream_on_consecutive_chunks(
    tmp_path: Path, load_script: Callable[[str], ModuleType], parameters: dict[str, Any]
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxsim")
    ort = pytest.importorskip("onnxruntime")
    surgery = load_script("surgery")
    model = _tiny_model()
    sizes = surgery.chunk_sizes(parameters, model.config, TINY_PROCESSOR)
    features = surgery.parity_features(sizes, chunks=4)
    (tmp_path / "graphs").mkdir()

    paths = surgery.export_graphs(model, sizes, tmp_path / "graphs", tmp_path)
    encoded = surgery.encoder_chunks(paths["model"], sizes, features, model.config.default_prompt_id)

    errors = surgery.compare_with_upstream(surgery.upstream_chunks(model, sizes, features), encoded)
    assert max(errors) < TOLERANCE
    token = np.array([[3]], np.int64)
    state = np.random.default_rng(0).normal(size=(2, *sizes.predictor_inputs()["hidden"])).astype(np.float32)
    frame = np.random.default_rng(1).normal(size=sizes.joiner_inputs()["encoder_frame"]).astype(np.float32)
    with torch.inference_mode():
        embedded = model.decoder.embedding(torch.from_numpy(token))
        output, _ = model.decoder.lstm(embedded, (torch.from_numpy(state[0]), torch.from_numpy(state[1])))
        prediction = model.decoder.decoder_projector(output)
        logits = model.joint(prediction, torch.from_numpy(frame))
    providers = ["CPUExecutionProvider"]
    predicted = ort.InferenceSession(str(paths["predictor"]), providers=providers).run(
        ["prediction"], {"token": token, "hidden": state[0], "cell": state[1]}
    )[0]
    joined = ort.InferenceSession(str(paths["joiner"]), providers=providers).run(
        None, {"encoder_frame": frame, "predictor_output": predicted}
    )[0]
    np.testing.assert_allclose(predicted, prediction.numpy(), rtol=0, atol=TOLERANCE)
    np.testing.assert_allclose(joined, logits.numpy(), rtol=0, atol=TOLERANCE)


def _value(name: str, shape: tuple[int, ...]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))


def _blocks_with_their_own_bias_preparation(surgery: ModuleType, key_counts: tuple[int, ...]) -> onnx.ModelProto:
    """One Slice, Transpose and Add per block on the shared attention_bias input, as separate exports leave them."""
    nodes, initializers = [], []
    scores = "scores"
    for block, key_count in enumerate(key_counts):
        prefix = f"b{block:02d}/"
        for name, value in (("starts", [0]), ("ends", [key_count]), ("axes", [3])):
            initializers.append(numpy_helper.from_array(np.array(value, np.int64), prefix + name))
        slice_inputs = [surgery.ATTENTION_BIAS, prefix + "starts", prefix + "ends", prefix + "axes"]
        nodes.append(helper.make_node("Slice", slice_inputs, [prefix + "sliced"]))
        nodes.append(helper.make_node("Transpose", [prefix + "sliced"], [prefix + "bias"], perm=[0, 3, 1, 2]))
        nodes.append(helper.make_node("Add", [scores, prefix + "bias"], [prefix + "scores"]))
        scores = prefix + "scores"
    graph = helper.make_graph(
        nodes,
        "fixture",
        [_value("scores", (1, 3, 1, 2)), _value(surgery.ATTENTION_BIAS, (1, 1, 2, 4))],
        [_value(scores, (1, 3, 1, 2))],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)


def test_blocks_share_one_equal_attention_bias_preparation(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    # The third block slices another width, so its preparation is not a copy of the first.
    encoder = _blocks_with_their_own_bias_preparation(surgery, key_counts=(3, 3, 2, 3))
    reference = onnx.ModelProto()
    reference.CopyFrom(encoder)

    removed = surgery.share_attention_bias(encoder)

    assert removed == 2
    onnx.checker.check_model(encoder)
    assert [node.op_type for node in encoder.graph.node].count("Slice") == 2
    adds = [node for node in encoder.graph.node if node.op_type == "Add"]
    assert [node.input[1] for node in adds] == ["b00/bias", "b00/bias", "b02/bias", "b00/bias"]
    assert len(reference.graph.node) - len(encoder.graph.node) == 4


@pytest.mark.parametrize("case", ["valid", "renamed output", "other input shape", "other opset"])
def test_validate_graph_requires_the_declared_interface_at_the_shared_opset(
    tmp_path: Path, load_script: Callable[[str], ModuleType], case: str
) -> None:
    surgery = load_script("surgery")
    inputs, outputs = {"encoder_frame": (1, 1, 8)}, {"logits": (1, 1, 8)}
    graph = helper.make_graph(
        [helper.make_node("Relu", ["encoder_frame"], ["scores" if case == "renamed output" else "logits"])],
        "fixture",
        [_value("encoder_frame", (1, 2, 8) if case == "other input shape" else (1, 1, 8))],
        [_value("scores" if case == "renamed output" else "logits", (1, 1, 8))],
    )
    opset = OPSET - 1 if case == "other opset" else OPSET
    path = tmp_path / "joiner.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8), path)

    if case == "valid":
        surgery.validate_graph(path, inputs, outputs)
        assert surgery.graph_interface(path) == (inputs, outputs)
    else:
        with pytest.raises(ValueError, match="opset" if case == "other opset" else "joiner.onnx"):
            surgery.validate_graph(path, inputs, outputs)


def test_quantization_keeps_int8_weights_under_bf16_activations_without_calibration(
    load_script: Callable[[str], ModuleType],
) -> None:
    recipe = load_script("compile")

    recipe._quantization("w8a16")

    arguments = recipe.QuantizationParams.call_args.kwargs
    assert arguments["calibration_method"] is recipe.SkipCalibration.return_value
    assert arguments["activation_quantization_scheme"] is recipe.bfloat16_scheme.return_value
    assert arguments["weight_quantization_scheme"] is recipe.quantization_scheme.return_value
    assert recipe.quantization_scheme.call_args.kwargs == {"asymmetric": False, "per_channel": True, "bits": 8}
    assert arguments["per_token_quant"] is True
    with pytest.raises(ValueError, match="unsupported precision: w8a8"):
        recipe._quantization("w8a8")


INTERFACE_INPUTS = {"features": (1, 4, 8), "b00/keys": (1, 2, 2, 4)}
INTERFACE_OUTPUTS = {"encoded": (1, 2, 8), "b00/next_keys": (1, 2, 2, 4)}


def _mpk(path: Path, case: str) -> Path:
    """An MPK whose manifest casts each interface tensor to and from BF16 around one MLA plugin."""

    def cast(name: str, shape: tuple[int, ...], source: str, to_bf16: bool) -> dict[str, Any]:
        sizes = [math.prod(shape) * 4, math.prod(shape) * 2]
        dtypes = ["float32", "bfloat16"]
        if not to_bf16:
            sizes, dtypes = sizes[::-1], dtypes[::-1]
        layout = [shape[0], *shape[2:], shape[1]]
        return {
            "name": name,
            "processor": "EV74",
            "config_params": {
                "kernel": "cast_transform",
                "params": {
                    "in_dtype": dtypes[0],
                    "out_dtype": dtypes[1],
                    "input_shapes": [layout],
                    "output_shapes": [layout],
                },
            },
            "input_nodes": [{"name": source, "size": sizes[0]}],
            "output_nodes": [{"name": name, "size": sizes[1]}],
        }

    input_casts = [cast(f"cast_{i}", shape, name, True) for i, (name, shape) in enumerate(INTERFACE_INPUTS.items())]
    output_casts = [
        cast(f"cast_out_{i}", shape, f"MLA_0_{i}", False) for i, shape in enumerate(INTERFACE_OUTPUTS.values())
    ]
    mla = {
        "name": "MLA_0",
        "processor": "MLA",
        "config_params": {},
        "input_nodes": [plugin["output_nodes"][0] for plugin in input_casts],
        "output_nodes": [plugin["input_nodes"][0] for plugin in output_casts],
    }
    final = {
        "name": "PassThrough",
        "processor": "EV74",
        "config_params": {"kernel": "pass_through"},
        "input_nodes": [plugin["output_nodes"][0] for plugin in output_casts],
        "output_nodes": [],
    }
    plugins = [*input_casts, mla, *output_casts, final]
    members = ["encoder_mpk.json", "encoder_stage1_mla.elf"]
    if case == "host stage":
        plugins.append({"name": "slice", "processor": "EV74", "config_params": {"kernel": "slice_transform"}})
    elif case == "float32 input":
        input_casts[0]["config_params"]["params"]["out_dtype"] = "float32"
    elif case == "padded output":
        mla["output_nodes"][0] = {**mla["output_nodes"][0], "size": mla["output_nodes"][0]["size"] * 2}
    elif case == "second ELF":
        members.append("encoder_stage2_mla.elf")
    elif case == "shared object":
        members.append("libhost.so")
    manifest = {
        "input_nodes": [
            {"name": name, "size": math.prod(shape) * 4}
            for name, shape in INTERFACE_INPUTS.items()
            if not (case == "missing input" and name == "b00/keys")
        ],
        "plugins": plugins,
    }
    with tarfile.open(path, "w:gz") as archive:
        for member in members:
            data = json.dumps(manifest).encode() if member.endswith(".json") else b"x"
            info = tarfile.TarInfo(member)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize(
    "case", ["valid", "host stage", "float32 input", "padded output", "second ELF", "shared object", "missing input"]
)
def test_audit_mpk_requires_one_mla_plugin_between_bf16_casts(
    tmp_path: Path, load_script: Callable[[str], ModuleType], case: str
) -> None:
    recipe = load_script("compile")
    archive = _mpk(tmp_path / "encoder_mpk.tar.gz", case)

    if case == "valid":
        ports = recipe.audit_mpk(archive, INTERFACE_INPUTS, INTERFACE_OUTPUTS)
        assert ports["inputs"] == [
            {"name": "features", "shape": [1, 8, 4], "bytes": 64},
            {"name": "b00/keys", "shape": [1, 2, 4, 2], "bytes": 32},
        ]
        assert ports["outputs"] == [
            {"name": "encoded", "shape": [1, 8, 2], "bytes": 32},
            {"name": "b00/next_keys", "shape": [1, 2, 4, 2], "bytes": 32},
        ]
    else:
        with pytest.raises(RuntimeError, match="encoder MPK"):
            recipe.audit_mpk(archive, INTERFACE_INPUTS, INTERFACE_OUTPUTS)


def _run_fake_phases(recipe: ModuleType, seen: dict[str, Any]) -> Callable[..., None]:
    """Stand in for the two compile phases: write what surgery and the Model Compiler leave behind."""

    def run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
        seen[target.__name__] = arguments
        if target is recipe._export_phase:
            graphs_dir = arguments["graphs_dir"]
            graphs_dir.mkdir()
            graph = helper.make_graph(
                [
                    helper.make_node("Identity", [source], [output])
                    for source, output in zip(INTERFACE_INPUTS, INTERFACE_OUTPUTS, strict=True)
                ],
                "encoder",
                [_value(name, shape) for name, shape in INTERFACE_INPUTS.items()],
                [_value(name, shape) for name, shape in INTERFACE_OUTPUTS.items()],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)
            onnx.save(model, graphs_dir / recipe.ENCODER_GRAPH)
            for filename in recipe.RUNTIME_FILES:
                (graphs_dir / filename).write_text(json.dumps({"chunk_ms": 80, "file": filename}), encoding="utf-8")
        else:
            arguments["build_dir"].mkdir()
            _mpk(arguments["build_dir"] / f"{arguments['model_name']}_mpk.tar.gz", "valid")

    return run_phase


def test_compile_model_ships_the_mpk_with_its_runtime_files(
    tmp_path: Path, model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = load_script("compile")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(recipe, "_run_phase", _run_fake_phases(recipe, seen))
    source, output_dir = tmp_path / "weights.pth", tmp_path / "out"

    archive = recipe.compile_model(source, "w8a16", output_dir)

    assert archive == output_dir / "model" / f"{model_dir.name}_w8a16_mpk.tar.gz"
    assert seen["_export_phase"]["source"] == source
    assert seen["_export_phase"]["parameters"] == component_parameters(model_dir, "w8a16", "model")
    assert seen["_compile_phase"]["precision"] == "w8a16"
    manifest = validate_compile_outputs(
        output_dir / "compile-outputs.json",
        output_dir,
        model_id=model_dir.name,
        build_profile_id="w8a16",
        compile_invocation_id="w8a16",
        component_ids=["model"],
    )
    assert [item["path"] for item in manifest["runtime_files"]] == [f"model/{name}" for name in recipe.RUNTIME_FILES]
    assert sorted(path.name for path in (output_dir / "model").iterdir()) == sorted(
        [archive.name, *recipe.RUNTIME_FILES]
    )
    config = json.loads((output_dir / "model" / "runtime_config.json").read_text())
    assert config["chunk_ms"] == 80
    assert [port["name"] for port in config["inputs"]] == list(INTERFACE_INPUTS)
    assert [port["name"] for port in config["outputs"]] == list(INTERFACE_OUTPUTS)
    metadata = load_metadata(model_dir)
    notice = (output_dir / "model" / "NOTICE.txt").read_text()
    assert notice.splitlines()[0] == metadata["display_name"]
    assert f"Revision: {metadata['upstream']['revision']}" in notice and metadata["license"]["spdx"] in notice


def test_compile_model_rejects_an_undeclared_profile(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w16a16"):
        recipe.compile_model(tmp_path / "weights.pth", "w16a16", tmp_path / "out")


@pytest.mark.parametrize("case", ["another invocation", "an ONNX source", "a missing bundle"])
def test_compile_command_line_rejects_what_the_runner_would_not_pass(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    recipe = load_script("compile")
    bundle = tmp_path / ("model.onnx" if case == "an ONNX source" else "weights.pth")
    if case != "a missing bundle":
        bundle.write_bytes(b"bundle")
    invocation = "other" if case == "another invocation" else "w8a16"
    arguments = ["--model", str(bundle), "--output-dir", str(tmp_path / "out"), "--build-profile", "w8a16"]
    monkeypatch.setattr("sys.argv", ["compile.py", *arguments, "--compile-invocation", invocation])

    with pytest.raises(SystemExit):
        recipe.main()

    expected = {
        "another invocation": "one invocation named after it",
        "an ONNX source": "--model must be the verified weights.pth",
        "a missing bundle": "model does not exist",
    }
    assert expected[case] in capsys.readouterr().err


def test_cpu_quantization_keeps_names_shapes_and_values(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    # The quantization package exists only in the real ONNX Runtime, not in the stand-in a host without it gets.
    pytest.importorskip("onnxruntime.quantization")
    import onnxruntime as ort

    recipe = load_script("compile")
    source, destination = tmp_path / "joiner.onnx", tmp_path / "joiner_cpu_int8.onnx"
    weights = np.random.default_rng(440).normal(size=(32, 16)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["encoder_frame", "weight"], ["logits"])],
        "joiner",
        [_value("encoder_frame", (1, 1, 32))],
        [_value("logits", (1, 1, 16))],
        [numpy_helper.from_array(weights, "weight")],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8), source)

    recipe.quantize_cpu_graph(source, destination)

    quantized = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    assert [item.name for item in quantized.get_inputs()] == ["encoder_frame"]
    assert [(item.name, item.shape) for item in quantized.get_outputs()] == [("logits", [1, 1, 16])]
    # Compare the stored INT8 weights, not one CPU's arithmetic: x86 MatMulInteger kernels can saturate u8×s8 sums.
    stored = {item.name: numpy_helper.to_array(item) for item in onnx.load(destination).graph.initializer}
    assert stored["weight_scale"].shape == (16,)
    restored = (stored["weight_quantized"].astype(np.float32) - stored["weight_zero_point"]) * stored["weight_scale"]
    np.testing.assert_allclose(restored, weights, atol=float(stored["weight_scale"].max()) / 2 + 1e-6, rtol=0)


def test_benchmark_scripts_are_not_compile_inputs(model_dir: Path) -> None:
    root = model_dir.parents[1]

    inputs = _compile_input_files(root, load_metadata(model_dir))

    scripts = {path.name for path in inputs if path.parent == model_dir / "scripts"}
    assert scripts == {"compile.py", "surgery.py"}


def test_compiled_build_ships_the_encoder_with_its_cpu_models_and_runtime_files(compiled: Path) -> None:
    component = compiled / "model"

    names = {item["path"] for item in read_runtime_files(compiled)}

    assert len(list(component.glob("*_mpk.tar.gz"))) == 1
    assert names == {
        f"model/{name}"
        for name in (
            "predictor_cpu_int8.onnx",
            "joiner_cpu_int8.onnx",
            "tokenizer.json",
            "processor_config.json",
            "runtime_config.json",
            "frontend.npz",
            "NOTICE.txt",
        )
    }
    for name in ("predictor", "joiner"):
        model = onnx.load(component / f"{name}_cpu_int8.onnx")
        operators = {node.op_type for node in model.graph.node}
        assert any(tensor.data_type == TensorProto.INT8 for tensor in model.graph.initializer)
        assert not {"MatMul", "Gemm", "LSTM"} & operators
        assert {"DynamicQuantizeLSTM", "MatMulInteger"} & operators
    config = json.loads((component / "runtime_config.json").read_text(encoding="utf-8"))
    feedback = config["state_feedback"]
    assert config["outputs"][0]["name"] == config["encoded_output"] == "encoded"
    assert [port["name"] for port in config["outputs"][1:]] == list(feedback)
    assert set(feedback.values()) < {port["name"] for port in config["inputs"]}
    with np.load(component / "frontend.npz") as frontend:
        assert frontend["mel_filters"].shape == (config["mel_bins"], config["frontend"]["n_fft"] // 2 + 1)
        assert frontend["window"].shape == (config["frontend"]["win_length"],)
