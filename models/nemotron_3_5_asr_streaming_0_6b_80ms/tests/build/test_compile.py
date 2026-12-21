from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
from model_registry.artifact import validate_compile_outputs
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError
from model_registry.fingerprints import _compile_input_files
from model_registry.model import conversion_outputs
from model_registry.model import load_model as load_metadata
from model_registry.runtime_files import read_runtime_files
from onnx import TensorProto, helper, numpy_helper

OPSET = onnx_opset_version()
# Chunk profiles small enough to export in seconds, each with a 4-frame attention memory: the 1-frame chunks this
# model ships, and 2-frame chunks, whose frames each read their own relative positions.
TINY_PROFILES = [
    pytest.param({"chunk_ms": 80, "lookahead": 0}, id="1-frame chunks"),
    pytest.param({"chunk_ms": 160, "lookahead": 1}, id="2-frame chunks"),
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


def test_the_chunk_profile_gives_the_shipped_encoder_interface(
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    nemotron_checkpoint_config: Callable[[Path], tuple[SimpleNamespace, dict[str, Any]]],
) -> None:
    surgery = load_script("surgery")
    config, processor_config = nemotron_checkpoint_config(model_dir)

    sizes = surgery.chunk_sizes(surgery.CHUNK_PROFILE, config, processor_config)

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
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    case: str,
    message: str | None,
    nemotron_checkpoint_config: Callable[[Path], tuple[SimpleNamespace, dict[str, Any]]],
) -> None:
    surgery = load_script("surgery")
    config, processor_config = nemotron_checkpoint_config(model_dir)
    profile = dict(surgery.CHUNK_PROFILE)
    if case == "untrained lookahead":
        profile.update(lookahead=5, chunk_ms=480)
    elif case == "chunk of another length":
        profile["chunk_ms"] = 160
    elif case == "other subsampling":
        config.encoder_config.subsampling_factor = 4
    elif case == "attention biases":
        config.encoder_config.attention_bias = True
    elif case == "memory of a partial chunk":
        # Any memory holds a whole number of 1-frame chunks, so this case needs the 4-frame chunks of lookahead 3.
        profile.update(lookahead=3, chunk_ms=320)
        config.encoder_config.sliding_window = 59
    elif case == "more mel bins":
        config.encoder_config.num_mel_bins = processor_config["feature_extractor"]["feature_size"] = 160

    if message is None:
        assert surgery.chunk_sizes(profile, config, processor_config).lookahead == 0
    else:
        with pytest.raises(ValueError, match=f"Unsupported Nemotron checkpoint: .*{message}"):
            surgery.chunk_sizes(profile, config, processor_config)


@pytest.mark.parametrize("profile", TINY_PROFILES)
def test_subsampling_step_matches_upstream_on_consecutive_chunks(
    load_script: Callable[[str], ModuleType],
    profile: dict[str, int],
    small_nemotron_asr: Callable[[], Any],
    nemotron_upstream_trace: Callable[..., dict[str, Any]],
) -> None:
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    model = small_nemotron_asr()
    sizes = surgery.chunk_sizes(profile, model.config, TINY_PROCESSOR)
    features = surgery.parity_features(sizes, chunks=3)
    trace = nemotron_upstream_trace(surgery, model, sizes, features)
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


@pytest.mark.parametrize("profile", TINY_PROFILES)
def test_block_step_matches_upstream_while_its_memory_fills_and_slides(
    load_script: Callable[[str], ModuleType],
    profile: dict[str, int],
    small_nemotron_asr: Callable[[], Any],
    nemotron_upstream_trace: Callable[..., dict[str, Any]],
) -> None:
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    model = small_nemotron_asr()
    sizes = surgery.chunk_sizes(profile, model.config, TINY_PROCESSOR)
    # The 4-frame memory is full after the chunks that fill it, so the last two chunks drop its oldest frames.
    features = surgery.parity_features(sizes, chunks=sizes.history_frames // sizes.chunk_frames + 2)
    trace = nemotron_upstream_trace(surgery, model, sizes, features)

    _, blocks, _ = surgery.encoder_parts(model, sizes)
    for layer, step in enumerate(blocks):
        states = [torch.zeros(shape) for shape in sizes.block_inputs(layer).values()]
        for index, chunk in enumerate(features):
            bias = torch.from_numpy(surgery.chunk_inputs(sizes, index, chunk)[surgery.ATTENTION_BIAS])
            hidden, expected = trace["blocks"][layer][index]
            with torch.inference_mode():
                actual, *states = step(hidden, *states, bias)

            torch.testing.assert_close(actual, expected, rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("profile", TINY_PROFILES)
def test_projection_step_matches_the_upstream_projectors(
    load_script: Callable[[str], ModuleType], profile: dict[str, int], small_nemotron_asr: Callable[[], Any]
) -> None:
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    model = small_nemotron_asr()
    sizes = surgery.chunk_sizes(profile, model.config, TINY_PROCESSOR)
    hidden = torch.randn(1, sizes.chunk_frames, sizes.hidden_size)
    prompt = torch.nn.functional.one_hot(torch.tensor([[2]]), sizes.language_prompts).float()
    with torch.inference_mode():
        fused = model.prompt_projector(torch.cat([hidden, prompt.expand(1, sizes.chunk_frames, -1)], dim=-1))
        expected = model.encoder_projector(fused)

        _, _, projection = surgery.encoder_parts(model, sizes)
        actual = projection(hidden, prompt)

    torch.testing.assert_close(actual, expected, rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("profile", TINY_PROFILES)
def test_exported_graphs_match_upstream_on_consecutive_chunks(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    profile: dict[str, int],
    small_nemotron_asr: Callable[[], Any],
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxsim")
    ort = pytest.importorskip("onnxruntime")
    surgery = load_script("surgery")
    model = small_nemotron_asr()
    sizes = surgery.chunk_sizes(profile, model.config, TINY_PROCESSOR)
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


def test_blocks_share_one_equal_attention_bias_preparation(
    load_script: Callable[[str], ModuleType], blocks_with_their_own_bias_preparation: Callable[..., onnx.ModelProto]
) -> None:
    surgery = load_script("surgery")
    # The third block slices another width, so its preparation is not a copy of the first.
    encoder = blocks_with_their_own_bias_preparation(surgery, key_counts=(3, 3, 2, 3))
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


@pytest.mark.parametrize(
    "case", ["valid", "host stage", "float32 input", "padded output", "second ELF", "shared object", "missing input"]
)
def test_audit_mpk_requires_one_mla_plugin_between_bf16_casts(
    tmp_path: Path, load_script: Callable[[str], ModuleType], case: str, write_nemotron_encoder_mpk: Callable[..., Path]
) -> None:
    recipe = load_script("compile")
    archive = write_nemotron_encoder_mpk(tmp_path / "encoder_mpk.tar.gz", case, INTERFACE_INPUTS, INTERFACE_OUTPUTS)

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


def _write_conversion_outputs(directory: Path, model_dir: Path) -> dict[str, Path]:
    """Write stand-ins for the files the conversion publishes and return each by name: the encoder graph with the
    test interface, and each other file holding its own name and the chunk length."""
    encoder_graph, *others = conversion_outputs(model_dir)
    directory.mkdir()
    for name in others:
        (directory / name).write_text(json.dumps({"chunk_ms": 80, "file": name}), encoding="utf-8")
    graph = helper.make_graph(
        [
            helper.make_node("Identity", [name], [output])
            for name, output in zip(INTERFACE_INPUTS, INTERFACE_OUTPUTS, strict=True)
        ],
        "encoder",
        [_value(name, shape) for name, shape in INTERFACE_INPUTS.items()],
        [_value(name, shape) for name, shape in INTERFACE_OUTPUTS.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)
    onnx.save(model, directory / encoder_graph)
    return {name: directory / name for name in conversion_outputs(model_dir)}


def _run_fake_compile(seen: dict[str, Any], write_encoder_mpk: Callable[..., Path]) -> Callable[..., None]:
    """Stand in for the compile phase: write the encoder MPK the Model Compiler leaves behind."""

    def run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
        seen[target.__name__] = arguments
        arguments["build_dir"].mkdir()
        archive = arguments["build_dir"] / f"{arguments['model_name']}_mpk.tar.gz"
        write_encoder_mpk(archive, "valid", INTERFACE_INPUTS, INTERFACE_OUTPUTS)

    return run_phase


def test_compile_model_ships_the_mpk_with_its_runtime_files(
    tmp_path: Path,
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    write_nemotron_encoder_mpk: Callable[..., Path],
) -> None:
    recipe = load_script("compile")
    seen: dict[str, Any] = {}
    quantized: list[tuple[str, str]] = []

    def quantize_cpu_graph(graph: Path, int8_graph: Path) -> None:
        quantized.append((graph.name, int8_graph.name))
        shutil.copyfile(graph, int8_graph)

    monkeypatch.setattr(recipe, "_run_phase", _run_fake_compile(seen, write_nemotron_encoder_mpk))
    monkeypatch.setattr(recipe, "quantize_cpu_graph", quantize_cpu_graph)
    converted, output_dir = _write_conversion_outputs(tmp_path / "converted", model_dir), tmp_path / "out"
    converted_files = sorted(path.name for path in (tmp_path / "converted").iterdir())

    archive = recipe.compile_model(converted, "w8a16", output_dir)

    assert archive == output_dir / "model" / f"{model_dir.name}_w8a16_mpk.tar.gz"
    assert (seen["_compile_phase"]["graph"], seen["_compile_phase"]["precision"]) == (converted["model.onnx"], "w8a16")
    assert quantized == [("predictor.onnx", "predictor_cpu_int8.onnx"), ("joiner.onnx", "joiner_cpu_int8.onnx")]
    # Each --model is a fetched conversion output, which the next build profile reads again.
    assert sorted(path.name for path in (tmp_path / "converted").iterdir()) == converted_files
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
    for name in ("tokenizer.json", "processor_config.json", "frontend.npz"):
        assert (output_dir / "model" / name).read_bytes() == converted[name].read_bytes()
    config = json.loads((output_dir / "model" / "runtime_config.json").read_text())
    assert config["chunk_ms"] == 80
    assert [port["name"] for port in config["inputs"]] == list(INTERFACE_INPUTS)
    assert [port["name"] for port in config["outputs"]] == list(INTERFACE_OUTPUTS)
    metadata = load_metadata(model_dir)
    notice = (output_dir / "model" / "NOTICE.txt").read_text()
    assert notice.splitlines()[0] == metadata["display_name"]
    assert f"Revision: {metadata['upstream']['revision']}" in notice and metadata["license"]["spdx"] in notice


def test_a_failed_cpu_graph_quantization_stops_before_the_compile_and_leaves_no_output(
    tmp_path: Path, model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = load_script("compile")
    phases: list[str] = []

    def quantize_cpu_graph(graph: Path, int8_graph: Path) -> None:
        raise RuntimeError(f"cannot quantize {graph.name}")

    monkeypatch.setattr(recipe, "_run_phase", lambda name, target, **arguments: phases.append(name))
    monkeypatch.setattr(recipe, "quantize_cpu_graph", quantize_cpu_graph)
    converted, output_dir = _write_conversion_outputs(tmp_path / "converted", model_dir), tmp_path / "out"

    with pytest.raises(RuntimeError, match="cannot quantize predictor.onnx"):
        recipe.compile_model(converted, "w8a16", output_dir)

    assert phases == [] and not output_dir.exists()


def test_compile_model_rejects_an_undeclared_profile(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w16a16"):
        recipe.compile_model({}, "w16a16", tmp_path / "out")


@pytest.mark.parametrize("case", ["another invocation", "only the encoder", "a missing file"])
def test_compile_command_line_rejects_what_the_runner_would_not_pass(
    tmp_path: Path,
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    recipe = load_script("compile")
    converted = _write_conversion_outputs(tmp_path / "converted", model_dir)
    if case == "only the encoder":
        converted = {"model.onnx": converted["model.onnx"]}
    elif case == "a missing file":
        converted["frontend.npz"].unlink()
    invocation = "other" if case == "another invocation" else "w8a16"
    models = [item for path in converted.values() for item in ("--model", str(path))]
    arguments = [*models, "--output-dir", str(tmp_path / "out"), "--build-profile", "w8a16"]
    monkeypatch.setattr("sys.argv", ["compile.py", *arguments, "--compile-invocation", invocation])

    with pytest.raises(SystemExit):
        recipe.main()

    expected = {
        "another invocation": "one invocation named after it",
        "only the encoder": "pass one --model per conversion output: " + ", ".join(conversion_outputs(model_dir)),
        "a missing file": "model does not exist",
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
