"""surgery.py's window sizes and rewrites, the frame cleaner among them, and compile.py's quantization, package
audit and outputs."""

import json
import math
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from model_registry.model import conversion_outputs, load_model
from model_registry.runtime_files import read_runtime_files

# A window short enough for a random model: 200 log-mel frames and 25 encoder rows.
SMALL_WINDOW = {"left_seconds": 0, "chunk_seconds": 1, "right_seconds": 1}
# Log-mel frames that hold audio: a full window, and one that ends between two encoder rows.
VALID_FRAMES = [200, 83]
# As in Fluid Speech Pro, where load_checkpoint requires it: upstream cleans frames before any input scaling.
SCALE_INPUT = False


def test_the_exported_window_gives_the_shipped_encoder_interface(load_script):
    surgery = load_script("surgery")

    window = surgery.WINDOW

    assert (window.left_seconds, window.chunk_seconds, window.right_seconds) == (10, 2, 2)
    assert (window.mel_frames, window.encoded_frames) == (1400, 175)
    assert (window.stage_frames, window.mask_offsets) == ((700, 350, 175), (0, 704, 1056))
    assert window.input_shapes == {
        "features": [1, 1, 1400, 128],
        "padding_masks": [1, 1, 1232, 1],
        "attention_bias": [1, 1, 1, 176],
    }
    assert window.output_shape == [1, 175, 640]


def test_padding_inputs_mark_the_rows_that_hold_audio(load_script):
    surgery = load_script("surgery")
    window = surgery.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)

    masks, bias = surgery.padding_inputs(window, 395)

    marked = np.flatnonzero(masks)
    assert marked.tolist() == [*range(0, 198), *range(704, 803), *range(1056, 1106)]
    assert np.flatnonzero(bias).tolist() == list(range(50, 176))
    assert set(bias.ravel().tolist()) == {0.0, surgery.MASKED_ATTENTION_BIAS}


def _small_model():
    """Build a random two-block Parakeet TDT model with Fluid Speech's unscaled encoder input, returned with torch."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    encoder = transformers.ParakeetEncoderConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_mel_bins=16,
        subsampling_conv_channels=8,
        scale_input=SCALE_INPUT,
    )
    config = transformers.ParakeetTDTConfig(
        encoder_config=encoder, decoder_hidden_size=24, num_decoder_layers=2, vocab_size=11, blank_token_id=10
    )
    torch.manual_seed(0)
    model = transformers.ParakeetForTDT(config).eval()
    # Upstream starts these biases at zero, which would leave their part of the attention untested.
    for block in model.encoder.layers:
        torch.nn.init.normal_(block.self_attn.bias_u)
        torch.nn.init.normal_(block.self_attn.bias_v)
    return torch, model


def _frame_cleaner_tensors(torch, kernel, *, seed=0, scale=1.0):
    """Build seeded random frame cleaner tensors by their names in frame_cleaner.pt."""
    generator = torch.Generator().manual_seed(seed)
    shapes = {
        "ln.weight": [32],
        "ln.bias": [32],
        "down.weight": [16, 32],
        "down.bias": [16],
        "mix.weight": [16, 1, kernel],
        "mix.bias": [16],
        "up.weight": [32, 16],
        "up.bias": [32],
    }
    tensors = {}
    for name, shape in shapes.items():
        value = torch.randn(shape, generator=generator)
        tensors[name] = value * scale
    return tensors


def _small_frame_cleaner(torch, surgery):
    """Build upstream's frame cleaner block for the small model through surgery.upstream_frame_cleaner."""
    # The kernel reaches 7 rows to each side, past the 11 rows of audio in the tests' shorter window.
    kernel = 15
    return surgery.upstream_frame_cleaner(
        {"state_dict": _frame_cleaner_tensors(torch, kernel, seed=1, scale=0.3), "kernel_size": kernel}
    )


def _padded_features(torch, surgery, window, valid):
    """Build seeded features with zeros after `valid` frames, and upstream and exported padding inputs."""
    features = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, window.mel_frames, 16))).float()
    features[:, valid:] = 0
    masks, bias = (torch.from_numpy(value) for value in surgery.padding_inputs(window, valid))
    return features, (torch.arange(window.mel_frames)[None] < valid).long(), masks, bias


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_subsampling_rewrite_matches_upstream(load_script, valid):
    torch, model = _small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    features, attention_mask, masks, _ = _padded_features(torch, surgery, window, valid)
    subsampling, _, _, _ = surgery.encoder_parts(model, window, _small_frame_cleaner(torch, surgery))

    with torch.inference_mode():
        actual = subsampling(features[:, None], masks)
        expected = model.encoder.subsampling(features, attention_mask) * model.encoder.input_scale

    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_padded_frame_cleaner_rewrite_matches_unpadded_upstream(load_script, valid):
    torch, model = _small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    _, _, masks, _ = _padded_features(torch, surgery, window, valid)
    rows = math.ceil(valid / 8)
    # Padded rows hold values, as the subsampling's bias leaves them.
    hidden = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, window.encoded_frames, 32))).float()
    upstream = _small_frame_cleaner(torch, surgery)
    _, cleaner, _, _ = surgery.encoder_parts(model, window, upstream)

    with torch.inference_mode():
        actual = cleaner(hidden, masks)
        expected = upstream(hidden[:, :rows])
        unmasked = upstream(hidden)

    np.testing.assert_allclose(actual[:, :rows].numpy(), expected.numpy(), atol=1e-5, rtol=1e-5)
    if rows < window.encoded_frames:
        # Without the mask the padded rows reach the last rows of audio.
        assert not np.allclose(unmasked[:, :rows].numpy(), expected.numpy(), atol=1e-5)


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_block_rewrite_matches_upstream_on_the_rows_that_hold_audio(load_script, valid):
    torch, model = _small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    _, _, masks, bias = _padded_features(torch, surgery, window, valid)
    rows = math.ceil(valid / 8)
    hidden = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, window.encoded_frames, 32))).float()
    held = torch.arange(window.encoded_frames) < rows
    _, _, blocks, _ = surgery.encoder_parts(model, window, _small_frame_cleaner(torch, surgery))

    with torch.inference_mode():
        actual = blocks[0](hidden, masks, bias)
        expected = model.encoder.layers[0](
            hidden,
            attention_mask=(held[:, None] & held[None, :])[None, None],
            position_embeddings=model.encoder.encode_positions(hidden),
        )

    np.testing.assert_allclose(actual[:, :rows].numpy(), expected[:, :rows].numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_padded_encoder_rewrite_matches_unpadded_upstream(load_script, valid):
    torch, model = _small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    features, _, masks, bias = _padded_features(torch, surgery, window, valid)
    rows = math.ceil(valid / 8)
    upstream = _small_frame_cleaner(torch, surgery)
    subsampling, cleaner, blocks, projection = surgery.encoder_parts(model, window, upstream)

    with torch.inference_mode():
        hidden = cleaner(subsampling(features[:, None], masks), masks)
        for block in blocks:
            hidden = block(hidden, masks, bias)
        actual = projection(hidden)
    expected = load_script("utils.convert_helpers").upstream_encoded(model, upstream, features[:, :valid].numpy())

    assert expected.shape == (1, rows, 24)
    np.testing.assert_allclose(actual[:, :rows].numpy(), expected, atol=1e-4, rtol=1e-4)
    assert not model.encoder.subsampling._forward_hooks


def test_predictor_and_joiner_match_the_upstream_decoder_step(load_script):
    torch, model = _small_model()
    surgery = load_script("surgery")
    predictor, joiner = surgery.decoder_parts(model)
    token = torch.tensor([[3]])
    state = torch.zeros(surgery.decoder_shapes(model)["predictor"]["hidden"])
    frame = torch.from_numpy(np.random.default_rng(0).normal(size=(1, 1, 24))).float()

    with torch.inference_mode():
        prediction, hidden, cell = predictor(token, state, state)
        tokens, durations = joiner(frame, prediction)
        expected_prediction = model.decoder(token)
        expected_logits = model.joint(expected_prediction, frame)

    np.testing.assert_allclose(prediction.numpy(), expected_prediction.numpy(), atol=1e-6)
    np.testing.assert_allclose(torch.cat((tokens, durations), dim=-1).numpy(), expected_logits.numpy(), atol=1e-6)
    assert (tokens.shape[-1], durations.shape[-1]) == (11, 5)
    assert hidden.shape == cell.shape == state.shape


def _write_checkpoint(directory, surgery, *, scale_input=SCALE_INPUT):
    """Write a random one-block checkpoint directory as convert.py writes it, for surgery.load_checkpoint."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    # The sizes load_checkpoint requires, with one small block.
    encoder = transformers.ParakeetEncoderConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        num_mel_bins=surgery.MEL_BINS,
        subsampling_conv_channels=8,
        scale_input=scale_input,
    )
    config = transformers.ParakeetTDTConfig(
        encoder_config=encoder,
        decoder_hidden_size=surgery.ENCODED_SIZE,
        num_decoder_layers=1,
        vocab_size=11,
        blank_token_id=10,
    )
    extractor = {"sampling_rate": surgery.SAMPLE_RATE, "hop_length": surgery.HOP_LENGTH}
    state_dict = {name: tensor.clone() for name, tensor in transformers.ParakeetForTDT(config).state_dict().items()}
    directory.mkdir()
    config.to_json_file(directory / "config.json")
    (directory / surgery.PROCESSOR_FILE).write_text(json.dumps({"feature_extractor": extractor}), encoding="utf-8")
    safetensors.save_file(state_dict, directory / surgery.CHECKPOINT_FILE, metadata={"format": "pt"})
    cleaner = {"state_dict": _frame_cleaner_tensors(torch, kernel=5), "kernel_size": 5}
    torch.save(cleaner, directory / surgery.FRAME_CLEANER_FILE)


@pytest.mark.parametrize(("scale_input", "error"), [(False, None), (True, "expected scale_input False, found True")])
def test_load_checkpoint_rejects_a_scaled_encoder_input(tmp_path, load_script, scale_input, error):
    surgery = load_script("surgery")
    checkpoint_dir = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint_dir, surgery, scale_input=scale_input)

    if error is None:
        model, frame_cleaner = surgery.load_checkpoint(checkpoint_dir)
        assert model.config.encoder_config.scale_input is False
        assert frame_cleaner.mix.kernel_size == (5,)
    else:
        with pytest.raises(ValueError, match=error):
            surgery.load_checkpoint(checkpoint_dir)


def test_compare_outputs_rejects_graphs_that_differ_from_upstream(tmp_path, load_script):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    convert, surgery = load_script("convert"), load_script("surgery")
    checkpoint_dir = tmp_path / "checkpoint"
    torch.manual_seed(0)
    _write_checkpoint(checkpoint_dir, surgery)
    graphs = surgery.prepare_model(checkpoint_dir, tmp_path / "graphs")

    assert convert.compare_outputs(checkpoint_dir, graphs) < convert.ENCODER_ATOL

    # The graphs keep the exported weights, so a changed checkpoint moves upstream's output away from theirs.
    checkpoint = checkpoint_dir / surgery.CHECKPOINT_FILE
    weights = safetensors.load_file(checkpoint)
    for changed in ("encoder_projector.bias", "joint.head.bias"):
        safetensors.save_file({**weights, changed: weights[changed] + 0.01}, checkpoint, metadata={"format": "pt"})
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            convert.compare_outputs(checkpoint_dir, graphs)

    safetensors.save_file(weights, checkpoint, metadata={"format": "pt"})
    cleaner = torch.load(checkpoint_dir / surgery.FRAME_CLEANER_FILE, weights_only=True)
    cleaner["state_dict"]["up.weight"] *= 2
    torch.save(cleaner, checkpoint_dir / surgery.FRAME_CLEANER_FILE)
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        convert.compare_outputs(checkpoint_dir, graphs)


def test_runtime_config_declares_the_encoder_tensors_channels_last(load_script):
    surgery = load_script("surgery")
    window = surgery.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)
    config = SimpleNamespace(
        decoder_hidden_size=640,
        num_decoder_layers=2,
        vocab_size=8193,
        durations=[0, 1, 2, 3, 4],
        blank_token_id=8192,
        max_symbols_per_step=10,
    )

    runtime = surgery.runtime_config(SimpleNamespace(config=config), window)

    assert runtime["inputs"] == [
        {"name": "features", "shape": [1, 1400, 128, 1]},
        {"name": "padding_masks", "shape": [1, 1232, 1, 1]},
        {"name": "attention_bias", "shape": [1, 1, 176, 1]},
    ]
    assert runtime["outputs"] == [{"name": "encoded", "shape": [1, 175, 640]}]
    assert runtime["padding_mask_segments"][1] == {"stride": 4, "offset": 704, "frames": 350}
    assert (runtime["left_seconds"], runtime["chunk_seconds"], runtime["right_seconds"]) == (10, 2, 2)
    assert runtime["predictor_state_shape"] == [2, 1, 640]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("input order", "has the inputs"),
        ("output shape", "has the outputs"),
        ("opset", "requires opset"),
    ],
)
def test_validate_graph_requires_the_declared_interface(tmp_path, load_script, change, error):
    onnx = pytest.importorskip("onnx")
    from model_registry.dependencies import onnx_opset_version
    from onnx import TensorProto, helper

    graph_helpers = load_script("utils.surgery_helpers")
    inputs, outputs = {"left": [1, 2], "right": [1, 2]}, {"sum": [1, 2]}
    names = ["right", "left"] if change == "input order" else ["left", "right"]
    graph = helper.make_graph(
        [helper.make_node("Add", ["left", "right"], ["sum"])],
        "graph",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, inputs[name]) for name in names],
        [helper.make_tensor_value_info("sum", TensorProto.FLOAT, [1, 3] if change == "output shape" else [1, 2])],
    )
    opset = onnx_opset_version() - (change == "opset")
    path = tmp_path / "graph.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8), path)

    if error is None:
        graph_helpers.validate_graph(path, inputs, outputs)
    else:
        with pytest.raises(ValueError, match=error):
            graph_helpers.validate_graph(path, inputs, outputs)


@pytest.mark.parametrize("profile_id", ["w8a16"])
def test_quantization_skips_calibration_and_scales_each_token(model_dir, load_script, profile_id):
    quantize = load_script("quantize")
    recipe = load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    parameters = recipe.component_parameters(model_dir, profile_id, recipe.COMPONENT_ID)

    config = quantize.quantization_config(parameters)

    assert "calibration_samples" not in parameters
    assert config is defines.QuantizationParams.return_value
    arguments = defines.QuantizationParams.call_args.kwargs
    assert arguments["calibration_method"] is defines.SkipCalibration.return_value
    assert arguments["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    assert arguments["per_token_quant"] is True
    defines.quantization_scheme.assert_called_once_with(asymmetric=False, per_channel=True, bits=8)


def test_quantization_rejects_a_precision_no_profile_declares(load_script):
    quantize = load_script("quantize")

    with pytest.raises(ValueError, match="unsupported precision: w8a8"):
        quantize.quantization_config({"precision": "w8a8"})


def _encoder_mpk_manifest(window, surgery):
    """Build the manifest a BF16 encoder build carries: a cast per input, the MLA segment, a cast back."""
    inputs = [{"name": name, "size": math.prod(shape) * 4} for name, shape in window.input_shapes.items()]
    casts = [
        {"processor": "EV74", "config_params": {"kernel": "cast_transform", "params": {"out_dtype": "bfloat16"}}}
        for _ in inputs
    ]
    output = {"name": surgery.OUTPUT, "size": math.prod(window.output_shape) * 4}
    return {
        "input_nodes": inputs,
        "plugins": [
            *casts,
            {"processor": "MLA", "config_params": {}},
            {
                "processor": "EV74",
                "config_params": {"kernel": "cast_transform", "params": {"in_dtype": "bfloat16"}},
                "output_nodes": [output],
            },
        ],
    }


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("second MLA segment", "invalid MPK"),
        ("host plugin", "invalid MPK"),
        ("CPU plugin", "invalid MPK"),
        ("shared object", "invalid MPK"),
        ("missing input cast", "unexpected host stages"),
        ("other host kernel", "unexpected host stages"),
        ("input size", "MPK input interface"),
        ("output size", "MPK output interface"),
    ],
)
def test_audit_mpk_requires_one_mla_segment_the_casts_and_the_interface(
    tmp_path, load_script, write_mpk, change, error
):
    recipe, surgery = load_script("compile"), load_script("surgery")
    window = surgery.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)
    manifest = _encoder_mpk_manifest(window, surgery)
    plugins = manifest["plugins"]
    members = ["model.elf"]
    if change == "second MLA segment":
        plugins.insert(-1, {"processor": "MLA", "config_params": {}})
    if change == "host plugin":
        plugins.insert(0, {"processor": "A65", "config_params": {"kernel": "cast_transform", "params": {}}})
    if change == "CPU plugin":
        plugins.insert(0, {"processor": "CPU", "config_params": {"kernel": "cast_transform", "params": {}}})
    if change == "shared object":
        members.append("libcast.so")
    if change == "missing input cast":
        del plugins[0]
    if change == "other host kernel":
        plugins.insert(0, {"processor": "EV74", "config_params": {"kernel": "resize", "params": {}}})
    if change == "input size":
        manifest["input_nodes"][0]["size"] //= 2
    if change == "output size":
        plugins[-1]["output_nodes"][0]["size"] //= 2
    archive = write_mpk(tmp_path / "model_mpk.tar.gz", manifest, members)

    if error is None:
        recipe.audit_mpk(archive, window)
    else:
        with pytest.raises(RuntimeError, match=error):
            recipe.audit_mpk(archive, window)


def test_cpu_quantization_keeps_the_graph_interface(tmp_path, load_script):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from model_registry.dependencies import onnx_opset_version
    from onnx import TensorProto, helper, numpy_helper

    quantize = load_script("quantize")
    source, destination = tmp_path / "joiner.onnx", tmp_path / "joiner_cpu_int8.onnx"
    weights = np.random.default_rng(440).normal(size=(32, 16)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["encoder_frame", "weight"], ["logits"])],
        "joiner",
        [helper.make_tensor_value_info("encoder_frame", TensorProto.FLOAT, [1, 1, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 16])],
        [numpy_helper.from_array(weights, "weight")],
    )
    opset = [helper.make_opsetid("", onnx_opset_version())]
    onnx.save(helper.make_model(graph, opset_imports=opset, ir_version=8), source)

    quantize.quantize_cpu_graph(source, destination)

    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_inputs()] == ["encoder_frame"]
    assert [(item.name, item.shape) for item in session.get_outputs()] == [("logits", [1, 1, 16])]
    # Compare the stored INT8 weights, not one CPU's arithmetic: x86 MatMulInteger kernels can saturate u8×s8 sums.
    stored = {item.name: numpy_helper.to_array(item) for item in onnx.load(destination).graph.initializer}
    assert stored["weight_scale"].shape == (16,)
    restored = (stored["weight_quantized"].astype(np.float32) - stored["weight_zero_point"]) * stored["weight_scale"]
    np.testing.assert_allclose(restored, weights, atol=float(stored["weight_scale"].max()) / 2 + 1e-6, rtol=0)


def _write_conversion_outputs(directory, model_dir):
    """Write a stand-in for each file the conversion publishes, holding its own name, and return each by name."""
    directory.mkdir()
    for name in conversion_outputs(model_dir):
        (directory / name).write_bytes(name.encode())
    return {name: directory / name for name in conversion_outputs(model_dir)}


@pytest.mark.parametrize("profile_id", ["w8a16"])
def test_recipe_writes_the_package_of_each_declared_build_profile(
    tmp_path, load_script, write_mpk, model_dir, monkeypatch, profile_id
):
    from model_registry.artifact import validate_compile_outputs

    recipe = load_script("compile")
    quantized, compiled_graphs = [], []

    def quantize_cpu_graph(graph, int8_graph):
        quantized.append((graph.name, int8_graph.name))
        shutil.copyfile(graph, int8_graph)

    def compile_encoder(graph, build_dir, name, quantization):
        compiled_graphs.append(graph)
        build_dir.mkdir()
        return write_mpk(build_dir / f"{name}_mpk.tar.gz", {})

    monkeypatch.setattr(recipe, "quantize_cpu_graph", quantize_cpu_graph)
    monkeypatch.setattr(recipe, "compile_encoder", compile_encoder)
    monkeypatch.setattr(recipe, "audit_mpk", lambda archive, window: None)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    converted, output_dir = _write_conversion_outputs(tmp_path / "converted", model_dir), tmp_path / "output"

    archive = recipe.compile_model(converted, output_dir, profile_id)

    assert archive == output_dir / "model" / f"{recipe.MODEL_ID}_{profile_id}_mpk.tar.gz"
    assert compiled_graphs == [converted["model.onnx"]]
    assert quantized == [("predictor.onnx", "predictor_cpu_int8.onnx"), ("joiner.onnx", "joiner_cpu_int8.onnx")]
    # Each --model is a fetched conversion output, which the next build profile reads again.
    assert sorted(path.name for path in (tmp_path / "converted").iterdir()) == sorted(converted)
    manifest = validate_compile_outputs(
        output_dir / "compile-outputs.json",
        output_dir,
        model_id=recipe.MODEL_ID,
        build_profile_id=profile_id,
        compile_invocation_id=profile_id,
        component_ids=["model"],
    )
    assert sorted(item["path"] for item in manifest["runtime_files"]) == sorted(
        f"model/{filename}" for filename in recipe.RUNTIME_FILES
    )
    for name in ("tokenizer.json", "processor_config.json", "frontend.npz", "runtime_config.json"):
        assert (output_dir / "model" / name).read_bytes() == converted[name].read_bytes()
    notice = (output_dir / "model" / recipe.NOTICE_FILE).read_text()
    assert "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro" in notice and "{" not in notice
    assert f"Attribution: {load_model(model_dir)['license']['attribution']}\n" in notice
    assert sorted(path.name for path in output_dir.iterdir()) == ["compile-outputs.json", "model"]


def test_a_failed_cpu_graph_quantization_stops_before_the_compile_and_leaves_no_output(
    tmp_path, load_script, model_dir, monkeypatch
):
    recipe = load_script("compile")
    compiled_graphs = []

    def quantize_cpu_graph(graph, int8_graph):
        raise RuntimeError(f"cannot quantize {graph.name}")

    monkeypatch.setattr(recipe, "quantize_cpu_graph", quantize_cpu_graph)
    monkeypatch.setattr(recipe, "compile_encoder", lambda graph, *_: compiled_graphs.append(graph))
    converted, output_dir = _write_conversion_outputs(tmp_path / "converted", model_dir), tmp_path / "output"

    with pytest.raises(RuntimeError, match="cannot quantize predictor.onnx"):
        recipe.compile_model(converted, output_dir, "w8a16")

    assert compiled_graphs == [] and not output_dir.exists()


def test_compiled_package_holds_the_encoder_and_its_runtime_files(compiled):
    import onnx

    component = compiled / "model"

    assert len(list(component.glob("*_mpk.tar.gz"))) == 1
    assert {item["path"] for item in read_runtime_files(compiled)} == {
        "model/predictor_cpu_int8.onnx",
        "model/joiner_cpu_int8.onnx",
        "model/tokenizer.json",
        "model/processor_config.json",
        "model/frontend.npz",
        "model/runtime_config.json",
        "model/NOTICE.txt",
    }
    config = json.loads((component / "runtime_config.json").read_text())
    assert [port["name"] for port in config["inputs"]] == ["features", "padding_masks", "attention_bias"]
    assert config["outputs"] == [{"name": "encoded", "shape": [1, config["encoded_frames"], 640]}]
    with np.load(component / "frontend.npz") as frontend:
        assert frontend["mel_filters"].shape == (128, 257) and frontend["window"].shape == (400,)
    for name in ("predictor", "joiner"):
        graph = onnx.load(component / f"{name}_cpu_int8.onnx").graph
        operators = {node.op_type for node in graph.node}
        assert any(tensor.data_type == onnx.TensorProto.INT8 for tensor in graph.initializer), name
        assert not {"MatMul", "Gemm", "LSTM"} & operators, name
        assert {"DynamicQuantizeLSTM", "MatMulInteger"} & operators, name
