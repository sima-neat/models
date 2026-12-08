"""surgery.py's window sizes and rewrites, the frame cleaner among them, and compile.py's quantization, package
audit and outputs."""

import io
import json
import math
import shutil
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
from model_registry.conversion import conversion_fingerprint
from model_registry.errors import ValidationError
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import load_model
from model_registry.runtime_files import read_runtime_files

# A window short enough for a random model: 200 log-mel frames and 25 encoder rows.
SMALL_WINDOW = {"left_seconds": 0, "chunk_seconds": 1, "right_seconds": 1}
# Log-mel frames that hold audio: a full window, and one that ends between two encoder rows.
VALID_FRAMES = [200, 83]
# The frame cleaner's kernel reaches 7 rows to each side, past the 11 rows of the shorter window.
CLEANER_KERNEL = 15


def small_model():
    """A random two-block Parakeet TDT model from the upstream classes."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    encoder = transformers.ParakeetEncoderConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_mel_bins=16,
        subsampling_conv_channels=8,
        # As in Fluid Speech Pro, where load_checkpoint requires it: upstream cleans frames before any input scaling.
        scale_input=False,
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


def small_frame_cleaner(torch, surgery, hidden_size=32, size=16):
    """Upstream's frame cleaner block for the small model, from random tensors as the conversion bundle holds them."""
    shapes = {
        "ln.weight": [hidden_size],
        "ln.bias": [hidden_size],
        "down.weight": [size, hidden_size],
        "down.bias": [size],
        "mix.weight": [size, 1, CLEANER_KERNEL],
        "mix.bias": [size],
        "up.weight": [hidden_size, size],
        "up.bias": [hidden_size],
    }
    generator = torch.Generator().manual_seed(1)
    weights = {name: torch.randn(shape, generator=generator) * 0.3 for name, shape in shapes.items()}
    return surgery.upstream_frame_cleaner({"state_dict": weights, "kernel_size": CLEANER_KERNEL})


def padded_features(torch, surgery, window, valid, bins):
    """Seeded features with zeros after the valid frames, and the upstream and exported forms of the padding."""
    features = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, window.mel_frames, bins))).float()
    features[:, valid:] = 0
    masks, bias = (torch.from_numpy(value) for value in surgery.padding_inputs(window, valid))
    return features, (torch.arange(window.mel_frames)[None] < valid).long(), masks, bias


def mpk_manifest(window, surgery):
    """The manifest a BF16 build of the encoder carries: a cast per input, the MLA segment, a cast back."""
    inputs = [
        {"name": name, "size": math.prod(shape) * 4} for name, shape in window.input_shapes.items()
    ]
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


def write_mpk(path, manifest, members=("model.elf",)):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in [("model_mpk.json", json.dumps(manifest).encode()), *((name, b"") for name in members)]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def test_window_sizes_follow_the_declared_build_parameters(load_script, model_dir):
    surgery = load_script("surgery")
    parameters = surgery.component_parameters(model_dir, "w8a16", surgery.COMPONENT_ID)

    window = surgery.Window.from_parameters(parameters)

    assert (window.mel_frames, window.encoded_frames) == (1400, 175)
    assert (window.stage_frames, window.mask_offsets) == ((700, 350, 175), (0, 704, 1056))
    assert window.input_shapes == {
        "features": [1, 1, 1400, 128],
        "padding_masks": [1, 1, 1232, 1],
        "attention_bias": [1, 1, 1, 176],
    }
    assert window.output_shape == [1, 175, 640]


@pytest.mark.parametrize(
    "parameters",
    [
        {"left_seconds": 10, "chunk_seconds": 0, "right_seconds": 2},
        {"left_seconds": -1, "chunk_seconds": 2, "right_seconds": 2},
        {"left_seconds": 10, "chunk_seconds": 2},
        {"left_seconds": 10.5, "chunk_seconds": 2, "right_seconds": 2},
    ],
)
def test_window_rejects_parameters_that_are_not_whole_seconds(load_script, parameters):
    surgery = load_script("surgery")

    with pytest.raises(ValueError, match="must be whole seconds"):
        surgery.Window.from_parameters(parameters)


def test_padding_inputs_mark_the_rows_that_hold_audio(load_script):
    surgery = load_script("surgery")
    window = surgery.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)

    masks, bias = surgery.padding_inputs(window, 395)

    marked = np.flatnonzero(masks)
    assert marked.tolist() == [*range(0, 198), *range(704, 803), *range(1056, 1106)]
    assert np.flatnonzero(bias).tolist() == list(range(50, 176))
    assert set(bias.ravel().tolist()) == {0.0, surgery.MASKED_ATTENTION_BIAS}


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_subsampling_rewrite_matches_upstream(load_script, valid):
    torch, model = small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    features, attention_mask, masks, _ = padded_features(torch, surgery, window, valid, 16)
    subsampling, _, _, _ = surgery.encoder_parts(model, window, small_frame_cleaner(torch, surgery))

    with torch.inference_mode():
        actual = subsampling(features[:, None], masks)
        expected = model.encoder.subsampling(features, attention_mask) * model.encoder.input_scale

    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_padded_frame_cleaner_rewrite_matches_unpadded_upstream(load_script, valid):
    torch, model = small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    _, _, masks, _ = padded_features(torch, surgery, window, valid, 16)
    rows = math.ceil(valid / 8)
    # Padded rows hold values, as the subsampling's bias leaves them.
    hidden = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, window.encoded_frames, 32))).float()
    upstream = small_frame_cleaner(torch, surgery)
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
    torch, model = small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    _, _, masks, bias = padded_features(torch, surgery, window, valid, 16)
    rows = math.ceil(valid / 8)
    hidden = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, window.encoded_frames, 32))).float()
    held = torch.arange(window.encoded_frames) < rows
    _, _, blocks, _ = surgery.encoder_parts(model, window, small_frame_cleaner(torch, surgery))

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
    torch, model = small_model()
    surgery = load_script("surgery")
    window = surgery.Window(**SMALL_WINDOW)
    features, _, masks, bias = padded_features(torch, surgery, window, valid, 16)
    rows = math.ceil(valid / 8)
    upstream = small_frame_cleaner(torch, surgery)
    subsampling, cleaner, blocks, projection = surgery.encoder_parts(model, window, upstream)

    with torch.inference_mode():
        hidden = cleaner(subsampling(features[:, None], masks), masks)
        for block in blocks:
            hidden = block(hidden, masks, bias)
        actual = projection(hidden)
    expected = surgery.upstream_encoded(model, upstream, features[:, :valid].numpy())

    assert expected.shape == (1, rows, 24)
    np.testing.assert_allclose(actual[:, :rows].numpy(), expected, atol=1e-4, rtol=1e-4)
    assert not model.encoder.subsampling._forward_hooks


def test_predictor_and_joiner_match_the_upstream_decoder_step(load_script):
    torch, model = small_model()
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


@pytest.mark.parametrize(("scale_input", "error"), [(False, None), (True, "expected scale_input False, found True")])
def test_load_checkpoint_rejects_a_scaled_encoder_input(tmp_path, load_script, scale_input, error):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    surgery = load_script("surgery")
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
    processor = json.dumps({"feature_extractor": extractor})
    state_dict = {name: tensor.clone() for name, tensor in transformers.ParakeetForTDT(config).state_dict().items()}
    assets = {"config.json": config.to_json_string(), surgery.PROCESSOR_FILE: processor}
    bundle = {"state_dict": state_dict, "assets": assets}

    if error is None:
        model = surgery.load_checkpoint(bundle, tmp_path / "checkpoint")
        assert model.config.encoder_config.scale_input is False
    else:
        with pytest.raises(ValueError, match=error):
            surgery.load_checkpoint(bundle, tmp_path / "checkpoint")


def test_runtime_config_declares_the_encoder_tensors_channels_last(load_script):
    surgery = load_script("surgery")
    window = surgery.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)
    config = SimpleNamespace(
        decoder_hidden_size=640, num_decoder_layers=2, vocab_size=8193, durations=[0, 1, 2, 3, 4],
        blank_token_id=8192, max_symbols_per_step=10,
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

    surgery = load_script("surgery")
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
        surgery.validate_graph(path, inputs, outputs)
    else:
        with pytest.raises(ValueError, match=error):
            surgery.validate_graph(path, inputs, outputs)


def test_quantization_skips_calibration_and_scales_each_token(load_script):
    recipe = load_script("compile")

    recipe._quantization("w8a16")

    arguments = recipe.QuantizationParams.call_args.kwargs
    assert arguments["calibration_method"] is recipe.SkipCalibration.return_value
    assert arguments["activation_quantization_scheme"] is recipe.bfloat16_scheme.return_value
    assert arguments["per_token_quant"] is True
    recipe.quantization_scheme.assert_called_once_with(asymmetric=False, per_channel=True, bits=8)


def test_quantization_rejects_a_precision_no_profile_declares(load_script):
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="unsupported precision: w8a8"):
        recipe._quantization("w8a8")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("second MLA segment", "invalid MPK"),
        ("host plugin", "invalid MPK"),
        ("shared object", "invalid MPK"),
        ("missing input cast", "unexpected host stages"),
        ("other host kernel", "unexpected host stages"),
        ("input size", "MPK input interface"),
        ("output size", "MPK output interface"),
    ],
)
def test_audit_mpk_requires_one_mla_segment_the_casts_and_the_interface(tmp_path, load_script, change, error):
    recipe, surgery = load_script("compile"), load_script("surgery")
    window = recipe.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)
    manifest = mpk_manifest(window, surgery)
    plugins = manifest["plugins"]
    members = ["model.elf"]
    if change == "second MLA segment":
        plugins.insert(-1, {"processor": "MLA", "config_params": {}})
    if change == "host plugin":
        plugins.insert(0, {"processor": "A65", "config_params": {"kernel": "cast_transform", "params": {}}})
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


def test_encoder_compiles_without_calibration_data(tmp_path, load_script):
    recipe = load_script("compile")
    quantized = recipe.load_model.return_value.quantize.return_value
    build_dir = tmp_path / "compiled"

    def write_archive(**_):
        (build_dir / "nested").mkdir(parents=True)
        (build_dir / "nested" / "encoder_mpk.tar.gz").write_bytes(b"mpk")

    quantized.compile.side_effect = write_archive
    quantization = recipe._quantization("w8a16")

    archive = recipe._compile_encoder(tmp_path / "model.onnx", build_dir, "encoder", quantization)

    quantize = recipe.load_model.return_value.quantize.call_args.kwargs
    assert quantize["calibration_data"] is None and quantize["quantization_config"] is quantization
    assert quantize["model_name"] == "encoder" and quantize["log_level"] == recipe.compiler_log_level()
    assert quantized.compile.call_args.kwargs["log_level"] == recipe.compiler_log_level()
    assert archive == build_dir / "nested" / "encoder_mpk.tar.gz"


def test_export_phase_quantizes_the_cpu_graphs_and_keeps_the_runtime_files(tmp_path, load_script, monkeypatch):
    recipe = load_script("compile")
    graphs_dir, runtime_dir = tmp_path / "graphs", tmp_path / "model"
    runtime_dir.mkdir()
    window = recipe.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)

    def prepare_model(source, output_dir, given):
        assert (source, given) == (tmp_path / "weights.pth", window)
        output_dir.mkdir()
        for filename in recipe.SURGERY_RUNTIME_FILES:
            (output_dir / filename).write_text(filename)
        return {name: output_dir / filename for name, filename in recipe.GRAPHS.items()}

    quantized = []
    monkeypatch.setattr(recipe, "prepare_model", prepare_model)
    monkeypatch.setattr(recipe, "quantize_cpu_graph", lambda *paths: quantized.append(paths))

    recipe._export_phase(tmp_path / "weights.pth", graphs_dir, runtime_dir, window)

    assert quantized == [
        (graphs_dir / "predictor.onnx", runtime_dir / "predictor_cpu_int8.onnx"),
        (graphs_dir / "joiner.onnx", runtime_dir / "joiner_cpu_int8.onnx"),
    ]
    assert sorted(path.name for path in runtime_dir.iterdir()) == sorted(recipe.SURGERY_RUNTIME_FILES)


def test_cpu_quantization_keeps_the_graph_interface(tmp_path, load_script):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from model_registry.dependencies import onnx_opset_version
    from onnx import TensorProto, helper, numpy_helper

    recipe = load_script("compile")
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

    recipe.quantize_cpu_graph(source, destination)

    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_inputs()] == ["encoder_frame"]
    assert [(item.name, item.shape) for item in session.get_outputs()] == [("logits", [1, 1, 16])]
    # Compare the stored INT8 weights, not one CPU's arithmetic: x86 MatMulInteger kernels can saturate u8×s8 sums.
    stored = {item.name: numpy_helper.to_array(item) for item in onnx.load(destination).graph.initializer}
    assert stored["weight_scale"].shape == (16,)
    restored = (stored["weight_quantized"].astype(np.float32) - stored["weight_zero_point"]) * stored["weight_scale"]
    np.testing.assert_allclose(restored, weights, atol=float(stored["weight_scale"].max()) / 2 + 1e-6, rtol=0)


@pytest.mark.parametrize("profile_id", ["w8a16"])
def test_recipe_writes_the_package_of_each_declared_build_profile(
    tmp_path, load_script, model_dir, monkeypatch, profile_id
):
    from model_registry.artifact import validate_compile_outputs

    recipe = load_script("compile")
    phases = []

    def run_phase(name, target, *, source, graphs_dir, runtime_dir, window):
        phases.append((target, source, window))
        for filename in (*recipe.CPU_GRAPHS.values(), *recipe.SURGERY_RUNTIME_FILES):
            (runtime_dir / filename).write_bytes(filename.encode())

    def compile_encoder(graph, build_dir, name, quantization):
        build_dir.mkdir()
        return write_mpk(build_dir / f"{name}_mpk.tar.gz", {})

    monkeypatch.setattr(recipe, "_run_phase", run_phase)
    monkeypatch.setattr(recipe, "_compile_encoder", compile_encoder)
    monkeypatch.setattr(recipe, "audit_mpk", lambda archive, window: None)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    output_dir = tmp_path / "output"

    archive = recipe.compile_model(tmp_path / "weights.pth", output_dir, profile_id)

    assert archive == output_dir / "model" / f"{recipe.MODEL_ID}_{profile_id}_mpk.tar.gz"
    assert phases == [(recipe._export_phase, tmp_path / "weights.pth", recipe.Window(10, 2, 2))]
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
    notice = (output_dir / "model" / recipe.NOTICE_FILE).read_text()
    assert "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro" in notice and "{" not in notice
    assert f"Attribution: {load_model(model_dir)['license']['attribution']}\n" in notice
    assert sorted(path.name for path in output_dir.iterdir()) == ["compile-outputs.json", "model"]


def test_recipe_rejects_an_undeclared_build_profile(tmp_path, load_script):
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.compile_model(tmp_path / "weights.pth", tmp_path / "output", "w32a32")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("invocation", "one invocation named after it"),
        ("suffix", "must be the verified weights.pth"),
        ("missing", "model does not exist"),
    ],
)
def test_command_line_accepts_only_what_the_runner_passes(tmp_path, load_script, capsys, change, error):
    recipe = load_script("compile")
    source = tmp_path / ("model.onnx" if change == "suffix" else "weights.pth")
    if change != "missing":
        source.write_bytes(b"checkpoint")
    invocation = "other" if change == "invocation" else "w8a16"
    argv = ["--model", str(source), "--output-dir", str(tmp_path / "out"), "--build-profile", "w8a16"]
    argv += ["--compile-invocation", invocation]

    if error is None:
        args = recipe.parse_arguments(argv)
        assert (args.model, args.output_dir, args.build_profile) == (source.resolve(), tmp_path / "out", "w8a16")
    else:
        with pytest.raises(SystemExit):
            recipe.parse_arguments(argv)
        assert error in capsys.readouterr().err


@pytest.mark.parametrize("changed_file", ["performance.py", "accuracy.py"])
def test_benchmark_script_changes_do_not_recompile(tmp_path, model_dir, changed_file):
    root = model_dir.parents[1]
    for name in ("schemas", "taxonomies", "datasets", "deps"):
        shutil.copytree(root / name, tmp_path / name)
    target = tmp_path / "models" / model_dir.name
    shutil.copytree(model_dir, target)
    for name in COMPILE_TOOLING:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    conversion = conversion_fingerprint(tmp_path, load_model(target))
    selected = {model_dir.name: {"conversion_fingerprint": conversion, "sha256": "a" * 64}}

    def compiled():
        return compile_fingerprint(tmp_path, model_dir.name, "w8a16", "w8a16", "test", conversion_sources=selected)

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# changed\n")

    assert compiled() == before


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
