"""surgery.py's clip sizes and rewrites, and compile.py's quantization, package audit and outputs."""

import json
import math
import shutil

import numpy as np
import pytest
from model_registry.conversion import conversion_fingerprint
from model_registry.errors import ValidationError
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import load_model
from model_registry.runtime_files import read_runtime_files

# A clip short enough for a random model: 200 log-mel frames and 25 encoder rows.
SMALL_FRAMES = 200
# Log-mel frames that hold audio: a full clip, and one that ends between two encoder rows.
VALID_FRAMES = [200, 83]
# The 35 s clip of the pinned processor and the cross-attention keys and values of its 4 decoder layers of 1024.
CLIP = {"mel_frames": 3500, "state_size": 8192}
DECODER = {"layers": 4, "heads": 8, "key_value_heads": 4, "head_size": 128, "max_tokens": 512, "vocabulary": 16384}


def small_model(tmp_path):
    """A random two-block Cohere ASR v2 model from the upstream classes, its configuration as config.json holds it,
    and its tensors under the checkpoint's own names."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.cohere_asr_v2")
    safetensors = pytest.importorskip("safetensors.torch")
    encoder = dict(
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_mel_bins=16,
        subsampling_conv_channels=8,
    )
    decoder = dict(
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=40,
        encoder_hidden_size=32,
    )
    config = transformers.CohereAsrV2Config(
        encoder_config=encoder,
        decoder_config=decoder,
        vocab_size=40,
        alignment_head_config={"word_timestamp_layer": 1, "word_boundary_layer": 1},
    )
    torch.manual_seed(0)
    model = transformers.CohereAsrV2ForConditionalGeneration(config).eval()
    # Upstream starts these at one or zero, which would leave the rewrite's handling of them untested.
    for name, value in model.named_parameters():
        if "norm" in name:
            torch.nn.init.normal_(value, 1.0 if name.endswith("weight") else 0.0, 0.2)
    for block in model.model.encoder.layers:
        torch.nn.init.normal_(block.conv.norm.running_mean)
        block.conv.norm.running_var.uniform_(0.5, 2.0)
    model.save_pretrained(tmp_path / "small")
    tensors = safetensors.load_file(tmp_path / "small" / "model.safetensors")
    # save_pretrained writes the checkpoint's names under the model's own prefix.
    state = {name.removeprefix("model."): tensor for name, tensor in tensors.items()}
    config = config.to_dict()
    # The pinned config.json also declares these, which transformers' configuration class keeps no field for.
    config["encoder_config"].update(
        subsampling_act="silu", feed_forward_residual_scale=0.5, qk_norm=True, attention_output_bias=True
    )
    return torch, model, config, state


def runtime_config(load_script):
    surgery = load_script("surgery")
    config = {"decoder_start_token_id": 13764, "eos_token_id": 3}
    return surgery.runtime_config(surgery.Clip(**CLIP), surgery.Decoder(**DECODER), config)


def test_clip_sizes_follow_the_processors_longest_clip(load_script):
    surgery = load_script("surgery")

    clip = surgery.Clip(**CLIP)

    assert (clip.stage_frames, clip.mask_offsets) == ((1750, 875, 438), (0, 1760, 2640))
    assert clip.input_shapes == {
        "features": [1, 1, 3500, 128],
        "padding_masks": [1, 1, 3088, 1],
        "attention_bias": [1, 1, 1, 448],
    }
    assert clip.output_shape == [1, 438, 8192]


def test_decoder_step_shapes_hold_a_grouped_cache_of_every_position_and_per_layer_cross_inputs(load_script):
    surgery = load_script("surgery")

    shapes = surgery.Decoder(**DECODER).shapes(surgery.Clip(**CLIP))

    assert shapes == {
        "token": [1, 1],
        "position": [1],
        "past_keys": [4, 4, 128, 512],
        "past_values": [4, 4, 512, 128],
        "self_bias": [1, 1, 512],
        "cross_keys": [4, 8, 128, 438],
        "cross_values": [4, 8, 438, 128],
        "cross_bias": [1, 1, 438],
        "logits": [1, 16384],
        "next_keys": [4, 4, 128, 1],
        "next_values": [4, 4, 1, 128],
    }


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("no qk norm", "expected encoder qk_norm True"),
        ("ungrouped heads", "group evenly"),
        ("untied embeddings", "expected tie_word_embeddings True"),
    ],
)
def test_read_sizes_rejects_a_configuration_the_rewrite_does_not_cover(tmp_path, load_script, change, error):
    _, _, config, _ = small_model(tmp_path)
    surgery = load_script("surgery")
    # The frontend's bin count, which the small model shrinks.
    config["encoder_config"]["num_mel_bins"] = 128
    if change == "no qk norm":
        config["encoder_config"]["qk_norm"] = False
    if change == "ungrouped heads":
        config["decoder_config"]["num_key_value_heads"] = 3
    if change == "untied embeddings":
        config["tie_word_embeddings"] = False
    processor = {"feature_extractor": {"sampling_rate": 16000, "hop_length": 160, "max_audio_clip_s": 2}}
    assets = {
        "config.json": json.dumps(config),
        "processor_config.json": json.dumps(processor),
        "generation_config.json": json.dumps({"max_length": 24}),
    }

    if error is None:
        _, clip, steps = surgery.read_sizes(assets)
        assert (clip.mel_frames, clip.state_size) == (SMALL_FRAMES, 128)
        assert (steps.layers, steps.heads, steps.key_value_heads, steps.head_size, steps.max_tokens) == (2, 4, 2, 8, 24)
    else:
        with pytest.raises(ValueError, match=error):
            surgery.read_sizes(assets)


def test_padding_inputs_mark_the_rows_that_hold_audio(load_script):
    surgery = load_script("surgery")

    masks, bias = surgery.padding_inputs(surgery.Clip(**CLIP), 995)

    assert np.flatnonzero(masks).tolist() == [*range(0, 498), *range(1760, 2009), *range(2640, 2765)]
    assert np.flatnonzero(bias).tolist() == list(range(125, 448))
    assert set(bias.ravel().tolist()) == {0.0, surgery.MASKED_ATTENTION_BIAS}


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_rewritten_encoder_matches_upstreams_cross_attention_states(
    tmp_path, load_script, padded_speech_features, valid
):
    torch, model, config, state = small_model(tmp_path)
    surgery = load_script("surgery")
    clip = surgery.Clip(mel_frames=SMALL_FRAMES, state_size=128)
    features, attention_mask, masks, bias = padded_speech_features(torch, surgery, clip, valid, 16)
    rows = math.ceil(valid / 8)

    with torch.inference_mode():
        actual = surgery.encoder_module(state, config, clip)(features[:, None], masks, bias)
        encoded = model.model.encoder(features, attention_mask=attention_mask).last_hidden_state
        projected = model.model.multi_modal_projector(encoded)
        expected = []
        for layer in model.model.decoder.layers:
            attention = layer.encoder_attn
            keys = attention.k_proj(projected).unflatten(-1, (-1, attention.head_dim))
            expected += [attention.k_norm(keys).flatten(-2), attention.v_proj(projected)]
        expected = torch.cat(expected, dim=-1)

    assert actual.shape == (1, 25, 128)
    np.testing.assert_allclose(actual[:, :rows].numpy(), expected[:, :rows].numpy(), atol=1e-4, rtol=1e-4)


def test_decoder_step_matches_upstreams_logits_token_by_token(tmp_path, load_script, padded_speech_features):
    torch, model, config, state = small_model(tmp_path)
    surgery = load_script("surgery")
    clip = surgery.Clip(mel_frames=SMALL_FRAMES, state_size=128)
    steps = surgery.Decoder(layers=2, heads=4, key_value_heads=2, head_size=8, max_tokens=24, vocabulary=40)
    valid = VALID_FRAMES[1]
    features, attention_mask, masks, bias = padded_speech_features(torch, surgery, clip, valid, 16)
    tokens = [5, 7, 11, 2, 30, 19]
    step = surgery.decoder_module(state, config, steps)
    keys, values = torch.zeros(steps.key_cache_shape), torch.zeros(steps.value_cache_shape)
    self_bias = torch.full([1, 1, steps.max_tokens], surgery.MASKED_ATTENTION_BIAS)
    cross_bias = torch.zeros(1, 1, clip.encoded_frames)
    cross_bias[..., math.ceil(valid / 8) :] = surgery.MASKED_ATTENTION_BIAS

    with torch.inference_mode():
        cross_states = surgery.encoder_module(state, config, clip)(features[:, None], masks, bias)
        cross_keys, cross_values = map(torch.from_numpy, surgery.cross_attention_inputs(cross_states.numpy(), steps))
        encoded = model.model.encoder(features, attention_mask=attention_mask).last_hidden_state
        expected = model(
            encoder_outputs=(encoded,), attention_mask=attention_mask, decoder_input_ids=torch.tensor([tokens])
        ).logits[0]
        actual = []
        for position, token in enumerate(tokens):
            logits, next_keys, next_values = step(
                torch.tensor([[token]]),
                torch.tensor([position]),
                keys,
                values,
                self_bias,
                cross_keys,
                cross_values,
                cross_bias,
            )
            keys[..., position], values[:, :, position] = next_keys[..., 0], next_values[:, :, 0]
            self_bias[..., position] = 0
            actual.append(logits[0])

    assert next_keys.shape == (2, 2, 8, 1) and next_values.shape == (2, 2, 1, 8)
    np.testing.assert_allclose(torch.stack(actual).numpy(), expected.numpy(), atol=1e-4, rtol=1e-4)


def test_runtime_config_declares_the_encoder_tensors_channels_last(load_script):
    config = runtime_config(load_script)

    assert config["inputs"] == [
        {"name": "features", "shape": [1, 3500, 128, 1]},
        {"name": "padding_masks", "shape": [1, 3088, 1, 1]},
        {"name": "attention_bias", "shape": [1, 1, 448, 1]},
    ]
    assert config["outputs"] == [{"name": "cross_states", "shape": [1, 438, 8192]}]
    assert config["padding_mask_segments"][1] == {"stride": 4, "offset": 1760, "frames": 875}
    assert (config["key_cache_shape"], config["value_cache_shape"]) == ([4, 4, 128, 512], [4, 4, 512, 128])
    assert (config["cross_keys_shape"], config["cross_values_shape"]) == ([4, 8, 128, 438], [4, 8, 438, 128])
    assert (config["decoder_start_token_id"], config["eos_token_id"]) == (13764, 3)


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
def test_audit_mpk_requires_one_mla_segment_the_casts_and_the_interface(
    tmp_path, load_script, encoder_mpk_manifest, write_mpk, change, error
):
    recipe, surgery = load_script("compile"), load_script("surgery")
    config = runtime_config(load_script)
    manifest = encoder_mpk_manifest(surgery.Clip(**CLIP), surgery)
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
        recipe.audit_mpk(archive, config)
    else:
        with pytest.raises(RuntimeError, match=error):
            recipe.audit_mpk(archive, config)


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


def test_export_phase_quantizes_the_decoder_and_keeps_the_runtime_files(tmp_path, load_script, monkeypatch):
    recipe = load_script("compile")
    graphs_dir, runtime_dir = tmp_path / "graphs", tmp_path / "model"
    runtime_dir.mkdir()

    def prepare_model(source, output_dir):
        assert source == tmp_path / "weights.pth"
        output_dir.mkdir()
        for filename in recipe.SURGERY_RUNTIME_FILES:
            (output_dir / filename).write_text(filename)
        return {name: output_dir / filename for name, filename in recipe.GRAPHS.items()}

    quantized = []
    monkeypatch.setattr(recipe, "prepare_model", prepare_model)
    monkeypatch.setattr(recipe, "quantize_cpu_graph", lambda *paths: quantized.append(paths))

    recipe._export_phase(tmp_path / "weights.pth", graphs_dir, runtime_dir)

    assert quantized == [(graphs_dir / "decoder.onnx", runtime_dir / "decoder_cpu_int8.onnx")]
    assert sorted(path.name for path in runtime_dir.iterdir()) == sorted(recipe.SURGERY_RUNTIME_FILES)


def test_cpu_quantization_keeps_the_graph_interface_and_quantizes_the_tied_embedding(tmp_path, load_script):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from model_registry.dependencies import onnx_opset_version
    from onnx import TensorProto, helper, numpy_helper

    recipe = load_script("compile")
    source, destination = tmp_path / "decoder.onnx", tmp_path / "decoder_cpu_int8.onnx"
    embedding = np.random.default_rng(440).normal(size=(16, 32)).astype(np.float32)
    # The token's row of the embedding, then the logits from the same table, as the decoder's tied output.
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["embedding", "token"], ["hidden"]),
            helper.make_node("Transpose", ["embedding"], ["projection"], perm=[1, 0]),
            helper.make_node("MatMul", ["hidden", "projection"], ["logits"]),
        ],
        "decoder",
        [helper.make_tensor_value_info("token", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 16])],
        [numpy_helper.from_array(embedding, "embedding")],
    )
    opset = [helper.make_opsetid("", onnx_opset_version())]
    onnx.save(helper.make_model(graph, opset_imports=opset, ir_version=8), source)

    recipe.quantize_cpu_graph(source, destination)

    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_inputs()] == ["token"]
    assert [(item.name, item.shape) for item in session.get_outputs()] == [("logits", [1, 16])]
    model = onnx.load(destination)
    assert not {"Gather", "MatMul"} & {node.op_type for node in model.graph.node if "embedding" in node.input}
    assert all(tensor.data_type != TensorProto.FLOAT or tensor.dims != [16, 32] for tensor in model.graph.initializer)


@pytest.mark.parametrize("profile_id", ["w8a16"])
def test_recipe_writes_the_package_of_each_declared_build_profile(
    tmp_path, load_script, monkeypatch, write_mpk, profile_id
):
    from model_registry.artifact import validate_compile_outputs

    recipe = load_script("compile")
    phases, audited = [], []

    def run_phase(name, target, *, source, graphs_dir, runtime_dir):
        phases.append((target, source))
        for filename in (*recipe.CPU_GRAPHS.values(), *recipe.SURGERY_RUNTIME_FILES):
            (runtime_dir / filename).write_bytes(filename.encode())
        (runtime_dir / recipe.RUNTIME_CONFIG_FILE).write_text('{"inputs": []}')

    def compile_encoder(graph, build_dir, name, quantization):
        build_dir.mkdir()
        return write_mpk(build_dir / f"{name}_mpk.tar.gz", {})

    monkeypatch.setattr(recipe, "_run_phase", run_phase)
    monkeypatch.setattr(recipe, "_compile_encoder", compile_encoder)
    monkeypatch.setattr(recipe, "audit_mpk", lambda archive, config: audited.append(config))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    output_dir = tmp_path / "output"

    archive = recipe.compile_model(tmp_path / "weights.pth", output_dir, profile_id)

    assert archive == output_dir / "model" / f"{recipe.MODEL_ID}_{profile_id}_mpk.tar.gz"
    assert phases == [(recipe._export_phase, tmp_path / "weights.pth")]
    assert audited == [{"inputs": []}]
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
    assert "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano" in notice and "{" not in notice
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
        "model/decoder_cpu_int8.onnx",
        "model/tokenizer.json",
        "model/processor_config.json",
        "model/frontend.npz",
        "model/runtime_config.json",
        "model/NOTICE.txt",
    }
    config = json.loads((component / "runtime_config.json").read_text())
    assert [port["name"] for port in config["inputs"]] == ["features", "padding_masks", "attention_bias"]
    assert config["outputs"] == [{"name": "cross_states", "shape": [1, 438, 8192]}]
    with np.load(component / "frontend.npz") as frontend:
        assert frontend["mel_filters"].shape == (128, 257) and frontend["window"].shape == (400,)
    graph = onnx.load(component / "decoder_cpu_int8.onnx").graph
    operators = {node.op_type for node in graph.node}
    assert any(tensor.data_type == onnx.TensorProto.INT8 for tensor in graph.initializer)
    # Attention multiplies runtime inputs, which stay float; every product with a constant weight is quantized.
    constants = {tensor.name for tensor in graph.initializer}
    constants |= {output for node in graph.node if node.op_type == "Constant" for output in node.output}
    products = (node for node in graph.node if node.op_type in {"MatMul", "Gemm"})
    float_weights = [node.name for node in products if constants & {*node.input}]
    assert float_weights == [] and "MatMulInteger" in operators
