"""Check Cohere clip sizes, graph rewrites, quantization, package audit and outputs."""

import json
import math
import sys

import numpy as np
import pytest
from model_registry.errors import ValidationError
from model_registry.model import conversion_outputs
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


def padded_speech_features(torch, surgery, clip, valid, bins):
    """Express padded audio in both the upstream attention mask and the encoder's masks and bias."""
    features = torch.from_numpy(np.random.default_rng(valid).normal(size=(1, clip.mel_frames, bins))).float()
    features[:, valid:] = 0
    masks, bias = (torch.from_numpy(value) for value in surgery.padding_inputs(clip, valid))
    return features, (torch.arange(clip.mel_frames)[None] < valid).long(), masks, bias


@pytest.mark.parametrize("valid", VALID_FRAMES)
def test_rewritten_encoder_matches_upstreams_cross_attention_states(tmp_path, load_script, valid):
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


def test_decoder_step_matches_upstreams_logits_token_by_token(tmp_path, load_script):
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
        ("token type", "expects token as INT64"),
    ],
)
def test_decoder_requires_the_declared_mixed_type_interface(tmp_path, load_script, change, error):
    onnx = pytest.importorskip("onnx")
    from model_registry.dependencies import onnx_opset_version
    from onnx import TensorProto, helper

    surgery = load_script("surgery")
    inputs, outputs = {"token": [1], "embedding": [3, 2]}, {"hidden": [1, 2]}
    token_type = TensorProto.FLOAT if change == "token type" else TensorProto.INT64
    ports = [
        helper.make_tensor_value_info("token", token_type, inputs["token"]),
        helper.make_tensor_value_info("embedding", TensorProto.FLOAT, inputs["embedding"]),
    ]
    if change == "input order":
        ports.reverse()

    graph = helper.make_graph(
        [helper.make_node("Gather", ["embedding", "token"], ["hidden"])],
        "decoder",
        ports,
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, 3] if change == "output shape" else [1, 2])],
    )
    opset = onnx_opset_version() - (change == "opset")
    path = tmp_path / "graph.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8), path)

    if error is None:
        surgery.validate_decoder(path, inputs, outputs)
    else:
        with pytest.raises(ValueError, match=error):
            surgery.validate_decoder(path, inputs, outputs)


@pytest.mark.parametrize("profile_id", ["w8a16"])
def test_quantization_skips_calibration_and_scales_each_token(model_dir, load_script, profile_id):
    recipe = load_script("compile")
    parameters = recipe.component_parameters(model_dir, profile_id, recipe.COMPONENT_ID)
    defines = sys.modules["afe.apis.defines"]

    config = recipe.quantization_config(parameters)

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


def encoder_mpk_manifest(clip, surgery):
    inputs = [{"name": name, "size": math.prod(shape) * 4} for name, shape in clip.input_shapes.items()]
    casts = [
        {"processor": "EV74", "config_params": {"kernel": "cast_transform", "params": {"out_dtype": "bfloat16"}}}
        for _ in inputs
    ]
    output = {"name": surgery.OUTPUT, "size": math.prod(clip.output_shape) * 4}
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
        ("CPU", "invalid MPK"),
        ("duplicate input", "MPK input interface"),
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
    config = runtime_config(load_script)
    manifest = encoder_mpk_manifest(surgery.Clip(**CLIP), surgery)
    plugins = manifest["plugins"]
    members = ["model.elf"]
    if change == "second MLA segment":
        plugins.insert(-1, {"processor": "MLA", "config_params": {}})
    if change == "host plugin":
        plugins.insert(0, {"processor": "A65", "config_params": {"kernel": "cast_transform", "params": {}}})
    if change == "CPU":
        plugins[0]["processor"] = "CPU"
    if change == "duplicate input":
        manifest["input_nodes"].append(manifest["input_nodes"][0])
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
    quantization = sys.modules["afe.apis.defines"].QuantizationParams.return_value

    recipe.compile_encoder(tmp_path / "model.onnx", build_dir, "encoder", {"precision": "w8a16"})
    archive = recipe.find_encoder_mpk(build_dir)

    quantize = recipe.load_model.return_value.quantize.call_args.kwargs
    assert quantize["calibration_data"] is None and quantize["quantization_config"] is quantization
    assert quantize["model_name"] == "encoder" and quantize["log_level"] == recipe.compiler_log_level()
    assert quantized.compile.call_args.kwargs["log_level"] == recipe.compiler_log_level()
    assert archive == build_dir / "nested" / "encoder_mpk.tar.gz"


def test_cpu_quantization_keeps_the_graph_interface_and_quantizes_the_tied_embedding(tmp_path, load_script):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from model_registry.dependencies import onnx_opset_version
    from onnx import TensorProto, helper, numpy_helper

    recipe = load_script("quantize")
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


@pytest.fixture
def converted_files(tmp_path, model_dir, load_script):
    directory = tmp_path / "converted"
    directory.mkdir()
    files = {name: directory / name for name in conversion_outputs(model_dir)}
    for name, path in files.items():
        path.write_bytes(name.encode())
    files["runtime_config.json"].write_text(json.dumps(runtime_config(load_script)))
    return files


@pytest.mark.parametrize("profile_id", ["w8a16"])
def test_recipe_writes_the_package_of_each_declared_build_profile(
    tmp_path, load_script, monkeypatch, write_mpk, converted_files, profile_id
):
    from model_registry.artifact import validate_compile_outputs

    recipe = load_script("compile")
    compiled, quantized, audited = [], [], []
    original = {name: path.read_bytes() for name, path in converted_files.items()}

    def quantize_cpu_graph(graph, destination):
        quantized.append(graph)
        destination.write_bytes(b"int8 decoder")

    def compile_encoder(graph, build_dir, name, parameters):
        assert parameters["precision"] == "w8a16"
        compiled.append(graph)
        build_dir.mkdir()
        write_mpk(build_dir / f"{name}_mpk.tar.gz", {})

    monkeypatch.setattr(recipe, "quantize_cpu_graph", quantize_cpu_graph)
    monkeypatch.setattr(recipe, "compile_encoder", compile_encoder)
    monkeypatch.setattr(recipe, "audit_mpk", lambda archive, config: audited.append(config))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    output_dir = tmp_path / "output"

    archive = recipe.compile_model(converted_files, output_dir, profile_id)

    assert archive == output_dir / "model" / f"{recipe.MODEL_ID}_{profile_id}_mpk.tar.gz"
    assert compiled == [converted_files["model.onnx"]]
    assert quantized == [converted_files["decoder.onnx"]]
    assert audited == [runtime_config(load_script)]
    assert (archive.parent / "decoder_cpu_int8.onnx").read_bytes() == b"int8 decoder"
    for filename in load_script("surgery").RUNTIME_FILES:
        assert (archive.parent / filename).read_bytes() == original[filename]
    assert {path.name: path.read_bytes() for path in (tmp_path / "converted").iterdir()} == original
    manifest = validate_compile_outputs(
        output_dir / "compile-outputs.json",
        output_dir,
        model_id=recipe.MODEL_ID,
        build_profile_id=profile_id,
        compile_invocation_id=profile_id,
        component_ids=["model"],
    )
    assert sorted(item["path"] for item in manifest["runtime_files"]) == sorted(
        f"model/{filename}"
        for filename in (*load_script("surgery").RUNTIME_FILES, "decoder_cpu_int8.onnx", "NOTICE.txt")
    )
    notice = (output_dir / "model" / "NOTICE.txt").read_text()
    assert "Cohere Labs" in notice and "Apache-2.0" in notice
    assert "rewrites the encoder graph" in notice and "quantizes" in notice
    assert "Revision:" not in notice and "{" not in notice
    assert sorted(path.name for path in output_dir.iterdir()) == ["compile-outputs.json", "model"]


def test_failed_decoder_quantization_leaves_no_package(tmp_path, load_script, monkeypatch, converted_files):
    recipe = load_script("compile")
    output_dir = tmp_path / "output"

    def reject_decoder(graph, destination):
        raise RuntimeError(f"cannot quantize {graph.name}")

    monkeypatch.setattr(recipe, "quantize_cpu_graph", reject_decoder)

    with pytest.raises(RuntimeError, match="cannot quantize decoder.onnx"):
        recipe.compile_model(converted_files, output_dir, "w8a16")

    recipe.load_model.assert_not_called()
    assert not output_dir.exists()


def test_recipe_rejects_an_undeclared_build_profile(tmp_path, load_script):
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.compile_model({}, tmp_path / "output", "w32a32")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("invocation", "one invocation named after it"),
        ("checkpoint", "pass one --model per conversion output"),
        ("only encoder", "pass one --model per conversion output"),
        ("missing", "model does not exist"),
    ],
)
def test_command_line_accepts_only_what_the_runner_passes(
    tmp_path, load_script, monkeypatch, converted_files, capsys, change, error
):
    recipe = load_script("compile")
    # The runner can pass a symlink to a content-addressed file with no extension.
    decoder = converted_files["decoder.onnx"]
    digest = decoder.rename(tmp_path / "digest")
    decoder.symlink_to(digest)
    paths = list(reversed(converted_files.values()))
    if change == "checkpoint":
        paths = [tmp_path / "weights.pth"]
        paths[0].write_bytes(b"checkpoint")
    if change == "only encoder":
        paths = [converted_files["model.onnx"]]
    if change == "missing":
        converted_files["frontend.npz"].unlink()
    invocation = "other" if change == "invocation" else "w8a16"
    models = [item for path in paths for item in ("--model", str(path))]
    argv = ["compile.py", *models, "--output-dir", str(tmp_path / "out"), "--build-profile", "w8a16"]
    monkeypatch.setattr("sys.argv", [*argv, "--compile-invocation", invocation])
    compiled = []
    monkeypatch.setattr(recipe, "compile_model", lambda *args: compiled.append(args) or tmp_path / "mpk")

    if error is None:
        assert recipe.main() == 0
        expected = {name: path.resolve() for name, path in converted_files.items()}
        assert compiled == [(expected, tmp_path / "out", "w8a16")]
    else:
        with pytest.raises(SystemExit):
            recipe.main()
        assert error in capsys.readouterr().err
        assert compiled == []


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
