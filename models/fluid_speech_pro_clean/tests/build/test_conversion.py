"""convert.py renames the NeMo checkpoint's tensors to transformers' names, keeps the frame cleaner, folds clean
mode's adapter into the weights as fluid_speech.py does, and adds the upstream log-mel frontend arrays."""

import hashlib
import io
import json
import shutil
import tarfile

import pytest
from model_registry.conversion import conversion_fingerprint
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import load_model

# The pinned processor_config.json's feature extractor, which a local feature extractor is built from.
FEATURE_EXTRACTOR = {
    "feature_extractor_type": "ParakeetFeatureExtractor",
    "feature_size": 128,
    "hop_length": 160,
    "n_fft": 512,
    "preemphasis": 0.97,
    "sampling_rate": 16000,
    "win_length": 400,
}
# The pinned NeMo checkpoint's preprocessor settings, which FEATURE_EXTRACTOR describes.
NEMO_PREPROCESSOR = {
    "sample_rate": 16000,
    "normalize": "per_feature",
    "window_size": 0.025,
    "window_stride": 0.01,
    "window": "hann",
    "features": 128,
    "n_fft": 512,
    "log": True,
    "frame_splicing": 1,
    "dither": 1e-05,
    "pad_to": 0,
    "pad_value": 0.0,
}
# transformers' tensor names and the NeMo names they come from, in the order that turns one into the other.
NEMO_NAMES = (
    ("encoder.subsampling.layers.", "encoder.pre_encode.conv."),
    ("encoder.subsampling.linear.", "encoder.pre_encode.out."),
    (".conv.norm.", ".conv.batch_norm."),
    ("relative_k_proj", "linear_pos"),
    ("q_proj", "linear_q"),
    ("k_proj", "linear_k"),
    ("v_proj", "linear_v"),
    ("o_proj", "linear_out"),
    ("bias_u", "pos_bias_u"),
    ("bias_v", "pos_bias_v"),
    ("decoder.embedding.", "decoder.prediction.embed."),
    ("decoder.lstm.", "decoder.prediction.dec_rnn.lstm."),
    ("decoder.decoder_projector.", "joint.pred."),
    ("encoder_projector.", "joint.enc."),
    ("joint.head.", "joint.joint_net.2."),
)
HIDDEN_SIZE, CLEANER_SIZE, CLEANER_KERNEL = 32, 16, 5
# Clean mode's adapter rank and alpha in the small checkpoint. Their scale, alpha / rank, is 3.0, so a fold that
# hard-codes the pinned checkpoint's 64 / 32 fails.
ADAPTER_RANK, ADAPTER_ALPHA = 4, 12.0
# The NeMo modules clean mode adapts in each Conformer block, as the pinned checkpoint's clean_mode tensors name them.
ADAPTED_NEMO_MODULES = (
    "self_attn.linear_q",
    "self_attn.linear_k",
    "self_attn.linear_v",
    "self_attn.linear_out",
    "self_attn.linear_pos",
    "feed_forward1.linear1",
    "feed_forward1.linear2",
    "feed_forward2.linear1",
    "feed_forward2.linear2",
    "conv.pointwise_conv1",
    "conv.pointwise_conv2",
)


def declared_source(model_dir):
    return load_model(model_dir)["conversion"]["default"]["source"]


def small_config():
    """A two-block Parakeet TDT configuration, small enough to build in a test."""
    transformers = pytest.importorskip("transformers")
    encoder = transformers.ParakeetEncoderConfig(
        hidden_size=HIDDEN_SIZE,
        intermediate_size=4 * HIDDEN_SIZE,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_mel_bins=16,
        subsampling_conv_channels=8,
        scale_input=False,
        attention_bias=False,
    )
    return transformers.ParakeetTDTConfig(
        encoder_config=encoder, decoder_hidden_size=24, num_decoder_layers=2, vocab_size=11, blank_token_id=10
    )


def nemo_config(config):
    """The NeMo model configuration of the model `config` describes, with its frame cleaner after the subsampling."""
    encoder = config.encoder_config
    return {
        "encoder": {
            "feat_in": encoder.num_mel_bins,
            "n_layers": encoder.num_hidden_layers,
            "d_model": encoder.hidden_size,
            "n_heads": encoder.num_attention_heads,
            "subsampling": "dw_striding",
            "subsampling_factor": encoder.subsampling_factor,
            "subsampling_conv_channels": encoder.subsampling_conv_channels,
            "ff_expansion_factor": encoder.intermediate_size // encoder.hidden_size,
            "conv_kernel_size": encoder.conv_kernel_size,
            "pos_emb_max_len": encoder.max_position_embeddings,
            "xscaling": encoder.scale_input,
            "use_bias": encoder.attention_bias,
        },
        "decoder": {
            "prednet": {"pred_hidden": config.decoder_hidden_size, "pred_rnn_layers": config.num_decoder_layers}
        },
        "decoding": {"durations": list(config.durations)},
        "preprocessor": dict(NEMO_PREPROCESSOR),
        "labels": [f"label{index}" for index in range(config.vocab_size - 1)],
        "fluid_speech": {
            "insert": "pre",
            "insert_dim": CLEANER_SIZE,
            "insert_kernel": CLEANER_KERNEL,
            "clean_mode": {"rank": ADAPTER_RANK, "alpha": ADAPTER_ALPHA},
        },
    }


def feature_extractor():
    """A feature extractor with the pinned processor_config.json's settings."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("librosa")
    settings = {key: value for key, value in FEATURE_EXTRACTOR.items() if key != "feature_extractor_type"}
    return transformers.ParakeetFeatureExtractor(**settings)


def nemo_frontend_tensors(convert):
    """NeMo's log-mel filters and window as the pinned checkpoint stores them, equal to the bundled arrays."""
    frontend = convert.frontend_arrays(feature_extractor())
    frontend["mel_filters"] = frontend["mel_filters"][None]
    return {nemo: frontend[name] for nemo, name in convert.NEMO_FRONTEND_TENSORS.items()}


def nemo_name(name):
    for hf, nemo in NEMO_NAMES:
        name = name.replace(hf, nemo)
    return name


def frame_cleaner_tensors(torch):
    shapes = {
        "ln.weight": [HIDDEN_SIZE],
        "ln.bias": [HIDDEN_SIZE],
        "down.weight": [CLEANER_SIZE, HIDDEN_SIZE],
        "down.bias": [CLEANER_SIZE],
        "mix.weight": [CLEANER_SIZE, 1, CLEANER_KERNEL],
        "mix.bias": [CLEANER_SIZE],
        "up.weight": [HIDDEN_SIZE, CLEANER_SIZE],
        "up.bias": [HIDDEN_SIZE],
    }
    generator = torch.Generator().manual_seed(0)
    return {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}


def adapter_tensors(torch, nemo_tensors, layers):
    """Random clean mode tensors for the NeMo checkpoint `nemo_tensors`, without their name prefix."""
    generator = torch.Generator().manual_seed(1)
    adapter = {}
    for layer in range(layers):
        for module in ADAPTED_NEMO_MODULES:
            outputs, inputs = nemo_tensors[f"encoder.layers.{layer}.{module}.weight"].shape[:2]
            adapter[f"layers.{layer}.{module}.A"] = torch.randn(ADAPTER_RANK, inputs, generator=generator) / 10
            adapter[f"layers.{layer}.{module}.B"] = torch.randn(outputs, ADAPTER_RANK, generator=generator) / 10
    decoder_inputs = nemo_tensors["decoder.prediction.dec_rnn.lstm.weight_ih_l0"].shape[1]
    adapter["decoder_input"] = torch.randn(decoder_inputs, generator=generator)
    adapter["joint_hidden"] = torch.randn(nemo_tensors["joint.pred.bias"].shape, generator=generator)
    return adapter


def write_nemo_checkpoint(directory, convert):
    """A small NeMo checkpoint with the pinned file names, and the transformers, frame cleaner and clean mode tensors
    it holds."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = small_config()
    torch.manual_seed(0)
    state_dict = transformers.ParakeetForTDT(config).state_dict()
    cleaner = frame_cleaner_tensors(torch)
    tensors = {nemo_name(name): tensor.clone() for name, tensor in state_dict.items()}
    adapter = adapter_tensors(torch, tensors, config.encoder_config.num_hidden_layers)
    tensors |= {convert.FRAME_CLEANER_PREFIX + name: tensor for name, tensor in cleaner.items()}
    tensors |= nemo_frontend_tensors(convert)
    tensors |= {convert.CLEAN_MODE_PREFIX + name: tensor for name, tensor in adapter.items()}
    weights = io.BytesIO()
    torch.save(tensors, weights)
    members = {
        "./model_config.yaml": json.dumps(nemo_config(config)).encode(),
        "./model_weights.ckpt": weights.getvalue(),
        "./tokenizer.model": b"unused",
    }
    with tarfile.open(directory / convert.CHECKPOINT, "w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    for name in convert.ASSETS:
        (directory / name).write_text(json.dumps({"file": name}) + "\r\n", encoding="utf-8")
    config.to_json_file(directory / "config.json")
    processor = {"feature_extractor": FEATURE_EXTRACTOR, "processor_class": "ParakeetProcessor"}
    (directory / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return state_dict, cleaner, adapter


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("entrypoint", "Expected the checkpoint and files"),
        ("missing file", "Expected the checkpoint and files"),
    ],
)
def test_validate_source_accepts_only_the_pinned_checkpoint_files(load_script, model_dir, change, error):
    convert = load_script("convert")
    source = declared_source(model_dir)
    if change == "entrypoint":
        source = {**source, "entrypoint": "tokenizer.json"}
    if change == "missing file":
        source = {**source, "files": [item for item in source["files"] if item["path"] != "tokenizer.json"]}

    if error is None:
        convert.validate_source(source)
    else:
        with pytest.raises(ValueError, match=error):
            convert.validate_source(source)


def test_convert_renames_every_tensor_folds_clean_mode_and_keeps_the_frame_cleaner(tmp_path, load_script):
    torch = pytest.importorskip("torch")
    pytest.importorskip("librosa")
    convert = load_script("convert")
    source = tmp_path / "source"
    source.mkdir()
    state_dict, cleaner, adapter = write_nemo_checkpoint(source, convert)
    transformers_names = {nemo_name(name): name for name in state_dict}
    scale = ADAPTER_ALPHA / ADAPTER_RANK
    folded = {}
    for layer in range(small_config().encoder_config.num_hidden_layers):
        for module in ADAPTED_NEMO_MODULES:
            weight = transformers_names[f"encoder.layers.{layer}.{module}.weight"]
            delta = adapter[f"layers.{layer}.{module}.B"] @ adapter[f"layers.{layer}.{module}.A"]
            folded[weight] = state_dict[weight] + scale * delta.reshape(state_dict[weight].shape)
    lstm_bias, projection_bias = "decoder.lstm.bias_ih_l0", "decoder.decoder_projector.bias"
    folded[lstm_bias] = state_dict[lstm_bias] + state_dict["decoder.lstm.weight_ih_l0"] @ adapter["decoder_input"]
    folded[projection_bias] = state_dict[projection_bias] + adapter["joint_hidden"]

    output = convert.convert(source / convert.CHECKPOINT, tmp_path / "converted")

    bundle = torch.load(output, map_location="cpu", weights_only=True)
    assert output.name == "weights.pth"
    assert set(bundle) == {"state_dict", "assets", "frontend", "frame_cleaner"}
    assert bundle["state_dict"].keys() == state_dict.keys()
    for name, expected in folded.items():
        assert not torch.equal(bundle["state_dict"][name], state_dict[name])
        torch.testing.assert_close(bundle["state_dict"][name], expected, rtol=1e-6, atol=1e-6)
    assert all(torch.equal(bundle["state_dict"][name], state_dict[name]) for name in state_dict.keys() - folded.keys())
    assert all(tensor.dtype == state_dict[name].dtype for name, tensor in bundle["state_dict"].items())
    assert bundle["frame_cleaner"]["kernel_size"] == CLEANER_KERNEL
    assert all(torch.equal(bundle["frame_cleaner"]["state_dict"][name], value) for name, value in cleaner.items())
    assert bundle["assets"]["generation_config.json"] == '{"file": "generation_config.json"}\r\n'
    assert bundle["frontend"]["mel_filters"].shape == (128, 257)
    assert sorted(path.name for path in output.parent.iterdir()) == ["weights.pth"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("missing frame cleaner tensor", "Expected the frame cleaner tensors"),
        ("missing frontend tensor", "NeMo's frontend tensors"),
        ("two names for one tensor", "map to the same transformers name"),
    ],
)
def test_split_checkpoint_requires_the_frame_cleaner_frontend_and_distinct_names(load_script, change, error):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    tensors = {"encoder.layers.0.self_attn.linear_q.weight": torch.ones(2, 2), "clean_mode.joint_hidden": torch.ones(1)}
    tensors |= {convert.FRAME_CLEANER_PREFIX + name: torch.ones(1) for name in convert.FRAME_CLEANER_TENSORS}
    tensors |= {name: torch.ones(1) for name in convert.NEMO_FRONTEND_TENSORS}
    if change == "missing frame cleaner tensor":
        del tensors[convert.FRAME_CLEANER_PREFIX + "mix.weight"]
    if change == "missing frontend tensor":
        del tensors["preprocessor.featurizer.fb"]
    if change == "two names for one tensor":
        tensors["encoder.layers.0.self_attn.q_proj.weight"] = torch.ones(2, 2)

    if error is None:
        state_dict, frame_cleaner, adapter = convert.split_checkpoint(tensors)
        assert list(state_dict) == ["encoder.layers.0.self_attn.q_proj.weight"]
        assert sorted(frame_cleaner) == sorted(convert.FRAME_CLEANER_TENSORS)
        assert list(adapter) == ["joint_hidden"]
    else:
        with pytest.raises(ValueError, match=error):
            convert.split_checkpoint(tensors)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("missing", "missing \\['joint.head.bias'\\]"),
        ("unexpected", "unexpected \\['encoder.extra.weight'\\]"),
        ("shape", "other shapes \\['joint.head.weight'\\]"),
    ],
)
def test_check_state_dict_requires_exactly_the_transformers_tensors(load_script, change, error):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    convert = load_script("convert")
    config = small_config()
    with torch.device("meta"):
        state_dict = dict(transformers.ParakeetForTDT(config).state_dict())
    if change == "missing":
        del state_dict["joint.head.bias"]
    if change == "unexpected":
        state_dict["encoder.extra.weight"] = torch.ones(1)
    if change == "shape":
        state_dict["joint.head.weight"] = torch.ones(1)

    if error is None:
        convert.check_state_dict(state_dict, config)
    else:
        with pytest.raises(ValueError, match=error):
            convert.check_state_dict(state_dict, config)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("xscaling", "'xscaling': \\(True, False\\)"),
        ("labels", "'labels': \\(12, 11\\)"),
        ("subsampling", "subsampling 'striding'"),
        ("window stride", "'window_stride': \\(320, 160\\)"),
        ("pre-emphasis", "'preemph': \\(0.9, 0.97\\)"),
        ("normalization", "'normalize': \\('all_features', 'per_feature'\\)"),
        ("dither", None),
    ],
)
def test_check_config_requires_the_transformers_configuration_to_match_nemo(load_script, change, error):
    convert = load_script("convert")
    config = small_config()
    declared = nemo_config(config)
    if change == "xscaling":
        declared["encoder"]["xscaling"] = True
    if change == "labels":
        declared["labels"].append("extra")
    if change == "subsampling":
        declared["encoder"]["subsampling"] = "striding"
    if change == "window stride":
        declared["preprocessor"]["window_stride"] = 0.02
    if change == "pre-emphasis":
        declared["preprocessor"]["preemph"] = 0.9
    if change == "normalization":
        declared["preprocessor"]["normalize"] = "all_features"
    # NeMo adds dither only while training, so its value changes nothing the bundle holds.
    if change == "dither":
        declared["preprocessor"]["dither"] = 0.0

    if error is None:
        convert.check_config(declared, config, FEATURE_EXTRACTOR)
    else:
        with pytest.raises(ValueError, match=error):
            convert.check_config(declared, config, FEATURE_EXTRACTOR)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("rounded window", None),
        ("periodic window", "preprocessor.featurizer.window \\[6\\] differs from the bundled window"),
        ("filters", "preprocessor.featurizer.fb \\[1, 4, 5\\] differs from the bundled mel_filters"),
        ("filter bins", "preprocessor.featurizer.fb \\[1, 3, 5\\] differs"),
    ],
)
def test_check_nemo_frontend_requires_nemo_arrays_equal_to_the_bundled_ones(load_script, change, error):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    filters = torch.rand(4, 5, generator=torch.Generator().manual_seed(0))
    frontend = {"mel_filters": filters, "window": torch.hann_window(6, periodic=False)}
    tensors = {"preprocessor.featurizer.fb": filters[None], "preprocessor.featurizer.window": frontend["window"]}
    # A float32 rounding, as the pinned checkpoint's window holds.
    if change == "rounded window":
        tensors["preprocessor.featurizer.window"] = frontend["window"] + 6e-8
    if change == "periodic window":
        tensors["preprocessor.featurizer.window"] = torch.hann_window(6, periodic=True)
    if change == "filters":
        tensors["preprocessor.featurizer.fb"] = filters[None] * 1.01
    if change == "filter bins":
        tensors["preprocessor.featurizer.fb"] = filters[None, :3]

    if error is None:
        convert.check_nemo_frontend(tensors, frontend)
    else:
        with pytest.raises(ValueError, match=error):
            convert.check_nemo_frontend(tensors, frontend)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("missing tensor", "Expected 46 clean mode tensors"),
        ("unmatched module", "clean_mode.layers.0.self_attn.linear_x.A adapts no known weight"),
        ("unmatched layer", "clean_mode.layers.2.self_attn.linear_q.A adapts no known weight"),
        ("rank", "shapes differ.*'encoder.layers.0.feed_forward2.linear1.weight': \\(\\(\\[5, 32\\]"),
        ("decoder vector", "shapes differ.*'joint_hidden': \\(\\[7\\]"),
    ],
)
def test_adapter_targets_require_a_pair_at_the_rank_for_each_adapted_weight(load_script, change, error):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    convert = load_script("convert")
    torch.manual_seed(0)
    state_dict = transformers.ParakeetForTDT(small_config()).state_dict()
    adapter = adapter_tensors(torch, {nemo_name(name): tensor for name, tensor in state_dict.items()}, 2)
    if change == "missing tensor":
        del adapter["layers.1.conv.pointwise_conv2.B"]
    if change == "unmatched module":
        adapter["layers.0.self_attn.linear_x.A"] = adapter.pop("layers.0.self_attn.linear_q.A")
    if change == "unmatched layer":
        adapter["layers.2.self_attn.linear_q.A"] = adapter.pop("layers.1.self_attn.linear_q.A")
    if change == "rank":
        adapter["layers.0.feed_forward2.linear1.A"] = torch.ones(ADAPTER_RANK + 1, HIDDEN_SIZE)
    if change == "decoder vector":
        adapter["joint_hidden"] = torch.ones(7)

    if error is None:
        targets = convert.adapter_targets(adapter, state_dict, ADAPTER_RANK, 2)
        assert len(targets) == 2 * len(ADAPTED_NEMO_MODULES)
        assert targets["encoder.layers.1.self_attn.relative_k_proj.weight"] == (
            "layers.1.self_attn.linear_pos.A",
            "layers.1.self_attn.linear_pos.B",
        )
        assert set(targets) <= set(state_dict)
    else:
        with pytest.raises(ValueError, match=error):
            convert.adapter_targets(adapter, state_dict, ADAPTER_RANK, 2)


@pytest.mark.parametrize(
    ("change", "error"),
    [(None, None), ("kernel", "Expected the frame cleaner after the subsampling"), ("insert", "found insert 'post'")],
)
def test_check_frame_cleaner_requires_the_declared_sizes_and_place(load_script, change, error):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    spec = {"insert": "pre", "insert_dim": CLEANER_SIZE, "insert_kernel": CLEANER_KERNEL}
    if change == "kernel":
        spec["insert_kernel"] = CLEANER_KERNEL + 2
    if change == "insert":
        spec["insert"] = "post"

    if error is None:
        convert.check_frame_cleaner(frame_cleaner_tensors(torch), spec, HIDDEN_SIZE)
    else:
        with pytest.raises(ValueError, match=error):
            convert.check_frame_cleaner(frame_cleaner_tensors(torch), spec, HIDDEN_SIZE)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("tensor", "changed the tensor weight"),
        ("frame cleaner tensor", "changed the tensor mix.weight"),
        ("file", "changed a processor or configuration file"),
        ("entry", "Unexpected bundle entries"),
    ],
)
def test_validate_bundle_rejects_a_changed_tensor_file_or_entry(tmp_path, load_script, change, error):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    tensors, cleaner = {"weight": torch.ones(2, 2)}, {"mix.weight": torch.ones(2, 1, 3)}
    assets = {"config.json": "{}"}
    saved = {
        "state_dict": dict(tensors),
        "assets": dict(assets),
        "frontend": {},
        "frame_cleaner": {"state_dict": dict(cleaner), "kernel_size": 3},
    }
    if change == "tensor":
        saved["state_dict"]["weight"] = torch.zeros(2, 2)
    if change == "frame cleaner tensor":
        saved["frame_cleaner"]["state_dict"]["mix.weight"] = torch.zeros(2, 1, 3)
    if change == "file":
        saved["assets"]["config.json"] = "{ }"
    if change == "entry":
        saved["code"] = "print()"
    path = tmp_path / "weights.pth"
    torch.save(saved, path)

    if error is None:
        convert.validate_bundle(path, tensors, cleaner, assets)
    else:
        with pytest.raises(ValueError, match=error):
            convert.validate_bundle(path, tensors, cleaner, assets)


@pytest.mark.parametrize("window", ["upstream", "periodic"])
def test_frontend_arrays_reproduce_the_upstream_feature_extractor(load_script, window):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    extractor = feature_extractor()
    frontend = convert.frontend_arrays(extractor)
    if window == "periodic":
        frontend["window"] = torch.hann_window(extractor.win_length, periodic=True)

    if window == "upstream":
        convert.compare_frontend(frontend, extractor)
    else:
        with pytest.raises(AssertionError):
            convert.compare_frontend(frontend, extractor)


def test_converted_bundle_holds_the_pinned_files_frame_cleaner_and_frontend(converted, model_dir):
    import torch

    bundle = torch.load(converted, map_location="cpu", weights_only=True)

    assert set(bundle) == {"state_dict", "assets", "frontend", "frame_cleaner"}
    pinned = {item["path"]: item for item in declared_source(model_dir)["files"] if item["path"].endswith(".json")}
    assert set(bundle["assets"]) == set(pinned)
    for name, content in bundle["assets"].items():
        data = content.encode("utf-8")
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pinned[name]["sha256"], pinned[name]["size_bytes"])
    # Parakeet TDT 0.6B v3's 725 NeMo tensors, without NeMo's two frontend tensors.
    assert len(bundle["state_dict"]) == 723
    assert {tensor.dtype for tensor in bundle["state_dict"].values() if tensor.is_floating_point()} == {torch.float32}
    assert {name.partition(".")[0] for name in bundle["state_dict"]} == {
        "encoder",
        "encoder_projector",
        "decoder",
        "joint",
    }
    cleaner = bundle["frame_cleaner"]
    assert cleaner["kernel_size"] == 15
    assert {name: list(tensor.shape) for name, tensor in cleaner["state_dict"].items()} == {
        "ln.weight": [1024],
        "ln.bias": [1024],
        "down.weight": [1024, 1024],
        "down.bias": [1024],
        "mix.weight": [1024, 1, 15],
        "mix.bias": [1024],
        "up.weight": [1024, 1024],
        "up.bias": [1024],
    }
    extractor = json.loads(bundle["assets"]["processor_config.json"])["feature_extractor"]
    filters, window = bundle["frontend"]["mel_filters"], bundle["frontend"]["window"]
    assert filters.shape == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert window.shape == (extractor["win_length"],)
    assert filters.dtype == window.dtype == torch.float32


@pytest.mark.parametrize("changed_file", ["surgery.py", "compile.py"])
def test_compile_changes_do_not_invalidate_conversion(tmp_path, model_dir, changed_file):
    root = model_dir.parents[1]
    for name in ("schemas", "taxonomies", "datasets", "deps"):
        shutil.copytree(root / name, tmp_path / name)
    target = tmp_path / "models" / model_dir.name
    shutil.copytree(model_dir, target)
    for name in COMPILE_TOOLING:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    model = load_model(target)
    conversion = conversion_fingerprint(tmp_path, model)
    selected = {model["id"]: {"conversion_fingerprint": conversion, "sha256": "a" * 64}}

    def compiled():
        return compile_fingerprint(tmp_path, model["id"], "w8a16", "w8a16", "test", conversion_sources=selected)

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# changed\n")

    assert conversion_fingerprint(tmp_path, model) == conversion
    assert compiled() != before
