"""convert.py renames the NeMo checkpoint's tensors to transformers' names, keeps the frame cleaner, folds clean
mode's adapter into the weights as fluid_speech.py does, publishes the graphs surgery.py exports from them, and adds
the upstream log-mel frontend arrays."""

import hashlib
import io
import json
import shutil
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
from model_registry.conversion import conversion_fingerprint, conversion_outputs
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


@pytest.fixture
def write_nemo_checkpoint(small_parakeet_tdt_config, frame_cleaner_tensors, nemo_name, nemo_frontend_tensors):
    """Writes a small NeMo checkpoint with the pinned file names, and returns the transformers, frame cleaner and
    clean mode tensors it holds."""

    def write(directory, convert):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        config = small_parakeet_tdt_config(HIDDEN_SIZE)
        torch.manual_seed(0)
        state_dict = transformers.ParakeetForTDT(config).state_dict()
        cleaner = frame_cleaner_tensors(torch, HIDDEN_SIZE, CLEANER_SIZE, CLEANER_KERNEL)
        tensors = {nemo_name(name): tensor.clone() for name, tensor in state_dict.items()}
        adapter = adapter_tensors(torch, tensors, config.encoder_config.num_hidden_layers)
        tensors |= {convert.FRAME_CLEANER_PREFIX + name: tensor for name, tensor in cleaner.items()}
        tensors |= nemo_frontend_tensors(convert, FEATURE_EXTRACTOR)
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

    return write


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("entrypoint", "Expected the checkpoint and files"),
        ("missing file", "Expected the checkpoint and files"),
    ],
)
def test_validate_source_accepts_only_the_pinned_checkpoint_files(load_script, declared_source, change, error):
    convert = load_script("convert")
    source = declared_source
    if change == "entrypoint":
        source = {**source, "entrypoint": "tokenizer.json"}
    if change == "missing file":
        source = {**source, "files": [item for item in source["files"] if item["path"] != "tokenizer.json"]}

    if error is None:
        convert.validate_source(source)
    else:
        with pytest.raises(ValueError, match=error):
            convert.validate_source(source)


def test_write_checkpoint_renames_every_tensor_folds_clean_mode_and_keeps_the_frame_cleaner(
    tmp_path, load_script, write_nemo_checkpoint, small_parakeet_tdt_config, nemo_name, parakeet_feature_extractor
):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    convert = load_script("convert")
    source = tmp_path / "source"
    source.mkdir()
    state_dict, cleaner, adapter = write_nemo_checkpoint(source, convert)
    frontend = convert.frontend_arrays(parakeet_feature_extractor(FEATURE_EXTRACTOR))
    transformers_names = {nemo_name(name): name for name in state_dict}
    scale = ADAPTER_ALPHA / ADAPTER_RANK
    folded = {}
    for layer in range(small_parakeet_tdt_config(HIDDEN_SIZE).encoder_config.num_hidden_layers):
        for module in ADAPTED_NEMO_MODULES:
            weight = transformers_names[f"encoder.layers.{layer}.{module}.weight"]
            delta = adapter[f"layers.{layer}.{module}.B"] @ adapter[f"layers.{layer}.{module}.A"]
            folded[weight] = state_dict[weight] + scale * delta.reshape(state_dict[weight].shape)
    lstm_bias, projection_bias = "decoder.lstm.bias_ih_l0", "decoder.decoder_projector.bias"
    folded[lstm_bias] = state_dict[lstm_bias] + state_dict["decoder.lstm.weight_ih_l0"] @ adapter["decoder_input"]
    folded[projection_bias] = state_dict[projection_bias] + adapter["joint_hidden"]

    checkpoint_dir = tmp_path / "checkpoint"

    convert.write_checkpoint(source / convert.CHECKPOINT, frontend, checkpoint_dir)

    written = safetensors.load_file(checkpoint_dir / "model.safetensors")
    frame_cleaner = torch.load(checkpoint_dir / "frame_cleaner.pt", map_location="cpu", weights_only=True)
    assert written.keys() == state_dict.keys()
    for name, expected in folded.items():
        assert not torch.equal(written[name], state_dict[name])
        torch.testing.assert_close(written[name], expected, rtol=1e-6, atol=1e-6)
    assert all(torch.equal(written[name], state_dict[name]) for name in state_dict.keys() - folded.keys())
    assert all(tensor.dtype == state_dict[name].dtype for name, tensor in written.items())
    assert set(frame_cleaner) == {"state_dict", "kernel_size"} and frame_cleaner["kernel_size"] == CLEANER_KERNEL
    assert all(torch.equal(frame_cleaner["state_dict"][name], value) for name, value in cleaner.items())
    # Windows line ends must survive: transformers reads the files as upstream wrote them.
    for name in convert.ASSETS:
        assert (checkpoint_dir / name).read_bytes() == (source / name).read_bytes()
    assert sorted(path.name for path in checkpoint_dir.iterdir()) == sorted(
        [*convert.ASSETS, "frame_cleaner.pt", "model.safetensors"]
    )
    # The extracted NeMo archive is gone.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkpoint", "source"]


def _publish_stand_in_graphs(convert, prepared, difference):
    """Stand in for surgery.py's export and comparison: write each graph, its weights and runtime_config.json."""

    def prepare_model(checkpoint_dir, output_dir):
        prepared.append(checkpoint_dir)
        output_dir.mkdir()
        graphs = {name: output_dir / filename for name, filename in convert.GRAPHS.items()}
        for path in [*graphs.values(), output_dir / convert.ENCODER_WEIGHTS_FILE, output_dir / "runtime_config.json"]:
            path.write_bytes(path.name.encode())
        # A work file the conversion must not publish.
        (output_dir / "part.onnx").write_bytes(b"part")
        return graphs

    return prepare_model, lambda checkpoint_dir, graphs: difference(graphs)


def test_convert_publishes_exactly_the_declared_outputs(
    tmp_path, model_dir, load_script, write_nemo_checkpoint, monkeypatch, capsys
):
    pytest.importorskip("librosa")
    convert = load_script("convert")
    source = tmp_path / "source"
    source.mkdir()
    write_nemo_checkpoint(source, convert)
    prepared, compared = [], []
    prepare_model, difference = _publish_stand_in_graphs(
        convert, prepared, lambda graphs: compared.append(graphs) or 2.5e-4
    )
    monkeypatch.setattr(convert, "prepare_model", prepare_model)
    monkeypatch.setattr(convert, "largest_encoder_difference", difference)
    output_dir = tmp_path / "converted"
    encoder_graph, *_ = output_names = conversion_outputs(model_dir)

    convert.convert(source / convert.CHECKPOINT, output_dir)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["converted", "source"]
    assert sorted(path.name for path in output_dir.iterdir()) == sorted([*output_names, f"{encoder_graph}.ext"])
    assert prepared[0].name == "checkpoint" and len(compared) == 1
    for name in ("tokenizer.json", "processor_config.json"):
        assert (output_dir / name).read_bytes() == (source / name).read_bytes()
    with np.load(output_dir / "frontend.npz") as published:
        assert published.files == ["mel_filters", "window"]
        assert published["mel_filters"].shape == (128, 257) and published["window"].shape == (400,)
        assert published["mel_filters"].dtype == published["window"].dtype == np.float32
    printed = capsys.readouterr().out.strip().splitlines()
    assert printed[-1].endswith(f"largest encoder difference 2.50e-04: {output_dir / encoder_graph}")


def _fail(*_):
    raise RuntimeError("the step failed")


@pytest.mark.parametrize("failed_step", ["comparison", "application files"])
def test_convert_publishes_nothing_when_a_step_fails(
    tmp_path, load_script, write_nemo_checkpoint, monkeypatch, failed_step
):
    pytest.importorskip("librosa")
    convert = load_script("convert")
    source = tmp_path / "source"
    source.mkdir()
    write_nemo_checkpoint(source, convert)
    difference = _fail if failed_step == "comparison" else lambda graphs: 2.5e-4
    prepare_model, largest_encoder_difference = _publish_stand_in_graphs(convert, [], difference)
    monkeypatch.setattr(convert, "prepare_model", prepare_model)
    monkeypatch.setattr(convert, "largest_encoder_difference", largest_encoder_difference)
    if failed_step == "application files":
        monkeypatch.setattr(convert, "write_application_files", _fail)

    with pytest.raises(RuntimeError, match="the step failed"):
        convert.convert(source / convert.CHECKPOINT, tmp_path / "converted")

    # Neither the output directory nor the temporary directory beside it is left.
    assert [path.name for path in tmp_path.iterdir()] == ["source"]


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
def test_check_state_dict_requires_exactly_the_transformers_tensors(
    load_script, small_parakeet_tdt_config, change, error
):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    convert = load_script("convert")
    config = small_parakeet_tdt_config(HIDDEN_SIZE)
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
def test_check_config_requires_the_transformers_configuration_to_match_nemo(
    load_script, small_parakeet_tdt_config, change, error
):
    convert = load_script("convert")
    config = small_parakeet_tdt_config(HIDDEN_SIZE)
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
    # NeMo adds dither only while training, so its value changes nothing the conversion writes.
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
        ("periodic window", "preprocessor.featurizer.window \\[6\\] differs from the published window"),
        ("filters", "preprocessor.featurizer.fb \\[1, 4, 5\\] differs from the published mel_filters"),
        ("filter bins", "preprocessor.featurizer.fb \\[1, 3, 5\\] differs"),
    ],
)
def test_check_nemo_frontend_requires_nemo_arrays_equal_to_the_published_ones(load_script, change, error):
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
def test_adapter_targets_require_a_pair_at_the_rank_for_each_adapted_weight(
    load_script, small_parakeet_tdt_config, nemo_name, change, error
):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    convert = load_script("convert")
    torch.manual_seed(0)
    state_dict = transformers.ParakeetForTDT(small_parakeet_tdt_config(HIDDEN_SIZE)).state_dict()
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
def test_check_frame_cleaner_requires_the_declared_sizes_and_place(load_script, frame_cleaner_tensors, change, error):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    cleaner = frame_cleaner_tensors(torch, HIDDEN_SIZE, CLEANER_SIZE, CLEANER_KERNEL)
    spec = {"insert": "pre", "insert_dim": CLEANER_SIZE, "insert_kernel": CLEANER_KERNEL}
    if change == "kernel":
        spec["insert_kernel"] = CLEANER_KERNEL + 2
    if change == "insert":
        spec["insert"] = "post"

    if error is None:
        convert.check_frame_cleaner(cleaner, spec, HIDDEN_SIZE)
    else:
        with pytest.raises(ValueError, match=error):
            convert.check_frame_cleaner(cleaner, spec, HIDDEN_SIZE)


@pytest.mark.parametrize("window", ["upstream", "periodic"])
def test_frontend_arrays_reproduce_the_upstream_feature_extractor(load_script, parakeet_feature_extractor, window):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    extractor = parakeet_feature_extractor(FEATURE_EXTRACTOR)
    frontend = convert.frontend_arrays(extractor)
    if window == "periodic":
        frontend["window"] = torch.hann_window(extractor.win_length, periodic=True)

    if window == "upstream":
        convert.compare_frontend(frontend, extractor)
    else:
        with pytest.raises(AssertionError):
            convert.compare_frontend(frontend, extractor)


def test_converted_files_are_the_graphs_and_files_the_package_ships(converted, model_dir, load_script, declared_source):
    pytest.importorskip("onnx")
    surgery = load_script("surgery")
    encoder_graph, *others = conversion_outputs(model_dir)
    # The decoder of the pinned checkpoint's config.json, which runtime_config.json and the decoder graphs follow.
    config = SimpleNamespace(
        decoder_hidden_size=640,
        num_decoder_layers=2,
        vocab_size=8193,
        durations=[0, 1, 2, 3, 4],
        blank_token_id=8192,
        max_symbols_per_step=10,
    )
    model = SimpleNamespace(config=config)
    pinned = {item["path"]: item for item in declared_source["files"]}

    assert converted.name == encoder_graph
    assert all(converted.with_name(name).is_file() for name in (*others, surgery.ENCODER_WEIGHTS_FILE))
    # validate_graph also runs the ONNX checker and requires the shared opset.
    window = surgery.WINDOW
    surgery.validate_graph(converted, window.input_shapes, {surgery.OUTPUT: window.output_shape})
    for name, shapes in surgery.decoder_shapes(model).items():
        inputs = surgery.PREDICTOR_INPUTS if name == "predictor" else surgery.JOINER_INPUTS
        surgery.validate_graph(
            converted.with_name(surgery.GRAPHS[name]),
            {key: shape for key, shape in shapes.items() if key in inputs},
            {key: shape for key, shape in shapes.items() if key not in inputs},
        )
    for name in (surgery.TOKENIZER_FILE, surgery.PROCESSOR_FILE):
        data = converted.with_name(name).read_bytes()
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pinned[name]["sha256"], pinned[name]["size_bytes"])
    runtime_config = json.loads(converted.with_name(surgery.RUNTIME_CONFIG_FILE).read_text(encoding="utf-8"))
    assert runtime_config == surgery.runtime_config(model, window)
    extractor = json.loads(converted.with_name(surgery.PROCESSOR_FILE).read_text(encoding="utf-8"))["feature_extractor"]
    with np.load(converted.with_name(surgery.FRONTEND_FILE)) as frontend:
        filters, window_array = frontend["mel_filters"], frontend["window"]
    assert filters.shape == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert window_array.shape == (extractor["win_length"],)
    assert filters.dtype == window_array.dtype == np.float32
    assert np.isfinite(filters).all() and filters.min() >= 0 and filters.max() > 0


@pytest.mark.parametrize(("changed_file", "reconverts"), [("surgery.py", True), ("compile.py", False)])
def test_a_script_change_recompiles_and_only_a_surgery_change_reconverts(tmp_path, model_dir, changed_file, reconverts):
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

    def compiled():
        conversion_source = {"conversion_fingerprint": conversion_fingerprint(tmp_path, model), "sha256": "a" * 64}
        selected = {model["id"]: conversion_source}
        return compile_fingerprint(tmp_path, model["id"], "w8a16", "w8a16", "test", conversion_sources=selected)

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# changed\n")

    assert (conversion_fingerprint(tmp_path, model) != conversion) == reconverts
    assert compiled() != before
