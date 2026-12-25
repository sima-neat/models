import importlib
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version

OPSET = onnx_opset_version()


def test_finite_clip_preserves_ordinary_normalization(load_script):
    surgery = load_script("surgery")
    h = onnx.helper
    graph = h.make_model(
        h.make_graph(
            [h.make_node("Clip", ["norm", "eps", ""], ["bounded"], name="norm_clip")],
            "normalization",
            [h.make_tensor_value_info("norm", onnx.TensorProto.FLOAT, [1])],
            [h.make_tensor_value_info("bounded", onnx.TensorProto.FLOAT, [1])],
            [onnx.numpy_helper.from_array(np.array(1e-12, np.float32), "eps")],
        ),
        opset_imports=[h.make_opsetid("", OPSET)],
        ir_version=10,
    )
    surgery.finite_clip_bounds(graph)
    bound = onnx.numpy_helper.to_array(graph.graph.initializer[-1])
    assert np.isfinite(bound) and bound > 1e30
    assert graph.graph.node[0].input[2] == "norm_clip/finite_max"
    for value in (0.0, 1e-15, 0.9, 1.0, 1.01):
        assert np.clip(value, 1e-12, bound) == max(value, 1e-12)
    onnx.checker.check_model(graph)


@pytest.mark.parametrize("archive_input", [False, True])
def test_calibration_selects_only_cal2017_and_preserves_order(tmp_path, load_script, monkeypatch, archive_input):
    import tarfile

    calibration = load_script("calibration")
    directory = tmp_path / "dataset"
    for split, count in (("cal2017", 68), ("val2017", 5)):
        (directory / split).mkdir(parents=True)
        for index in range(count):
            (directory / split / f"{index:012}.jpg").write_text(str(index))
    dataset = directory
    if archive_input:
        dataset = tmp_path / "dataset.tgz"
        with tarfile.open(dataset, "w:gz") as archive:
            for path in reversed(sorted(directory.rglob("*.jpg"))):
                archive.add(path, arcname=path.relative_to(directory).as_posix())
    selected = calibration.calibration_names(dataset, 64)
    assert selected == calibration.calibration_names(directory, 64)
    assert len(selected) == len(set(selected)) == 64
    assert all(Path(name).parent.name == "cal2017" for name in selected)
    monkeypatch.setattr(calibration, "preprocess_image", lambda content: np.array([int(content)], np.float32))
    feeds = calibration.prepare_calibration_data(dataset, 64, np.zeros((80, 512), np.float32))
    assert [feed["images"].item() for feed in feeds] == [int(Path(name).stem) for name in selected]
    with pytest.raises(ValueError, match="cannot select"):
        calibration.calibration_names(dataset, 69)


def test_calibration_pairs_every_image_with_all_coco_prompts(load_script, monkeypatch):
    calibration = load_script("calibration")
    prompts = calibration.COCO_PROMPTS
    assert len(prompts) == len(set(prompts)) == 80
    assert (prompts[0], prompts[-1]) == ("person", "toothbrush")
    images = np.arange(36, dtype=np.float32).reshape(3, 2, 2, 3)
    vectors = np.eye(512, dtype=np.float32)[:80]
    monkeypatch.setattr(calibration, "calibration_names", lambda dataset, count: list(range(count)))
    monkeypatch.setattr(calibration, "read_images", lambda dataset, names: images)
    monkeypatch.setattr(calibration, "preprocess_image", lambda image: image)

    samples = calibration.prepare_calibration_data(Path("dataset.tgz"), 3, vectors)

    assert len(samples) == 3
    for index, sample in enumerate(samples):
        np.testing.assert_array_equal(sample["images"], images[index : index + 1])
        np.testing.assert_array_equal(sample["text_embeddings"], vectors[None])
        np.testing.assert_array_equal(sample["prompt_mask"], np.ones((1, 80), np.float32))


@pytest.fixture
def afe_defines(monkeypatch):
    """Replace the AFE configuration builders with readable values, so a test sees what reaches quantize()."""
    import sys
    from types import SimpleNamespace

    defines = sys.modules["afe.apis.defines"]
    monkeypatch.setattr(defines, "QuantizationParams", lambda **values: values)
    monkeypatch.setattr(defines, "HistogramMSEMethod", lambda num_bins: ("histogram_mse", num_bins))
    monkeypatch.setattr(defines, "MinMaxMethod", lambda: "minmax")
    monkeypatch.setattr(defines, "SkipCalibration", lambda: "skip")
    monkeypatch.setattr(defines, "RequantizationMode", SimpleNamespace(sima="sima"))
    monkeypatch.setattr(defines, "bfloat16_scheme", lambda: "bfloat16")
    monkeypatch.setattr(defines, "quantization_scheme", lambda **values: ("int", values))


def test_each_component_of_the_declared_profile_has_its_quantization(load_script, afe_defines):
    quantize = load_script("quantize")
    profile = "w16a16_w8a8_mixed"
    text = quantize.component_parameters(quantize.MODEL_DIR, profile, "text_encoder")
    detector = quantize.component_parameters(quantize.MODEL_DIR, profile, "detector")

    # The BF16 text encoder skips calibration and keeps SiMa requantization without per-token scales.
    assert quantize.quantization_config(text) == {
        "activation_quantization_scheme": "bfloat16",
        "weight_quantization_scheme": "bfloat16",
        "calibration_method": "skip",
        "requantization_mode": "sima",
        "per_token_quant": False,
    }
    assert quantize.quantization_config(detector) == {
        "activation_quantization_scheme": ("int", {"asymmetric": True, "per_channel": False, "bits": 8}),
        "weight_quantization_scheme": ("int", {"asymmetric": False, "per_channel": True, "bits": 8}),
        "calibration_method": ("histogram_mse", 2048),
        "requantization_mode": "sima",
        "per_token_quant": False,
    }
    assert quantize.quantization_config({**detector, "calibration_method": "minmax"})["calibration_method"] == "minmax"
    with pytest.raises(ValueError, match="unsupported calibration method: entropy"):
        quantize.quantization_config({**detector, "calibration_method": "entropy"})
    with pytest.raises(ValueError, match="unsupported precision: w8a16"):
        quantize.quantization_config({"precision": "w8a16"})


@pytest.mark.parametrize(
    "profile,text,parameters",
    [
        ("w16a16_w8a8_mixed", {}, {"precision": "w8a8", "bf16_regions": ["unknown"]}),
        ("w16a16_w8a8_mixed", {}, {"precision": "w8a8", "bf16_regions": ["projection_attention"] * 2}),
        ("w16a16_w8a8_mixed", {}, {"precision": "w16a16", "bf16_regions": ["projection_attention"]}),
        ("w16a16_w8a8_mixed", {}, {"precision": "w8a8"}),
        ("w16a16_w8a8", {}, {"precision": "w8a8", "bf16_regions": ["projection_attention"]}),
        (
            "w16a16_w8a8_mixed",
            {"bf16_regions": ["projection_attention"]},
            {"precision": "w8a8", "bf16_regions": ["projection_attention"]},
        ),
    ],
)
def test_bf16_regions_reject_incompatible_precision_or_profile(load_script, monkeypatch, profile, text, parameters):
    quantize = load_script("quantize")
    declared = {"text_encoder": text, "detector": parameters}
    monkeypatch.setattr(quantize, "component_parameters", lambda model_dir, profile_id, component: declared[component])

    with pytest.raises(ValueError):
        quantize.apply_mixed_precision(_detector_graph(), profile)


def test_a_profile_without_regions_compiles_the_unmarked_detector(load_script, monkeypatch):
    quantize = load_script("quantize")
    declared = {"text_encoder": {}, "detector": {"precision": "w8a8"}}
    monkeypatch.setattr(quantize, "component_parameters", lambda model_dir, profile_id, component: declared[component])
    model = _detector_graph()

    assert quantize.apply_mixed_precision(model, "w16a16_w8a8") is model


def test_mixed_profile_marks_the_region_and_text_handoff_on_a_copy(load_script):
    quantize = load_script("quantize")
    model = _detector_graph()
    source = model.SerializeToString()

    marked = quantize.apply_mixed_precision(model, "w16a16_w8a8_mixed")

    assert model.SerializeToString() == source
    producers = {value: node.name for node in marked.graph.node for value in node.output}
    marks = {
        producers.get(node.input[0], node.input[0]): onnx.helper.get_attribute_value(node.attribute[0]).decode()
        for node in marked.graph.node
        if node.op_type == "AnnotatePrecision"
    }
    region = {"/neck/attn_block/Mul"} | {
        name
        for i in range(3)
        for name in (
            f"/cls_preds.{i}/cls_preds.{i}.2/Conv",
            f"/contrast.{i}/Transpose",
            f"/contrast.{i}/Mul",
            f"/bbox.{i}/Relu",
        )
    }
    # The text embeddings arrive BF16, and the first operation reading the region, through a layout operation, runs
    # INT8; the backbone keeps no mark.
    assert marks == {
        "text_embeddings": "bfloat16",
        **dict.fromkeys(region, "bfloat16"),
        "/neck/attn_block/project_conv/Conv": "int8",
    }
    assert [value.name for value in marked.graph.input] == ["images", "text_embeddings"]
    assert [value.name for value in marked.graph.output] == [value.name for value in model.graph.output]


def test_regions_require_the_three_class_projections(load_script):
    quantize = load_script("quantize")
    model = _detector_graph()
    next(node for node in model.graph.node if node.name == "/cls_preds.0/cls_preds.0.2/Conv").name = "/cls_preds.0/Conv"

    with pytest.raises(ValueError, match="three YOLO-World class projection convolutions"):
        quantize.regions(model)


def test_prompt_rows_preserve_order_and_share_a_content_bound_cache(tmp_path, load_script, monkeypatch):
    import contextlib
    import sys

    compiler, surgery, calibration = load_script("compile"), load_script("surgery"), load_script("calibration")
    jax = SimpleNamespace(default_matmul_precision=lambda _: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setattr(compiler, "InputName", str)
    prompts = [str(i) for i in range(65)]
    monkeypatch.setattr(compiler, "COCO_PROMPTS", prompts)
    graph, tokenizer = tmp_path / "text.onnx", tmp_path / "tokenizer.json"
    graph.write_bytes(b"first-graph")
    tokenizer.write_bytes(b"tokenizer")
    np.save(tmp_path / "table.npy", np.zeros((1, 512), np.float32))
    converted = {
        surgery.TEXT_CALIBRATION_GRAPH: graph,
        surgery.TOKENIZER_FILE: tokenizer,
        surgery.TOKEN_TABLE_FILE: tmp_path / "table.npy",
    }
    monkeypatch.setattr(
        calibration,
        "tokenize",
        lambda *args: (
            np.arange(len(prompts), dtype=np.float32)[:, None, None, None],
            np.zeros((len(prompts), 1, 96, 1), np.float32),
        ),
    )
    assert calibration.CALIBRATION_PROMPT_ROWS == 32
    calls = []

    class Encoder:
        def execute(self, *, inputs, use_jax):
            values = inputs["token_embeddings"]
            assert values.shape == (1, 32, 1, 1) and use_jax
            calls.append(values.copy())
            return [np.eye(512, dtype=np.float32)[values.reshape(-1).astype(int)][None, :, None, :]]

    compiler.load_model.return_value.quantize.return_value = Encoder()

    def encode():
        return compiler.encode_calibration_prompts(converted, {"precision": "w16a16"}, cache_dir=tmp_path / "cache")

    first = encode()
    np.testing.assert_array_equal(first, np.eye(512, dtype=np.float32)[:65])
    assert len(calls) == 3
    np.testing.assert_array_equal(calls[-1].reshape(-1), np.full(32, 64))
    np.testing.assert_array_equal(encode(), first)
    assert len(calls) == 3  # A second model never executes the shared encoder.
    graph.write_bytes(b"changed-graph")
    encode()
    assert len(calls) == 6


def test_compiled_components_keep_one_mla_segment_and_the_converted_interface(compiled: Path, load_script):
    from model_utils.compile import read_mpk_manifest

    compiler, helpers = load_script("compile"), load_script("utils.compile_helpers")
    names = {}
    for component in compiler.COMPONENTS:
        (archive,) = (compiled / component).glob("*_mpk.tar.gz")
        helpers.audit_mpk(archive, component)
        names[component] = [row["name"] for row in read_mpk_manifest(archive)[1]["input_nodes"]]
    assert names == {
        "text_encoder": ["token_embeddings", "eos_selector"],
        "detector": ["images", "text_embeddings", "prompt_mask"],
    }


def _mpk(path: Path, members: dict[str, bytes]) -> Path:
    """Write an MPK archive with the given members."""
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as archive:
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def _component_mpk(path: Path, interface: dict, *, extra: dict[str, bytes] | None = None, change=None) -> Path:
    """Write an MPK laid out as the compiler lays out this model: EV74 input transforms, one MLA, a terminal EV74.

    change, when given, edits the manifest first.
    """
    import json

    manifest = {
        "input_nodes": [{"name": name, "size": size} for name, size in interface["input_bytes"].items()],
        "plugins": [
            {"sequence": 1, "processor": "EV74", "config_params": {"kernel": "quantization_transform"}},
            {"sequence": 2, "processor": "MLA", "config_params": {}},
            {
                "sequence": 3,
                "processor": "EV74",
                "config_params": {"kernel": interface["output_kernel"]},
                "output_nodes": [{"size": size} for size in interface["output_bytes"]],
            },
        ],
    }
    if change is not None:
        change(manifest)
    members = {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode(), **(extra or {})}
    return _mpk(path, members)


def test_interfaces_follow_the_converted_float32_graphs(load_script):
    helpers = load_script("utils.compile_helpers")
    assert helpers.INTERFACES["text_encoder"]["input_bytes"] == {"token_embeddings": 157696, "eos_selector": 384}
    assert helpers.INTERFACES["detector"]["input_bytes"] == {
        "images": 4915200,
        "text_embeddings": 163840,
        "prompt_mask": 320,
    }
    # The DFL heads come before the class probabilities, the order inference.py's decoder reads them.
    assert helpers.INTERFACES["detector"]["output_bytes"] == [1638400, 409600, 102400, 2048000, 512000, 128000]
    assert helpers.INTERFACES["detector"]["output_kernel"] == "pass_through"
    # The text encoder casts its BF16 MLA result back to one float32 512-value vector.
    assert helpers.INTERFACES["text_encoder"]["output_bytes"] == [2048]
    assert helpers.INTERFACES["text_encoder"]["output_kernel"] == "cast_transform"


def test_compile_recipe_records_grouped_graphs_and_final_archives(tmp_path, load_script, monkeypatch, afe_defines):
    import hashlib

    from model_registry.artifact import validate_compile_outputs

    compiler = load_script("compile")
    helpers = load_script("utils.compile_helpers")
    quantize = load_script("quantize")
    surgery = load_script("surgery")
    # Content-addressed files, as a CI cache supplies them: compile.py keys them by declared name.
    converted_dir = tmp_path / "converted"
    converted_dir.mkdir()
    converted = {
        name: converted_dir / f"sha256_{index}" for index, name in enumerate(conversion_outputs(compiler.MODEL_DIR))
    }
    converted[surgery.TEXT_ENCODER_GRAPH].write_bytes(b"text_encoder graph")
    onnx.save(_detector_graph(), converted[surgery.DETECTOR_GRAPH])
    published = converted[surgery.DETECTOR_GRAPH].read_bytes()
    np.save(converted[surgery.TOKEN_TABLE_FILE].open("wb"), np.zeros((1, 512), np.float32))
    converted[surgery.TOKENIZER_FILE].write_text("{}")

    compiler_archives, imported, quantized, calibrated = {}, [], {}, []

    class Backend:
        def __init__(self, graph):
            self.graph = graph

        def quantize(self, **options):
            quantized[Path(self.graph).name] = options
            return self

        def compile(self, *, output_path, **options):
            assert options["layer_norm_use_fp32_intermediates"] is True
            directory = Path(output_path)
            directory.mkdir(parents=True)
            archive = _component_mpk(directory / "fixture_mpk.tar.gz", helpers.INTERFACES[directory.name])
            compiler_archives[directory.name] = archive.read_bytes()

    def importer(graph, **options):
        imported.append((Path(graph).name, hashlib.sha256(Path(graph).read_bytes()).hexdigest()))
        return graph

    def encode_prompts(files, parameters):
        assert (files, parameters["precision"]) == (converted, "w16a16")
        return "prompt vectors"

    def calibration_data(dataset, count, prompt_vectors):
        calibrated.append((dataset, count, prompt_vectors))
        return [{"images": "first"}, {"images": "second"}]

    monkeypatch.setattr(compiler, "onnx_source", importer)
    monkeypatch.setattr(compiler, "load_model", lambda graph, target: Backend(graph))
    monkeypatch.setattr(compiler, "InputName", lambda name: ("input", name))
    monkeypatch.setattr(compiler, "encode_calibration_prompts", encode_prompts)
    monkeypatch.setattr(compiler, "prepare_calibration_data", calibration_data)
    checked = []
    monkeypatch.setattr(compiler, "require_mixed_precision", lambda model, marks: checked.append((model.graph, marks)))

    output = tmp_path / "build"
    profile = "w16a16_w8a8_mixed"
    manifest = compiler.compile_model(converted, output, profile, dataset=tmp_path / "calibration.tgz")

    identity = dict(
        model_id=compiler.MODEL_DIR.name,
        build_profile_id=profile,
        compile_invocation_id=profile,
        component_ids=list(compiler.COMPONENTS),
    )
    assert manifest == output / "compile-outputs.json"
    result = validate_compile_outputs(manifest, output, **identity)
    marked = quantize.apply_mixed_precision(_detector_graph(), profile).SerializeToString()
    graph_hashes = {
        "text_encoder": hashlib.sha256(b"text_encoder graph").hexdigest(),
        "detector": hashlib.sha256(marked).hexdigest(),
    }
    assert result["derived_graphs"] == [
        {"component_id": component, "sha256": graph_hashes[component]} for component in compiler.COMPONENTS
    ]
    # The detector compiles from its marked copy under its declared name; the converted detector stays as published.
    assert imported == [("sha256_0", graph_hashes["text_encoder"]), (surgery.DETECTOR_GRAPH, graph_hashes["detector"])]
    assert converted[surgery.DETECTOR_GRAPH].read_bytes() == published
    # Only the detector's quantized model is checked against its marks, read back from the graph it compiled.
    ((checked_graph, checked_marks),) = checked
    assert Path(checked_graph).name == surgery.DETECTOR_GRAPH
    assert checked_marks == helpers.annotated_precisions(quantize.apply_mixed_precision(_detector_graph(), profile))
    # Only the detector calibrates, on the profile's sample count with the encoded prompts, wrapped per sample.
    assert quantized["sha256_0"]["calibration_data"] is None
    assert quantized[surgery.DETECTOR_GRAPH]["calibration_data"] == [
        {("input", "images"): "first"},
        {("input", "images"): "second"},
    ]
    assert quantized[surgery.DETECTOR_GRAPH]["model_name"] == "yolo_world_l_w16a16_w8a8_mixed_detector"
    assert calibrated == [(tmp_path / "calibration.tgz", 20, "prompt vectors")]
    # Preserve the compiler bytes; CPU files travel beside the archives in the outer package.
    for component, payload in compiler_archives.items():
        assert (output / component / "fixture_mpk.tar.gz").read_bytes() == payload
    assert result["runtime_files"] == [
        {"path": f"prompt_assets/{name}", "sha256": hashlib.sha256(converted[name].read_bytes()).hexdigest()}
        for name in ("token_embedding_table.npy", "tokenizer.json")
    ]
    for item in result["runtime_files"]:
        assert (output / item["path"]).read_bytes() == converted[Path(item["path"]).name].read_bytes()


def test_compile_requires_a_calibration_dataset_before_writing(tmp_path, load_script):
    compiler = load_script("compile")
    surgery = load_script("surgery")
    detector = tmp_path / surgery.DETECTOR_GRAPH
    onnx.save(_detector_graph(), detector)

    with pytest.raises(ValueError, match="requires --dataset"):
        compiler.compile_model({surgery.DETECTOR_GRAPH: detector}, tmp_path / "build", "w16a16_w8a8_mixed", None)
    assert not (tmp_path / "build").exists()


def _detector_graph():
    """A detector with the converted graph's anchors: an attention block that reads the text embeddings and ends in
    its projection convolution, a box output, and per scale a class projection whose embeddings meet the text
    embeddings in a class output. Relu stands in for each convolution; only the names and wiring matter."""
    h = onnx.helper
    nodes = [
        h.make_node("Relu", ["images"], ["features"], name="/backbone/Relu"),
        h.make_node("Mul", ["features", "text_embeddings"], ["attended"], name="/neck/attn_block/Mul"),
        h.make_node("Identity", ["attended"], ["attended_view"], name="/neck/Identity"),
    ]
    boxes, classes = [], []
    for i in range(3):
        nodes += [
            h.make_node(
                "Relu",
                ["neck" if i else "attended_view"],
                [f"embedding_{i}"],
                name=f"/cls_preds.{i}/cls_preds.{i}.2/Conv",
            ),
            h.make_node("Transpose", [f"embedding_{i}"], [f"embedding_{i}_t"], name=f"/contrast.{i}/Transpose"),
            h.make_node("Mul", [f"embedding_{i}_t", "text_embeddings"], [f"class_prob_{i}"], name=f"/contrast.{i}/Mul"),
            h.make_node("Relu", ["neck"], [f"bbox_dfl_{i}"], name=f"/bbox.{i}/Relu"),
        ]
        if i == 0:
            nodes.insert(3, h.make_node("Relu", ["attended_view"], ["neck"], name="/neck/attn_block/project_conv/Conv"))
        boxes.append(h.make_tensor_value_info(f"bbox_dfl_{i}", onnx.TensorProto.FLOAT, [1, 4]))
        classes.append(h.make_tensor_value_info(f"class_prob_{i}", onnx.TensorProto.FLOAT, [1, 4]))
    inputs = [h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 4]) for name in ("images", "text_embeddings")]
    model = h.make_model(
        h.make_graph(nodes, "detector", inputs, boxes + classes),
        opset_imports=[h.make_opsetid("", OPSET)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model


def test_detector_marks_name_the_marked_operations_but_not_the_text_input(load_script):
    helpers, quantize = load_script("utils.compile_helpers"), load_script("quantize")
    marked = quantize.apply_mixed_precision(_detector_graph(), "w16a16_w8a8_mixed")

    marks = helpers.annotated_precisions(marked)

    # The text_embeddings handoff annotates a graph input, which no AFE operation names as its source.
    assert "text_embeddings" not in marks
    assert marks["/neck/attn_block/project_conv/Conv"] == "int8"
    assert marks["/neck/attn_block/Mul"] == marks["/cls_preds.0/cls_preds.0.2/Conv"] == "bfloat16"
    assert "/backbone/Relu" not in marks


class _Precision(Enum):
    # AFE's QuantizationPrecision values, for checks that run without the Model Compiler.
    INT_8 = "int8"
    BFLOAT_16 = "bfloat16"


def _quantized(*nodes):
    """A quantized model whose network yields a segment without a configuration, then each (name, precision,
    sources) node."""
    segment = SimpleNamespace(name="MLA_0", ir=SimpleNamespace())
    operations = [
        SimpleNamespace(
            name=name,
            source_node_names=sources,
            ir=SimpleNamespace(
                operation=type("Op", (), {})(),
                quant_config=SimpleNamespace(quantization_precision=SimpleNamespace(value=precision)),
            ),
        )
        for name, precision, sources in nodes
    ]
    return SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: iter([segment, *operations])))


MARKS = {
    "/neck/attn_block/Mul": "bfloat16",
    "/contrast.0/Mul": "bfloat16",
    "/neck/attn_block/project_conv/Conv": "int8",
}


def test_precision_check_accepts_marked_operations_at_their_precision(load_script, monkeypatch):
    quantize = load_script("quantize")
    monkeypatch.setattr(importlib.import_module("afe.core.configs"), "QuantizationPrecision", _Precision)
    int8, bf16 = _Precision.INT_8, _Precision.BFLOAT_16
    quantized = _quantized(
        ("attention", bf16, ["/neck/attn_block/Mul"]),
        # AFE fused a region's last operation with the INT8 operation reading it; either precision is consistent.
        ("projection", int8, ["/neck/attn_block/project_conv/Conv", "/contrast.0/Mul"]),
        # Unmarked operations, and one without a precision of its own, are not checked.
        ("backbone", bf16, ["/backbone/Relu"]),
        ("reshape", None, ["/neck/attn_block/Mul"]),
    )

    quantize.require_mixed_precision(quantized, MARKS)


def test_precision_check_names_each_operation_off_its_mark(load_script, monkeypatch):
    quantize = load_script("quantize")
    monkeypatch.setattr(importlib.import_module("afe.core.configs"), "QuantizationPrecision", _Precision)
    int8, bf16 = _Precision.INT_8, _Precision.BFLOAT_16
    # AFE ignored a BF16 mark and an INT8 boundary mark.
    quantized = _quantized(
        ("attention", int8, ["/neck/attn_block/Mul"]),
        ("contrast", bf16, ["/contrast.0/Mul"]),
        ("projection", bf16, ["/neck/attn_block/project_conv/Conv"]),
    )

    with pytest.raises(RuntimeError, match="marked precision") as failed:
        quantize.require_mixed_precision(quantized, MARKS)

    assert str(failed.value).splitlines()[1:] == [
        "attention (Op): int8, expected ['bfloat16'] from ['/neck/attn_block/Mul']",
        "projection (Op): bfloat16, expected ['int8'] from ['/neck/attn_block/project_conv/Conv']",
    ]


@pytest.mark.parametrize(
    "nodes",
    [
        # AFE names none of the marked source operations.
        [("attention", "bfloat16", ["attention_renamed"])],
        # A fused INT8 operation mentions a BF16 source, but no operation actually ran in BF16.
        [("fused", "int8", ["/contrast.0/Mul", "/neck/attn_block/project_conv/Conv"])],
        # Only the INT8 boundary matched; no BF16 region operation was found to check.
        [("projection", "int8", ["/neck/attn_block/project_conv/Conv"])],
    ],
)
def test_precision_check_fails_when_no_bf16_mark_matches(load_script, monkeypatch, nodes):
    quantize = load_script("quantize")
    monkeypatch.setattr(importlib.import_module("afe.core.configs"), "QuantizationPrecision", _Precision)
    quantized = _quantized(*((name, _Precision(precision), sources) for name, precision, sources in nodes))

    with pytest.raises(RuntimeError, match="no quantized detector operation came from a BF16-marked source"):
        quantize.require_mixed_precision(quantized, MARKS)
