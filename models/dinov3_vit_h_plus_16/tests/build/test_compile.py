from __future__ import annotations

import io
import json
import os
import random
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata
from PIL import Image

OPSET = onnx_opset_version()
MODEL_DIR = Path(__file__).resolve().parents[2]
# The least cosine with the converted graph a build keeps on the 5 fidelity images, per output. Model Compiler
# 3.0.0.dev0+develop.2291 measured the least output, against timm's own graph, on the 50 cal images at positions 51
# to 100 of the seed-42 shuffled order, whose first 5 are the fidelity images: w16a16 0.99934, w8a16 0.99554; CI
# compiles with Model Compiler 3.0.0.2.
# A floor allows twice the measured loss, 1 - cosine, when measured on all 50 images and three times when measured on
# fewer, rounded down to three decimals.
FIDELITY_FLOORS = {"w16a16": 0.998, "w8a16": 0.991}


def _png(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(stream, format="PNG")
    return stream.getvalue()


def _write_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def _mpk(path: Path, plugins: list[dict], inputs: list[dict]) -> Path:
    manifest = {"plugins": plugins, "input_nodes": inputs}
    return _write_archive(path, {"model_mpk.json": json.dumps(manifest).encode(), "model.elf": b"elf"})


def test_preprocessing_is_imagenets_mean_and_std(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")

    assert calibration.SIZE == 224
    assert calibration.RESCALE == pytest.approx(1 / 255)
    np.testing.assert_allclose(calibration.MEAN, [0.485, 0.456, 0.406])
    np.testing.assert_allclose(calibration.STD, [0.229, 0.224, 0.225])


def test_preprocessing_resizes_straight_to_the_model_input(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # A portrait image, red above blue, squeezes to 224x224 without a crop: 112 rows of each.
    image = Image.new("RGB", (128, 256), (255, 0, 0))
    image.paste((0, 0, 255), (0, 128, 128, 256))
    stream = io.BytesIO()
    image.save(stream, format="PNG")

    result = calibration.preprocess_image(stream.getvalue())

    assert (result.shape, result.dtype) == ((224, 224, 3), np.float32)
    red = (np.asarray([1, 0, 0], np.float32) - calibration.MEAN) / calibration.STD
    blue = (np.asarray([0, 0, 1], np.float32) - calibration.MEAN) / calibration.STD
    np.testing.assert_allclose(result[100, 112], red, atol=1e-5)
    np.testing.assert_allclose(result[124, 112], blue, atol=1e-5)


def test_preprocessing_follows_metas_antialiased_bilinear_resize(load_script: Callable[[str], ModuleType]) -> None:
    """Meta's make_transform, with torchvision, on a fine pattern that an unfiltered resize would alias."""
    torch = pytest.importorskip("torch")
    transforms = pytest.importorskip("torchvision.transforms.v2")
    calibration = load_script("calibration")
    pixels = np.random.default_rng(0).integers(0, 256, (333, 500, 3), dtype=np.uint8)
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    meta = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.Resize((224, 224), antialias=True),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    expected = meta(Image.fromarray(pixels)).numpy().transpose(1, 2, 0)

    # PIL rounds the resized image to 8 bits, one level being 1 / 255 / std.
    np.testing.assert_allclose(calibration.preprocess_image(stream.getvalue()), expected, rtol=0, atol=0.02)


def test_selection_is_seeded_and_reads_an_archive(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    names = [f"imagenet/cal2012/n01440764_{index:02d}.JPEG" for index in range(6)]
    # An image outside cal2012 is never selected.
    files = {name: _png(300, 260) for name in [*names, "imagenet/val2012/n01440764_00.JPEG"]}
    archive = _write_archive(tmp_path / "cal.tar.gz", files)
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    assert calibration.select_names(archive, 42, 2, 3) == expected[2:5]
    assert calibration.load_images(archive, expected[:2]).shape == (2, 224, 224, 3)
    with pytest.raises(ValueError, match="needs 7 images"):
        calibration.select_names(archive, 42, 1, 6)


def test_the_rebuilt_encoder_equals_timms_dinov3(load_script: Callable[[str], ModuleType]) -> None:
    """On timm's own DINOv3 with random weights, as the checkpoint's weights are not in the repository; every rewrite
    must be exact.

    The initial LayerScale of 1e-5 would leave each block's output almost its input, so LayerScale and the norms'
    affines are drawn at random as well.
    """
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    surgery = load_script("surgery")
    torch.manual_seed(0)
    model = timm.create_model(
        "vit_huge_plus_patch16_dinov3", pretrained=False, num_classes=0, img_size=224, dynamic_img_size=False
    ).eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith(("gamma_1", "gamma_2", "norm1.weight", "norm2.weight", "norm.weight")):
                value.uniform_(0.5, 1.5)
            elif name.endswith(("norm1.bias", "norm2.bias", "norm.bias")):
                value.normal_(0, 0.1)
    # surgery.py computes the rotary embedding the checkpoint does not hold as timm's model does.
    torch.testing.assert_close(surgery.rotary_embedding(), model.rope.get_embed(), rtol=0, atol=0)
    weights = {**model.state_dict(), surgery.ROTARY_EMBEDDING: surgery.rotary_embedding()}
    pixels = torch.from_numpy(surgery.synthetic_pixels(0))

    with torch.inference_mode():
        tokens = model.forward_features(pixels)
        class_embedding, patch_embeddings = surgery.build_encoder(
            {name: value.to(torch.float64) for name, value in weights.items()}
        )(pixels)

    torch.testing.assert_close(class_embedding, tokens[:, 0], rtol=0, atol=1e-4)
    torch.testing.assert_close(patch_embeddings, tokens[:, surgery.PREFIX :], rtol=0, atol=1e-4)


def test_rotate_half_is_timms_on_each_heads_channels(load_script: Callable[[str], ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    pos_embed_sincos = pytest.importorskip("timm.layers.pos_embed_sincos")
    surgery = load_script("surgery")
    # Unique values show any slip in the pairing or the signs; timm rotates the last axis, surgery.py axis 1.
    heads = torch.arange(surgery.HEAD_SIZE * surgery.HEADS * 3, dtype=torch.float64).reshape(
        1, surgery.HEAD_SIZE, surgery.HEADS, 3
    )

    expected = pos_embed_sincos.rope_rotate_half(heads.movedim(1, -1)).movedim(-1, 1)
    torch.testing.assert_close(surgery.rotate_half(heads), expected)


def test_weights_must_be_dinov3_vit_h_plus_16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    surgery = load_script("surgery")
    # Two small weights stand in for the encoder's, so the test needs no 3.4 GB checkpoint; timm computes the rotary
    # embedding, which the checkpoint does not hold.
    monkeypatch.setattr(surgery, "weight_shapes", lambda: {"norm.weight": [3], surgery.ROTARY_EMBEDDING: [2, 4]})
    monkeypatch.setattr(surgery, "rotary_embedding", lambda: torch.ones(2, 4))
    weights = {"norm.weight": torch.zeros(3)}
    save_file(weights, tmp_path / "model.safetensors")
    assert surgery.load_weights(tmp_path / "model.safetensors").keys() == {*weights, surgery.ROTARY_EMBEDDING}

    weights["norm.weight"] = torch.zeros(4)
    save_file(weights, tmp_path / "wider.safetensors")
    with pytest.raises(ValueError, match="is not timm's DINOv3"):
        surgery.load_weights(tmp_path / "wider.safetensors")


def _export_like_model(surgery: ModuleType, case: str) -> onnx.ModelProto:
    helper = onnx.helper
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in surgery.INTERFACE.items()
    ]
    if case == "order":
        values[1], values[2] = values[2], values[1]
    elif case == "shape":
        values[2].type.tensor_type.shape.dim[1].dim_value = surgery.PREFIX + surgery.PATCHES
    nodes = []
    for value in values[1:]:
        zeros = np.zeros([d.dim_value for d in value.type.tensor_type.shape.dim], np.float32)
        nodes.append(helper.make_node("Constant", [], [value.name], value=onnx.numpy_helper.from_array(zeros)))
    if case == "dynamic":
        nodes.append(helper.make_node("Shape", ["pixel_values"], ["shape"]))
    graph = helper.make_graph(nodes, "export", values[:1], values[1:])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])


@pytest.mark.parametrize("case", ["valid", "opset", "order", "shape", "dynamic"])
def test_the_export_interface(tmp_path: Path, load_script: Callable[[str], ModuleType], case: str) -> None:
    surgery = load_script("surgery")
    path = tmp_path / "model.onnx"
    onnx.save(_export_like_model(surgery, case), path)
    if case == "valid":
        surgery.validate_export(path)
    else:
        with pytest.raises(ValueError):
            surgery.validate_export(path)


def test_the_export_must_keep_the_references_embeddings(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    rng = np.random.default_rng(0)
    expected = [rng.normal(size=shape).astype(np.float32) for shape in surgery.OUTPUTS.values()]

    surgery.compare_embeddings(expected, [value * 1.01 + 1e-4 for value in expected])
    for broken in (
        [expected[0], -expected[1]],
        [expected[0], expected[1][:, 1:]],
        [np.full_like(expected[0], np.nan), expected[1]],
    ):
        with pytest.raises(ValueError):
            surgery.compare_embeddings(expected, broken)


def test_compile_reads_each_declared_build_profile(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    metadata = load_metadata(recipe.MODEL_DIR)

    for profile in metadata["build_profiles"]:
        parameters = recipe.component_parameters(recipe.MODEL_DIR, profile["id"], recipe.COMPONENT_ID)
        assert parameters == {"precision": profile["id"]}
        # BF16 activations take no calibration images.
        assert "calibration" not in profile["components"][0]
    assert metadata["numerical_fidelity"]["outputs"] == list(recipe.OUTPUTS)
    assert {profile["id"] for profile in metadata["build_profiles"]} == set(FIDELITY_FLOORS)


def test_bf16_activations_skip_calibration(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    quantize = load_script("quantize")
    # Each AFE constructor returns its name and arguments, so the test reads the recipe without the Model Compiler.
    defines = ModuleType("afe.apis.defines")
    for name in ("QuantizationParams", "SkipCalibration", "bfloat16_scheme", "quantization_scheme"):
        setattr(defines, name, lambda *args, _name=name, **kwargs: (_name, args, kwargs))
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)

    (_, _, bf16), (_, _, int8_weights) = (
        quantize.quantization_config({"precision": precision}) for precision in ("w16a16", "w8a16")
    )

    assert bf16 == {
        "calibration_method": ("SkipCalibration", (), {}),
        "activation_quantization_scheme": ("bfloat16_scheme", (), {}),
        "weight_quantization_scheme": ("bfloat16_scheme", (), {}),
    }
    assert int8_weights == {
        "calibration_method": ("SkipCalibration", (), {}),
        "activation_quantization_scheme": ("bfloat16_scheme", (), {}),
        "weight_quantization_scheme": (
            "quantization_scheme",
            (),
            {"asymmetric": False, "per_channel": True, "bits": 8},
        ),
        "per_token_quant": True,
    }
    with pytest.raises(ValueError, match="only the declared Modalix BF16-activation builds"):
        quantize.quantization_config({"precision": "w8a8"})


class _Build:
    """Stands in for AFE in compile_model and records each step in order."""

    def __init__(self, quantize_error: BaseException | None = None, compile_error: BaseException | None = None):
        self.steps: list[tuple[str, Any]] = []
        self.quantize_error, self.compile_error = quantize_error, compile_error

    def install(self, recipe: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        build = self

        class Quantized:
            def compile(self, **arguments: Any) -> None:
                build.steps.append(("compile", arguments))
                if build.compile_error is not None:
                    raise build.compile_error
                (Path(arguments["output_path"]) / "model_mpk.tar.gz").touch()

        class Loaded:
            def quantize(self, **arguments: Any) -> Quantized:
                build.steps.append(("quantize", arguments))
                if build.quantize_error is not None:
                    raise build.quantize_error
                return Quantized()

        monkeypatch.setattr(recipe, "onnx_source", lambda *args, **kwargs: self.steps.append(("import", kwargs)))
        monkeypatch.setattr(recipe, "load_model", lambda importer, target: Loaded())
        monkeypatch.setattr(recipe, "quantization_config", lambda parameters: f"{parameters['precision']} config")
        monkeypatch.setattr(recipe, "fidelity_samples", lambda dataset: f"samples of {dataset.name}")
        monkeypatch.setattr(
            recipe, "compare_with_onnx", lambda *args: self.steps.append(("fidelity", args[2:])) or "compared"
        )
        monkeypatch.setattr(
            recipe, "write_fidelity_report", lambda *args, **kwargs: self.steps.append(("report", args[2]))
        )
        monkeypatch.setattr(recipe, "audit_mpk", lambda archive: self.steps.append(("audit", archive.name)))


def test_bf16_builds_quantize_without_calibration_data_and_check_fidelity_before_compiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    profile = "w16a16"
    build = _Build()
    build.install(recipe, monkeypatch)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "runner"))
    (tmp_path / "runner").mkdir()

    archive = recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", profile, tmp_path / "cal")

    assert [step for step, _ in build.steps] == ["import", "quantize", "fidelity", "report", "compile", "audit"]
    arguments = dict(build.steps)
    assert arguments["import"] == {
        "shape_dict": {"pixel_values": (1, 3, 224, 224)},
        "layout": "NCHW",
        "flexible_batch_size": True,
    }
    assert (arguments["quantize"]["calibration_data"], arguments["quantize"]["quantization_config"]) == (
        None,
        f"{profile} config",
    )
    assert arguments["quantize"]["model_name"] == f"dinov3_vit_h_plus_16_{profile}"
    assert arguments["fidelity"] == ("samples of cal", "pixel_values", list(recipe.OUTPUTS))
    assert arguments["report"] == "compared"
    compile_arguments = dict(arguments["compile"])
    # The compiler writes into a temporary directory, removed afterwards; only the audited archive is copied out.
    build_dir = Path(compile_arguments.pop("output_path"))
    assert build_dir.parent == tmp_path / "runner"
    assert not build_dir.exists()
    compile_arguments.pop("log_level")
    assert compile_arguments == {"layer_norm_use_fp32_intermediates": True}
    assert archive == tmp_path / "out" / "model" / "model_mpk.tar.gz"
    assert sorted(path.name for path in archive.parent.iterdir()) == [archive.name]


def test_the_mla_simulator_runs_on_one_thread_during_the_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    # Several simulator threads ended the w16a16 build's compile in a segmentation fault.
    recipe = load_script("compile")
    _Build().install(recipe, monkeypatch)
    monkeypatch.setenv("SIMA_MLA_SIM_PARALLEL", "8")
    threads = []

    class Quantized:
        def compile(self, **arguments: Any) -> None:
            threads.append(os.environ["SIMA_MLA_SIM_PARALLEL"])
            (Path(arguments["output_path"]) / "model_mpk.tar.gz").touch()

    class Loaded:
        def quantize(self, **arguments: Any) -> Quantized:
            return Quantized()

    monkeypatch.setattr(recipe, "load_model", lambda importer, target: Loaded())

    recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", tmp_path / "cal")

    assert threads == ["1"]


def test_a_quantization_failure_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    # AFE ends a failed quantization with a bare SystemExit, whose exit status would be 0.
    recipe = load_script("compile")
    _Build(quantize_error=SystemExit()).install(recipe, monkeypatch)

    with pytest.raises(RuntimeError, match="failed to quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", tmp_path / "cal")
    assert not (tmp_path / "out").exists()


def test_a_compiler_failure_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    # AFE ends a failed compile with a bare SystemExit, whose exit status would be 0.
    recipe = load_script("compile")
    _Build(compile_error=SystemExit()).install(recipe, monkeypatch)

    with pytest.raises(RuntimeError, match="failed to compile"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", tmp_path / "cal")
    assert not (tmp_path / "out" / "model").exists()


def test_an_archive_that_fails_the_audit_never_reaches_the_component_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    _Build().install(recipe, monkeypatch)

    def rejects(archive: Path) -> None:
        raise RuntimeError("invalid MPK")

    monkeypatch.setattr(recipe, "audit_mpk", rejects)

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", tmp_path / "cal")
    assert not (tmp_path / "out" / "model").exists()


def test_fidelity_samples_are_the_declared_selection_preprocessed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")
    selections = []

    def select_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
        selections.append((dataset, seed, offset, samples))
        return ["first", "second"]

    monkeypatch.setattr(calibration, "select_names", select_names)
    monkeypatch.setattr(calibration, "load_images", lambda dataset, names: (name.upper() for name in names))

    samples = list(calibration.fidelity_samples(tmp_path / "dataset"))

    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    assert selections == [(tmp_path / "dataset", selection["seed"], selection["offset"], selection["samples"])]
    assert samples == ["FIRST", "SECOND"]


def test_audit_requires_one_mla_plugin_no_cpu_plugin_and_the_input(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    plugins = [{"processor": "EV74"}, {"processor": "MLA"}, {"processor": "EV74"}]
    inputs = [{"name": "pixel_values", "size": 3 * 224 * 224 * 4}]
    recipe.audit_mpk(_mpk(tmp_path / "ok.tar.gz", plugins, inputs))
    for name, arguments, message in (
        ("a65", ([*plugins, {"processor": "A65"}], inputs), "host=1"),
        ("apu", ([*plugins, {"processor": "APU"}], inputs), "host=1"),
        ("cpu", ([*plugins, {"processor": "CPU"}], inputs), "host=1"),
        ("input", (plugins, [{"name": "pixel_values", "size": 4}]), "input interface"),
    ):
        with pytest.raises(RuntimeError, match=message):
            recipe.audit_mpk(_mpk(tmp_path / f"{name}.tar.gz", *arguments))
    manifest = json.dumps({"plugins": plugins, "input_nodes": inputs}).encode()
    for library in ("libhost.so", "lib/libhost.so.1"):
        archive = _write_archive(
            tmp_path / "library.tar.gz", {"model_mpk.json": manifest, "model.elf": b"elf", library: b""}
        )
        with pytest.raises(RuntimeError, match="shared_objects"):
            recipe.audit_mpk(archive)


def test_build_holds_one_audited_mpk_that_follows_the_reference(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    (archive,) = sorted((compiled / "model").glob("*_mpk.tar.gz"))
    recipe.audit_mpk(archive)
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    assert [metric["name"] for metric in fidelity["metrics"]] == list(recipe.OUTPUTS)
    floor = FIDELITY_FLOORS[build_profile]
    assert all(metric["cosine_similarity"] >= floor for metric in fidelity["metrics"]), fidelity["metrics"]


# tests.yaml skips performance: the published reports time a 720p frame through Neat's preprocessing, and
# performance.py now times the CPU-prepared 224x224 input. A skipped stage skips its whole file, so the host
# checks of inference.py and performance.py live here. tests/test_model_report.py runs performance.main itself.


@pytest.fixture
def pyneat(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    module = MagicMock()
    monkeypatch.setitem(sys.modules, "pyneat", module)
    return module


def _photo(height: int, width: int) -> np.ndarray:
    """A smooth gradient with texture, so the resize shows in every pixel."""
    rows, columns = np.mgrid[0:height, 0:width]
    red = (rows * 255 // max(height - 1, 1)).astype(np.uint8)
    green = (columns * 255 // max(width - 1, 1)).astype(np.uint8)
    blue = ((rows * 7 + columns * 13) % 256).astype(np.uint8)
    return np.stack([red, green, blue], axis=-1)


# A downscale, an upscale and an extreme aspect ratio.
@pytest.mark.parametrize(("height", "width"), [(375, 500), (48, 32), (20, 260)])
def test_prepare_image_matches_the_calibration_transform(
    load_script: Callable[[str], ModuleType], pyneat: MagicMock, height: int, width: int
) -> None:
    inference = load_script("inference")
    calibration = load_script("calibration")
    encoded = io.BytesIO()
    Image.fromarray(_photo(height, width)).save(encoded, format="JPEG", quality=90)
    with Image.open(io.BytesIO(encoded.getvalue())) as source:
        decoded = np.asarray(source.convert("RGB"))

    prepared = inference.Dinov3VitHPlus16.prepare_image(decoded)

    assert prepared.shape == (224, 224, 3) and prepared.dtype == np.float32
    np.testing.assert_array_equal(prepared, calibration.preprocess_image(encoded.getvalue()))


def test_inference_main_prints_the_class_embedding_found_by_size(
    load_script: Callable[[str], ModuleType], pyneat: MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inference = load_script("inference")
    calibration = load_script("calibration")
    package = tmp_path / "dinov3_vit_h_plus_16_w8a16"
    package.mkdir()
    archive = package / "dinov3_vit_h_plus_16_w8a16_mpk.tar.gz"
    archive.touch()
    image = tmp_path / "frame.jpg"
    Image.fromarray(_photo(800, 1400)).save(image, quality=90)
    class_vector = np.zeros((1, 1280), dtype=np.float32)
    class_vector[0, :2] = (3.0, 4.0)
    t_cls, t_patch = MagicMock(), MagicMock()
    t_cls.to_numpy.return_value = class_vector
    t_patch.to_numpy.return_value = np.ones((1, 196, 1280), dtype=np.float32)
    # Patches first: the class embedding is told apart by size, not by output order.
    pyneat.Model.return_value.build.return_value.run.return_value = [t_patch, t_cls]

    assert inference.main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    assert capsys.readouterr().out == "class_embedding=(1280,) norm=5.000 patch_embeddings=(196, 1280)\n"
    assert pyneat.Model.call_args.args[0] == str(archive)
    # The CPU applies the calibration transform; Neat must not resize or normalize it again.
    options = pyneat.Model.call_args.args[1]
    assert (options.preprocess.resize.enable, options.preprocess.normalize.enable) == (pyneat.AutoFlag.Off,) * 2
    (prepared,) = [call.args[0] for call in pyneat.Tensor.from_numpy.call_args_list]
    np.testing.assert_array_equal(prepared, calibration.preprocess_image(image.read_bytes()))


def test_performance_times_the_cpu_transform_apart_on_the_fixed_720p_scene(
    load_script: Callable[[str], ModuleType], pyneat: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    performance = load_script("performance")
    prepared: list[np.ndarray] = []
    monkeypatch.setattr(performance.Dinov3VitHPlus16, "prepare_image", staticmethod(prepared.append))

    scene = performance.scene()
    performance.transform_ms(scene)

    assert (scene.shape, scene.dtype) == ((720, 1280, 3), np.uint8)
    np.testing.assert_array_equal(scene, performance.scene())
    assert len(prepared) == performance.TRANSFORM_RUNS and all(image is scene for image in prepared)
