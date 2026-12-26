from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# The input shapes PyNeat reports for the compiled components, batch included.
TEXT_INPUTS = {"token_embeddings": (1, 1, 77, 512), "eos_selector": (1, 1, 77, 1)}
VISUAL_INPUTS = {"images": (1, 640, 640, 3), "region_mask": (1, 80, 80, 1)}
DETECTOR_INPUTS = {"images": (1, 640, 640, 3), "text_embeddings": (1, 80, 512), "prompt_mask": (1, 80)}


def test_performance_keeps_encoder_and_detector_separate(performance, model_dir: Path, build_profile):
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []
    assert performance["scope"] == "components"
    assert "metrics" not in performance
    assert set(performance["components"]) == {"text_encoder", "visual_prompt_encoder", "detector"}
    for component in performance["components"].values():
        assert component["metrics"]["throughput_fps"] > 0
        plan = component["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]
        assert component["mla_layer_stats"]["status"] == "ok"
        assert component["mla_stage_stats"]["status"] == "ok"


def _model_class(load_script, model_dir: Path) -> type:
    """inference.py's model class, named after the model folder; its region_mask needs no package."""
    pytest.importorskip("cv2")
    pytest.importorskip("tokenizers")
    # Imported here: the DevKit collects this module with only the stage tests selected.
    from tests.test_inference_scripts import class_name_for

    return getattr(load_script("inference"), class_name_for(model_dir.name))


def test_tiny_box_marks_one_cell(load_script, model_dir: Path) -> None:
    """A 2x2-pixel box inside one cell of the stride-8 grid covers no cell corner, and marks the cell it lies in."""
    model = _model_class(load_script, model_dir)

    # 640x640 needs no letterbox: pixel (101, 203) lies in column 12, row 25.
    mask = model.region_mask(np.array([101.0, 203.0, 103.0, 205.0]), (640, 640))

    assert mask.dtype == np.float32 and mask.shape == (1, 1, 80, 80)
    assert mask.sum() == 1 and mask[0, 0, 25, 12] == 1


@pytest.mark.parametrize(
    ("box", "size"),
    [
        ((-50.0, -20.0, 2000.0, 1500.0), (1280, 720)),
        ((1270.0, 700.0, 1400.0, 900.0), (1280, 720)),
        ((-10.0, 0.0, 0.5, 0.5), (720, 1280)),
        ((99.9, 59.9, 120.0, 70.0), (100, 60)),
    ],
    ids=["beyond-every-edge", "beyond-bottom-right", "top-left-corner", "last-pixel"],
)
def test_edge_box_stays_inside_the_grid(load_script, model_dir: Path, box, size) -> None:
    """A box beyond the image is clipped to it: it marks only cells of the image, never of the padding, and at least
    one."""
    model = _model_class(load_script, model_dir)
    width, height = size
    gain = min(640 / width, 640 / height)
    # The image's cells on the letterboxed grid, from its first to its last pixel.
    left, top = round((640 - round(width * gain)) / 2 - 0.1), round((640 - round(height * gain)) / 2 - 0.1)
    columns = range(left // 8, -(-(left + round(width * gain)) // 8))
    rows = range(top // 8, -(-(top + round(height * gain)) // 8))

    mask = model.region_mask(np.array(box), size)

    marked_rows, marked_columns = np.nonzero(mask[0, 0])
    assert mask.shape == (1, 1, 80, 80) and len(marked_rows)
    assert set(marked_rows) <= set(rows) and set(marked_columns) <= set(columns)


@pytest.mark.parametrize("box", [(10, 10, 10, 20), (30, 30, 20, 40), (700, 10, 800, 20), (0, 0, np.nan, 5), (1, 2, 3)])
def test_region_mask_rejects_a_box_without_area_in_the_image(load_script, model_dir: Path, box) -> None:
    with pytest.raises(ValueError, match="box"):
        _model_class(load_script, model_dir).region_mask(np.array(box, np.float64), (640, 480))


class _Saved(SimpleNamespace):
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


class _Tokenizer:
    """CLIP-like IDs: start, one ID per word, end-of-text, padded with token 0 to 77."""

    def no_truncation(self) -> None:
        pass

    def enable_padding(self, **kwargs) -> None:
        pass

    def encode(self, name: str) -> SimpleNamespace:
        ids = [49406, *(1000 + len(word) for word in name.split()), 49407]
        return SimpleNamespace(ids=ids + [0] * (77 - len(ids)))


def _archive(path: Path, inputs: dict[str, tuple[int, ...]]) -> Path:
    manifest = json.dumps({"input_nodes": [{"name": name} for name in inputs]}).encode()
    path.parent.mkdir(parents=True)
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("component/model_mpk.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    return path


@pytest.fixture
def arguments(model_dir: Path, tmp_path: Path) -> list[str]:
    """A one-image COCO split and compile output: each component in its own folder, prompt_assets beside them."""
    cv2 = pytest.importorskip("cv2")
    dataset = tmp_path / "coco"
    (dataset / "annotations").mkdir(parents=True)
    categories = [{"id": index, "name": f"class {index}"} for index in range(80, 0, -1)]
    images = [{"id": 1, "file_name": "1.png"}]
    (dataset / "annotations/instances_val2017.json").write_text(
        json.dumps({"categories": categories, "images": images})
    )
    (dataset / "val2017").mkdir()
    assert cv2.imwrite(str(dataset / "val2017/1.png"), np.full((360, 640, 3), 255, np.uint8))

    compiled = tmp_path / "compiled"
    build = f"{model_dir.name}_w16a16_w8a8_mixed"
    text_encoder = _archive(compiled / f"text_encoder/{build}_text_encoder_mpk.tar.gz", TEXT_INPUTS)
    visual = _archive(compiled / f"visual_prompt_encoder/{build}_visual_prompt_encoder_mpk.tar.gz", VISUAL_INPUTS)
    detector = _archive(compiled / f"detector/{build}_detector_mpk.tar.gz", DETECTOR_INPUTS)
    assets = compiled / "prompt_assets"
    assets.mkdir()
    (assets / "tokenizer.json").write_text("{}")
    # Sparse on disk: the real loader reads a full-size table without 96 MiB of fixture values.
    np.lib.format.open_memmap(assets / "token_embedding_table.npy", mode="w+", dtype=np.float32, shape=(49408, 512))

    mpks = [
        *("--mpk", f"text_encoder={text_encoder}"),
        *("--mpk", f"visual_prompt_encoder={visual}"),
        *("--mpk", f"detector={detector}"),
    ]
    return [*mpks, "--dataset", f"coco-2017-val={dataset}", "--output", str(tmp_path / "report")]


ROLES = {"text_encoder": TEXT_INPUTS, "visual_prompt_encoder": VISUAL_INPUTS, "detector": DETECTOR_INPUTS}


@pytest.mark.parametrize("prediction", ["passes", "times_out"])
def test_core_benchmarks_each_component_on_its_real_inputs(tmp_path, load_script, monkeypatch, arguments, prediction):
    """Core times each component once the check has closed its runners. A failed check prevents any timing."""
    fixture = Path(__file__).resolve().parents[4] / "tests/fixtures/core-benchmark-report.json"
    core_report = json.loads(fixture.read_text(encoding="utf-8"))
    events, detector_inputs, tokenized, benchmarks = [], [], [], {}
    pyneat = MagicMock(__version__="0.6.2", BenchmarkOptions=SimpleNamespace, BenchmarkReport=_Saved)
    pyneat.build_info.return_value = {}
    pyneat.Tensor.from_numpy.side_effect = lambda value, **kwargs: value
    pyneat.decode_segmentation.side_effect = lambda outputs, clamp_to, strict: [
        SimpleNamespace(
            boxes=SimpleNamespace(to_numpy=lambda copy: np.array([[0, 140, 640, 500, 0.5, 0]], np.float32)),
            masks=SimpleNamespace(to_numpy=lambda copy: np.full((1, 160, 160), 255, np.uint8)),
        )
    ]

    def model(path, options):
        role = next(role for role in ROLES if role in Path(path).name)
        shapes = ROLES[role]

        def run(tensors, timeout_ms):
            events.append(role)
            if role != "detector":
                return [SimpleNamespace(to_numpy=lambda copy: np.eye(512)[0])]
            if prediction == "times_out":
                raise TimeoutError("detector timed out")
            detector_inputs.append(tensors)
            return tensors

        def benchmark(options):
            # Core reads the archive while it measures.
            assert Path(path).is_file()
            events.append(f"benchmark {role}")
            benchmarks[role] = options
            return _Saved(**core_report)

        component = MagicMock()
        component.input_specs.return_value = [SimpleNamespace(shape=shape) for shape in shapes.values()]
        component.build.return_value.run.side_effect = run
        component.build.return_value.close.side_effect = lambda: events.append(f"close {role}")
        component.benchmark.side_effect = benchmark
        component.execution_plan.return_value.to_json.return_value = json.dumps({"model": role})
        return component

    pyneat.Model.side_effect = model
    tokenizer = _Tokenizer()
    encode = tokenizer.encode
    tokenizer.encode = lambda name: tokenized.append(name) or encode(name)
    tokenizers = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda path: tokenizer))
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    performance = load_script("performance")
    # The 80 names, then the example region that checks the visual prompt encoder.
    encoding = ["text_encoder"] * 80 + ["close text_encoder", "visual_prompt_encoder", "close visual_prompt_encoder"]

    if prediction == "times_out":
        with pytest.raises(TimeoutError):
            performance.main(arguments)
        assert events == [*encoding, "detector", "close detector"]
        assert not (tmp_path / "report").exists()
        return

    performance.main(arguments)

    assert events == [
        *encoding,
        "detector",
        "close detector",
        "benchmark text_encoder",
        "benchmark visual_prompt_encoder",
        "benchmark detector",
    ]
    for options in benchmarks.values():
        assert (options.num_samples, options.min_duration_ms) == (1_000, 60_000)
        assert options.include_mla_layer_stats and options.include_mla_stage_stats

    # After the 80 names, the text encoder's benchmark input is one tokenized prompt.
    assert tokenized[80:] == ["person"]
    assert [value.shape for value in benchmarks["text_encoder"].inputs] == list(TEXT_INPUTS.values())
    # The visual prompt encoder's benchmark input is the frame's letterbox and its center half as the region.
    image, region = benchmarks["visual_prompt_encoder"].inputs
    assert [image.shape, region.shape] == list(VISUAL_INPUTS.values())
    # The frame's center half, x 320 to 960 and y 180 to 540, lies on letterbox rows 230 to 410 and columns 160 to 480.
    rows, columns = np.nonzero(region[0, :, :, 0])
    assert (rows.min(), rows.max(), columns.min(), columns.max()) == (29, 51, 20, 59)

    # The check and the benchmark both take the white 1280x720 frame letterboxed to rows 140 to 499.
    for image, _, mask in (*detector_inputs, benchmarks["detector"].inputs):
        np.testing.assert_allclose(image[0, [139, 140, 499, 500], 0, 0], [114 / 255, 1, 1, 114 / 255], rtol=1e-6)
        assert mask.sum() == 80

    report = json.loads((tmp_path / "report/model-report.json").read_text(encoding="utf-8"))
    assert (report["scope"], list(report["components"])) == (
        "components",
        ["text_encoder", "visual_prompt_encoder", "detector"],
    )
    detector = report["components"]["detector"]
    # Each component's speed and MLA stats are Core's own.
    for component in report["components"].values():
        assert component["metrics"]["throughput_fps"] == core_report["fps"]
        assert component["mla_layer_stats"] == core_report["mla_layer_stats"]
        assert component["mla_stage_stats"] == core_report["mla_stage_stats"]
    assert detector["execution_plan"] == {"model": "detector"}
    assert "coco-2017-val 1.png in a 1280x720 RGB frame" in detector["workload"]
    assert "YOLO26 segmentation decoder" in detector["workload"] and "class-wise NMS 0.7" in detector["workload"]
    assert "160x160 masks" in detector["workload"]
    assert "center half" in report["components"]["visual_prompt_encoder"]["workload"]
