import importlib
import json
import re
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path

import model_report
import numpy as np
import pytest
import yaml
from jsonschema import Draft202012Validator

from tests.test_inference_scripts import class_name_for

REPOSITORY = Path(__file__).resolve().parents[1]
CORE_REPORT = json.loads((REPOSITORY / "tests/fixtures/core-benchmark-report.json").read_text(encoding="utf-8"))
SCHEMA = Draft202012Validator(json.loads((REPOSITORY / "schemas/model-report.schema.json").read_text()))


class Saved:
    """A Core result whose save() writes the JSON Core would."""

    def __init__(self, document):
        self.document = document

    def save(self, path):
        Path(path).write_text(json.dumps(self.document), encoding="utf-8")
        return path


class Model:
    def __init__(self, name, batch_size=1):
        self.name, self.batch_size = name, batch_size

    def compiled_batch_size(self):
        return self.batch_size

    def execution_plan(self):
        plan = {"schema": "sima.neat.execution_plan", "model": self.name}
        return types.SimpleNamespace(to_json=lambda: json.dumps(plan))


@pytest.fixture(autouse=True)
def pyneat(monkeypatch):
    module = types.SimpleNamespace(__version__="3.0.0", build_info=lambda: {"version": "3.0.0"})
    monkeypatch.setitem(sys.modules, "pyneat", module)


def saved_report(path):
    report = json.loads((path / model_report.REPORT_FILE).read_text(encoding="utf-8"))
    SCHEMA.validate(report)
    return report


def test_log_prints_to_standard_error_and_keeps_standard_output_clean(capsys):
    model_report.log("evaluated", 5, "images")

    assert capsys.readouterr() == ("", "evaluated 5 images\n")


def test_performance_report_reads_core_report_and_saves_it_as_evidence(tmp_path):
    model_report.from_performance(Saved(CORE_REPORT), {"model": Model("resnet")}, workload="MPK default").save(tmp_path)

    report = saved_report(tmp_path)
    assert report["metrics"]["latency_avg_ms"] == CORE_REPORT["latency_ms"]
    assert report["metrics"]["throughput_fps"] == CORE_REPORT["fps"]
    assert report["metrics"]["avg_power_watts"] == CORE_REPORT["telemetry"]["power_som_watts"]["mean"]
    assert report["components"]["model"]["mla_layer_stats"] == CORE_REPORT["mla_layer_stats"]
    assert report["components"]["model"]["mla_stage_stats"] == CORE_REPORT["mla_stage_stats"]
    assert report["telemetry"] == CORE_REPORT["telemetry"]
    assert report["runtime"] == {"pyneat": "3.0.0", "build": {"version": "3.0.0"}}
    assert json.loads((tmp_path / model_report.CORE_REPORT_FILE).read_text()) == CORE_REPORT


def test_energy_per_inference_matches_cores_energy_for_its_sample_count(tmp_path):
    # The recorded report measured 1000 samples of batch 1; Core's energy covers those samples.
    report = model_report.from_performance(Saved(CORE_REPORT), {"model": Model("resnet")}, workload="w")
    metrics = report.document["metrics"]

    assert metrics["energy_per_inference_joules"] == pytest.approx(CORE_REPORT["energy_joules"] / 1000)


def test_energy_per_inference_does_not_depend_on_the_compiled_batch(tmp_path):
    # Core's throughput already counts each inference of a batch, so equal power and rate mean equal energy.
    single = model_report.from_performance(Saved(CORE_REPORT), {"model": Model("m")}, workload="w")
    batched = model_report.from_performance(Saved(CORE_REPORT), {"model": Model("m", 4)}, workload="w")

    assert batched.document["metrics"]["energy_per_inference_joules"] == pytest.approx(
        single.document["metrics"]["energy_per_inference_joules"]
    )


def test_a_value_core_did_not_measure_is_absent(tmp_path):
    unmeasured = {
        **CORE_REPORT,
        "latency_p99_ms": 0.0,
        "telemetry": {
            **CORE_REPORT["telemetry"],
            "power_som_watts": {**CORE_REPORT["telemetry"]["power_som_watts"], "samples": 0},
        },
    }

    metrics = model_report.from_performance(Saved(unmeasured), {"model": Model("m")}, workload="w").document["metrics"]

    assert "latency_p99_ms" not in metrics
    assert "avg_power_watts" not in metrics and "energy_per_inference_joules" not in metrics


def test_memory_is_mla_and_ev74_memory_and_never_the_cma_pool():
    telemetry = CORE_REPORT["telemetry"]
    metrics = model_report.from_performance(Saved(CORE_REPORT), {"model": Model("m")}, workload="w").document["metrics"]

    assert metrics["mla_memory_peak_mib"] == telemetry["mla_memory_mib"]["maximum"]
    assert metrics["ev74_memory_avg_mib"] == telemetry["ev74_memory_mib"]["mean"]
    assert metrics["ev74_memory_peak_mib"] == telemetry["ev74_memory_mib"]["maximum"]

    # A Core from before EV74 memory reports the whole CMA pool in use instead, which is not the model's.
    earlier = {key: value for key, value in telemetry.items() if key != "ev74_memory_mib"}
    earlier["cma_memory_mib"] = {**telemetry["mla_memory_mib"], "key": "ev74_cma_used_mb", "mean": 863.8}
    metrics = model_report.from_performance(
        Saved({**CORE_REPORT, "telemetry": earlier}), {"model": Model("m")}, workload="w"
    ).document["metrics"]

    assert not any("ev74" in name or "cma" in name for name in metrics)


def test_a_script_timed_model_passes_its_telemetry_and_each_components_mla_stats(tmp_path):
    # A hand-filled BenchmarkReport holds no MLA stats; each component's come from its own Core benchmark.
    measured = {
        **CORE_REPORT,
        "telemetry": {},
        "mla_layer_stats": {"status": "not requested", "layers": []},
        "mla_stage_stats": {"status": "not requested", "stages": []},
    }
    layer_stats = {"backbone": CORE_REPORT["mla_layer_stats"], "decoder": {"status": "mla-rt not found", "layers": []}}
    stage_stats = {"backbone": CORE_REPORT["mla_stage_stats"], "decoder": {"status": "mla-rt not found", "stages": []}}

    model_report.from_performance(
        Saved(measured),
        {"backbone": Model("backbone"), "decoder": Model("decoder")},
        workload="Backbone, proposals, decoder",
        telemetry=Saved(CORE_REPORT["telemetry"]),
        mla_layer_stats=layer_stats,
        mla_stage_stats=stage_stats,
    ).save(tmp_path)

    report = saved_report(tmp_path)
    assert list(report["components"]) == ["backbone", "decoder"]
    for component in ("backbone", "decoder"):
        assert report["components"][component]["mla_layer_stats"] == layer_stats[component]
        assert report["components"][component]["mla_stage_stats"] == stage_stats[component]
    assert report["metrics"]["avg_power_watts"] == CORE_REPORT["telemetry"]["power_som_watts"]["mean"]


def alone(component, fps, power=CORE_REPORT["telemetry"]["power_som_watts"]["mean"]):
    """One component's report, measured alone with Core's benchmark."""
    telemetry = {
        **CORE_REPORT["telemetry"],
        "power_som_watts": {**CORE_REPORT["telemetry"]["power_som_watts"], "mean": power},
    }
    measured = {**CORE_REPORT, "fps": fps, "telemetry": telemetry}
    return model_report.from_performance(Saved(measured), {component: Model(component)}, workload=f"{component} alone")


def pipeline_timing():
    """What a script times of the whole model: no Core telemetry or MLA stats of its own."""
    return {
        **CORE_REPORT,
        "fps": 30.0,
        "latency_ms": 50.0,
        "telemetry": {},
        "mla_layer_stats": {"status": "not requested", "layers": []},
        "mla_stage_stats": {"status": "not requested", "stages": []},
    }


def test_a_whole_model_report_carries_each_component_measured_alone_beside_its_own_metrics(tmp_path):
    components = {"backbone": alone("backbone", 120.0, power=6.0), "decoder": alone("decoder", 300.0, power=4.0)}
    whole = model_report.from_performance(
        Saved(pipeline_timing()),
        {"backbone": Model("pipeline-backbone"), "decoder": Model("pipeline-decoder")},
        workload="Backbone, proposals, decoder",
        telemetry=Saved(CORE_REPORT["telemetry"]),
        components=components,
    )
    whole.save(tmp_path)

    report = saved_report(tmp_path)
    # The whole model's metrics are its own timing and telemetry, never a sum or mean of its components'.
    assert report["metrics"]["throughput_fps"] == 30.0 and report["metrics"]["latency_avg_ms"] == 50.0
    assert report["metrics"]["avg_power_watts"] == CORE_REPORT["telemetry"]["power_som_watts"]["mean"]
    assert list(report["components"]) == ["backbone", "decoder"]
    for name, rate, power in (("backbone", 120.0, 6.0), ("decoder", 300.0, 4.0)):
        component = report["components"][name]
        assert component["metrics"]["throughput_fps"] == rate
        assert component["metrics"]["avg_power_watts"] == power
        assert component["metrics"]["energy_per_inference_joules"] == pytest.approx(power / rate)
        assert component["workload"] == f"{name} alone"
        assert component["telemetry"]["power_som_watts"]["mean"] == power
        # The MLA stats come from the run alone; the execution plan is the one the whole model ran.
        assert component["mla_layer_stats"] == CORE_REPORT["mla_layer_stats"]
        assert component["mla_stage_stats"] == CORE_REPORT["mla_stage_stats"]
        assert component["execution_plan"]["model"] == f"pipeline-{name}"
        assert json.loads((tmp_path / f"{name}-benchmark-report.json").read_text())["fps"] == rate
    assert json.loads((tmp_path / model_report.CORE_REPORT_FILE).read_text())["fps"] == 30.0
    # Building the whole-model report leaves the component reports as they were.
    assert "execution_plan" in components["backbone"].document["components"]["backbone"]


@pytest.mark.parametrize(("components", "models", "extra", "message"), [
    ({"model": "model"}, ["model"], {}, "measured only as the whole model"),
    ({"backbone": "backbone"}, ["backbone", "decoder"], {}, "exactly the components"),
    ({"backbone": "decoder", "decoder": "decoder"}, ["backbone", "decoder"], {}, "exactly that component"),
    ({"backbone": "backbone", "decoder": "decoder"}, ["backbone", "decoder"],
     {"mla_layer_stats": {"backbone": {}, "decoder": {}}}, "do not also pass mla_layer_stats"),
    ({"backbone": "backbone", "decoder": "decoder"}, ["backbone", "decoder"],
     {"mla_stage_stats": {"backbone": {}, "decoder": {}}}, "mla_stage_stats"),
])  # fmt: skip
def test_components_measured_alone_must_match_the_whole_model(components, models, extra, message):
    reports = {name: alone(measured, 100.0) for name, measured in components.items()}
    with pytest.raises(ValueError, match=message):
        model_report.from_performance(
            Saved(pipeline_timing()), {name: Model(name) for name in models}, workload="w", components=reports, **extra
        )


def test_components_measured_alone_follow_the_whole_models_order():
    report = model_report.from_performance(
        Saved(pipeline_timing()),
        {"backbone": Model("b"), "decoder": Model("d")},
        workload="w",
        components={"decoder": alone("decoder", 200.0), "backbone": alone("backbone", 100.0)},
    ).document
    assert list(report["components"]) == ["backbone", "decoder"]
    assert report["components"]["decoder"]["metrics"]["throughput_fps"] == 200.0


def test_components_measured_alone_need_the_whole_models_runtime():
    decoder = alone("decoder", 100.0)
    decoder.document["runtime"]["pyneat"] = "another-runtime"
    with pytest.raises(ValueError, match="same runtime"):
        model_report.from_performance(
            Saved(pipeline_timing()),
            {"backbone": Model("b"), "decoder": Model("d")},
            workload="w",
            components={"backbone": alone("backbone", 100.0), "decoder": decoder},
        )


@pytest.mark.parametrize("missing", ["metrics", "workload", "telemetry"])
def test_a_component_measured_alone_gives_metrics_workload_and_telemetry_together(missing):
    report = model_report.from_performance(
        Saved(pipeline_timing()),
        {"backbone": Model("b"), "decoder": Model("d")},
        workload="w",
        components={"backbone": alone("backbone", 100.0), "decoder": alone("decoder", 100.0)},
    ).document
    del report["components"]["decoder"][missing]
    assert not SCHEMA.is_valid(report)
    for field in {"metrics", "workload", "telemetry"} - {missing}:
        del report["components"]["decoder"][field]
    assert SCHEMA.is_valid(report)


def test_several_components_need_their_mla_stats():
    with pytest.raises(ValueError, match="mla_layer_stats"):
        model_report.from_performance(Saved(CORE_REPORT), {"a": Model("a"), "b": Model("b")}, workload="w")


def test_telemetry_in_an_unexpected_unit_is_rejected():
    power = {**CORE_REPORT["telemetry"]["power_som_watts"], "unit": "mW"}
    telemetry = {**CORE_REPORT["telemetry"], "power_som_watts": power}

    with pytest.raises(ValueError, match="power_som_watts"):
        model_report.from_performance(Saved({**CORE_REPORT, "telemetry": telemetry}), {"m": Model("m")}, workload="w")


def test_accuracy_report_validates_against_the_schema(tmp_path):
    coco = {"split": "val2017", "evaluated_samples": 5000, "available_samples": 5000}
    model_report.from_accuracy(
        {
            "validation": {**coco, "metrics": {"coco_map": 0.4, "coco_ap50": 0.55}, "details": {"detections": 12}},
            "sampled": {**coco, "evaluated_samples": 500, "metrics": {"coco_map": 0.39}},
        }
    ).save(tmp_path)

    report = saved_report(tmp_path)
    assert report["stage"] == "accuracy"
    assert list(report["datasets"]) == ["validation", "sampled"]
    assert report["datasets"]["validation"]["metrics"] == {"coco_map": 0.4, "coco_ap50": 0.55}
    assert report["datasets"]["sampled"] == {
        **coco,
        "evaluated_samples": 500,
        "metrics": {"coco_map": 0.39},
        "details": {},
    }


def test_accuracy_report_keeps_disparity_errors_in_their_units(tmp_path):
    # OpenStereo reports EPE in pixels and D1-all as a percentage, both lower is better; neither is a 0-1 ratio.
    scene_flow = {"split": "test", "evaluated_samples": 4370, "available_samples": 4370}
    result = {**scene_flow, "metrics": {"epe": 1.25, "d1_all": 2.82}}
    model_report.from_accuracy({"scene-flow-val": result}).save(tmp_path)

    assert saved_report(tmp_path)["datasets"]["scene-flow-val"]["metrics"] == {"epe": 1.25, "d1_all": 2.82}


SAMPLES = {"split": "val", "evaluated_samples": 1, "available_samples": 1}


def test_speech_error_rates_are_unbounded_because_insertions_can_exceed_the_reference(tmp_path):
    result = {**SAMPLES, "metrics": {"wer": 1.2, "wer_as_written": 1.3, "cer": 0.0731}}
    model_report.from_accuracy({"fleurs-en-us-test": result}).save(tmp_path)
    assert saved_report(tmp_path)["datasets"]["fleurs-en-us-test"]["metrics"] == result["metrics"]
    assert {model_report.METRICS[name]["direction"] for name in result["metrics"]} == {"lower"}


def test_depth_error_is_unbounded_but_threshold_accuracy_is_a_fraction(tmp_path):
    result = {**SAMPLES, "metrics": {"abs_rel": 1.25, "delta1": 0.89}}
    model_report.from_accuracy({"nyu-depth-v2-default": result}).save(tmp_path)
    assert saved_report(tmp_path)["datasets"]["nyu-depth-v2-default"]["metrics"] == result["metrics"]


@pytest.mark.parametrize(
    ("datasets", "message"),
    [
        ({}, "at least one dataset"),
        ({"validation": {**SAMPLES, "metrics": {"made_up_metric": 0.1}}}, "validation: unknown"),
        ({"validation": {**SAMPLES, "metrics": {"latency_avg_ms": 0.1}}}, "validation: unknown"),
        ({"validation": {**SAMPLES, "metrics": {"coco_map": 1.5}}}, "ratio"),
        ({"validation": {**SAMPLES, "metrics": {"d1_all": 101.0}}}, "d1_all must be a percentage from 0 to 100"),
        ({"validation": {**SAMPLES, "metrics": {"epe": -0.1}}}, "epe must be at least 0 px"),
        ({"validation": {**SAMPLES, "metrics": {"epe": float("inf")}}}, "epe must be at least 0 px"),
        ({"validation": {**SAMPLES, "metrics": {"abs_rel": -0.1}}}, "abs_rel must be at least 0 ratio"),
        ({"validation": {**SAMPLES, "metrics": {"abs_rel": float("inf")}}}, "abs_rel must be at least 0 ratio"),
        ({"validation": {**SAMPLES, "metrics": {"abs_rel": float("nan")}}}, "abs_rel must be at least 0 ratio"),
        ({"validation": {**SAMPLES, "metrics": {"delta1": 1.01}}}, "delta1 must be a ratio from 0 to 1"),
        ({"validation": {**SAMPLES, "metrics": {"wer": -0.01}}}, "wer must be at least 0 ratio"),
        ({"validation": {**SAMPLES, "metrics": {"cer": float("nan")}}}, "cer must be at least 0 ratio"),
        ({"validation": {**SAMPLES, "evaluated_samples": 2, "metrics": {"coco_map": 0.5}}}, "evaluated_samples"),
        ({"validation": {"metrics": {"coco_map": 0.5}}}, "validation must give metrics, split"),
        ({"validation": {**SAMPLES, "metrics": {"coco_map": 0.5}, "notes": "x"}}, "validation must give"),
    ],
)
def test_accuracy_rejects_what_the_registry_cannot_publish(datasets, message):
    with pytest.raises(ValueError, match=message):
        model_report.from_accuracy(datasets)


def test_every_metric_names_its_stage_unit_direction_and_measurement():
    for name, metric in model_report.METRICS.items():
        assert metric["stage"] in {"performance", "accuracy"}, name
        assert metric["direction"] in {"higher", "lower", "neutral"}, name
        assert metric["unit"] and metric["label"] and metric["registry_name"], name
        assert not metric.get("required") or metric["stage"] == "performance", name
    assert model_report.REQUIRED_PERFORMANCE_METRICS == [
        "latency_avg_ms",
        "throughput_fps",
        "avg_power_watts",
        "energy_per_inference_joules",
    ]


def test_the_package_needs_only_the_standard_library():
    probe = (
        "import sys, model_report, model_report.generation_benchmark, model_report.board_telemetry, "
        "model_report.speech_accuracy, model_report.speech_error_rates, model_report.speech_performance, "
        "model_report.speech_timing, model_report.speech_transcript; "
        "third_party = {name.partition('.')[0] for name in sys.modules} - set(sys.stdlib_module_names); "
        "print(sorted(third_party - {'model_report', '__main__'}))"
    )
    result = subprocess.run(
        # Exclude site packages and system sitecustomize; the package promises a standard-library-only import.
        [sys.executable, "-I", "-S", "-c", f"import sys; sys.path.insert(0, {str(REPOSITORY / 'tools')!r}); {probe}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]"


def test_native_performance_script_runs_without_registry_package(tmp_path):
    shutil.copytree(REPOSITORY / "tools/model_report", tmp_path / "model_report")
    script = REPOSITORY / "models/qwen3_0_6b/scripts/performance.py"
    probe = (
        f"import sys, runpy; sys.path.insert(0, {str(tmp_path)!r}); "
        f"sys.argv = [{str(script)!r}, '--help']; runpy.run_path({str(script)!r}, run_name='__main__')"
    )
    result = subprocess.run([sys.executable, "-I", "-S", "-c", probe], capture_output=True, text=True, check=True)
    assert "--deployment" in result.stdout and "--output" in result.stdout


class BenchmarkOptions:
    """PyNeat's BenchmarkOptions, which rejects a field Core does not have."""

    __slots__ = (
        "num_samples",
        "min_duration_ms",
        "include_mla_layer_stats",
        "include_mla_stage_stats",
        "resize_mode",
        "inputs",
    )


ANY = object()


class PreprocessSettings(types.SimpleNamespace):
    """A PyNeat preprocessing struct that rejects each legacy setting.

    A step turns on from the settings that describe it: a color format, a preset, explicit statistics, a resize
    mode. `Off` stays allowed, because a script on the tensor route turns the image steps off.
    """

    def __init__(self, **rejected):
        super().__init__()
        object.__setattr__(self, "_rejected", rejected)  # field: the value it may not take, or ANY

    def __setattr__(self, name, value):
        if name in self._rejected and self._rejected[name] in (ANY, value):
            raise AttributeError(
                f"{name} = {value!r} is a legacy preprocessing setting; set the step's own settings: "
                "a color format, a preset or normalize.has_explicit_stats, and resize.mode with resize.enable = On"
            )
        super().__setattr__(name, value)


class ModelOptions:
    """PyNeat's ModelOptions, with the preprocessing and execution fields the scripts set."""

    def __init__(self):
        self.preprocess = PreprocessSettings(enable=ANY)
        self.preprocess.resize = PreprocessSettings(width=ANY, height=ANY, scaling_type=ANY)
        self.preprocess.normalize = PreprocessSettings(enable="AutoFlag.On")
        self.preprocess.color_convert = PreprocessSettings(enable="AutoFlag.On")
        self.advanced_execution = types.SimpleNamespace()
        self.processcvu = types.SimpleNamespace()
        self.superpoint = types.SimpleNamespace()
        self.semantic_segmentation = types.SimpleNamespace()


class Enum:
    """A PyNeat enum whose every member is its qualified name, so a script passing another enum's member shows."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, member):
        return f"{self._name}.{member}"


PYNEAT_ENUMS = (
    "AutoFlag",
    "BoxDecodeType",
    "BoxDecodeTypeOption",
    "InputKind",
    "NormalizePreset",
    "PixelFormat",
    "PreprocessColorFormat",
    "ResizeInterpolation",
    "ResizeMode",
    "SuperPointProfile",
    "TensorLayout",
    "TensorMemory",
)


# A 4:3 image letterboxes to 960x720 in the 1280x720 frame, with 160 grey columns on each side.
SOURCE_SIZE, IMAGE_COLUMNS, FILL = (480, 640), slice(160, 1120), 114
# Each 960x540 Scene Flow view fills a 720p frame without padding.
STEREO_VIEW, STEREO_LEFT, STEREO_RIGHT = (540, 960), 60, 90
STEREO_PAIR = "FlyingThings3D/frames_finalpass/TEST/A/0000/{view}/0006.png"


def assert_turns_each_step_on(options):
    """The resize runs with the script's mode only when resize.enable is On, and normalization stays off without a
    preset or explicit statistics, so only an explicit Off may leave it out."""
    preprocess, normalize = options.preprocess, options.preprocess.normalize
    if hasattr(preprocess.resize, "mode"):
        assert preprocess.resize.enable == "AutoFlag.On"
    assert (
        hasattr(preprocess, "preset")
        or getattr(normalize, "has_explicit_stats", False)
        or getattr(normalize, "enable", None) == "AutoFlag.Off"
    )


def write_image(path, value, size=SOURCE_SIZE):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((*size, 3), value, np.uint8))


def benchmark_dataset(root):
    """A dataset with the files each script samples from: COCO val2017, ImageNet's val2012 and ImageNet mini's val
    split, a DAVIS val sequence, an HPatches val sequence, DOTA's val images, Pittsburgh 30k, ADE20K's validation
    images, and the Scene Flow test list. Only the second COCO image labels a person, so a pose script must pick it."""
    write_image(root / STEREO_PAIR.format(view="left"), STEREO_LEFT, STEREO_VIEW)
    write_image(root / STEREO_PAIR.format(view="right"), STEREO_RIGHT, STEREO_VIEW)
    disparity = STEREO_PAIR.replace("frames_finalpass", "disparity").format(view="left").replace(".png", ".pfm")
    pair = f"{STEREO_PAIR.format(view='left')} {STEREO_PAIR.format(view='right')} {disparity}\n"
    (root / "sceneflow_finalpass_test.txt").write_text(pair, encoding="utf-8")
    write_image(root / "val/bear/00000.jpg", 200)
    write_image(root / "annotations/bear/00000.png", 1)
    (root / "val.txt").write_text("bear\n", encoding="utf-8")
    write_image(root / "val2017/000000000001.jpg", 90)
    write_image(root / "val2017/000000000002.jpg", 200)
    write_image(root / "val2012/ILSVRC2012_val_00000001.JPEG", 200)
    write_image(root / "val/n01440764/ILSVRC2012_val_00000001.webp", 200)
    write_image(root / "val/images/P0001.jpg", 90)
    write_image(root / "val/images/P0003.jpg", 200)
    write_image(root / "val/v_scene/1.ppm", 200)
    write_image(root / "val/rgb_0001.jpg", 200)
    write_image(root / "test/rgb_0001.jpg", 200)
    write_image(root / "images/000/000000_pitch1_yaw1.jpg", 200)
    # Under the archive's top folder, so that no other script's images/ glob finds it.
    write_image(root / "ade20k-val/images/validation/ADE_val_00000001.jpg", 200)
    keypoints = {
        "images": [{"id": 1, "file_name": "000000000001.jpg"}, {"id": 2, "file_name": "000000000002.jpg"}],
        "annotations": [{"image_id": 1, "num_keypoints": 0}, {"image_id": 2, "num_keypoints": 17}],
    }
    (root / "annotations/person_keypoints_val2017.json").write_text(json.dumps(keypoints), encoding="utf-8")
    return root


def assert_letterboxed_frame(frame):
    assert (frame.shape, str(frame.dtype)) == ((720, 1280, 3), "uint8")
    assert (frame[:, : IMAGE_COLUMNS.start] == FILL).all() and (frame[:, IMAGE_COLUMNS.stop :] == FILL).all()
    pixel = frame[0, IMAGE_COLUMNS.start]
    assert (pixel != FILL).all() and (frame[:, IMAGE_COLUMNS] == pixel).all()


def manifest(script: Path) -> dict:
    return yaml.safe_load((script.parents[1] / "model.yaml").read_text(encoding="utf-8"))


def first_accuracy_dataset(script: Path) -> dict | None:
    return next(iter(manifest(script).get("accuracy", {}).get("datasets", [])), None)


def performance_scripts(*, components: bool) -> list[Path]:
    """The scripts of the ONNX models that declare performance, with one component or with several."""
    scripts = []
    for path in sorted(REPOSITORY.glob("models/*/scripts/performance.py")):
        model = manifest(path)
        if (
            "performance" in model
            and model["compilation"]["format"] == "onnx"
            and ("components" in model["compilation"]) == components
        ):
            scripts.append(path)
    assert scripts
    return scripts


def takes_images(script: Path) -> bool:
    """Whether the model a performance script measures declares an image or video input."""
    return not {"image", "video"}.isdisjoint(manifest(script)["modalities"]["inputs"])


def components_measured_apart(script: Path) -> bool:
    """Whether each component answers its own requests, as an image and a text encoder do."""
    return manifest(script)["performance"].get("scope") == "components"


class Benchmark:
    """Runs a model's performance.py command with PyNeat and the class's infer() replaced.

    The model's own tests cover what infer() does. The rest is real: the arguments, the dataset image, the package,
    the class's constructor, the benchmark request and the report.
    """

    def __init__(self, script, tmp_path, monkeypatch, isolated_script_dir):
        self.script, self.tmp_path = script, tmp_path
        self.monkeypatch, self.isolated_script_dir = monkeypatch, isolated_script_dir
        self.output = tmp_path / "output"
        self.failure = None
        self.events, self.images, self.packages, self.requests = [], [], [], []

        roles = manifest(script)["compilation"].get("components")
        # The folder holds another build too, and the command measures the one it is given.
        (tmp_path / "other_mpk.tar.gz").touch()
        self.arguments = ["--output", str(self.output)]
        for role in roles or ["model"]:
            build = f"w16a16_{role}" if roles else "w16a16"
            archive = tmp_path / f"{script.parents[1].name}_{build}_mpk.tar.gz"
            archive.write_text(role, encoding="utf-8")
            self.arguments += ["--mpk", f"{role}={archive}" if roles else str(archive)]

        dataset = first_accuracy_dataset(script)
        if dataset:
            directory = benchmark_dataset(tmp_path / "dataset")
            self.arguments += ["--dataset", f"{dataset['id']}-{dataset['variant']}={directory}"]

    def run(self):
        benchmark = self

        class ScriptModel(Model):
            def __init__(self, path, options=None):
                super().__init__("model")
                archive = Path(path)
                self._output_dtype = (
                    "EVXX_BFLOAT16" if ("w16a16" in archive.name or "w8a16" in archive.name) else "INT8"
                )
                if options is not None:
                    benchmark.packages.append((archive, archive.read_text(encoding="utf-8")))
                    if options.preprocess.kind == "InputKind.Image":
                        assert_turns_each_step_on(options)

            def preprocess_requirements(self):
                return types.SimpleNamespace(output_dtype=self._output_dtype)

            def benchmark(self, options):
                assert benchmark.events[0] == "infer" and benchmark.events[-1] == "close"
                assert benchmark.packages[0][0].is_file()
                benchmark.requests.append(options)
                return Saved(CORE_REPORT)

            def info(self):
                return types.SimpleNamespace(selection=types.SimpleNamespace(selected_post_kind="boxdecode"))

        def infer(model, *inputs, **options):
            self.preflight_model = model
            self.events.append("infer")
            self.images.append([image.copy() for image in inputs if isinstance(image, np.ndarray)])
            if self.failure:
                raise self.failure

        pyneat = types.SimpleNamespace(
            __version__="3.0.0",
            build_info=lambda: {"version": "3.0.0"},
            Model=ScriptModel,
            ModelOptions=ModelOptions,
            BenchmarkOptions=BenchmarkOptions,
            Tensor=types.SimpleNamespace(from_numpy=lambda array, **options: array.copy()),
            **{name: Enum(name) for name in PYNEAT_ENUMS},
        )
        self.monkeypatch.setitem(sys.modules, "pyneat", pyneat)
        self.monkeypatch.setattr(sys, "argv", [str(self.script), *self.arguments])

        with self.isolated_script_dir(self.script.parent):
            inference = importlib.import_module("inference")
            model_class = getattr(inference, class_name_for(self.script.parents[1].name))
            self.monkeypatch.setattr(model_class, "infer", infer)
            self.monkeypatch.setattr(model_class, "close", lambda _: self.events.append("close"))
            runpy.run_path(str(self.script), run_name="__main__")


@pytest.fixture
def benchmark(script, tmp_path, monkeypatch, isolated_script_dir):
    return Benchmark(script, tmp_path, monkeypatch, isolated_script_dir)


def assert_core_benchmark(benchmark):
    (package,) = benchmark.packages
    assert package[1] == "model" and not package[0].exists()

    (request,) = benchmark.requests
    assert request.include_mla_layer_stats and request.include_mla_stage_stats
    assert request.num_samples >= 1000 and request.min_duration_ms >= 60_000
    (timed,) = request.inputs if isinstance(request.inputs, list) else [request.inputs]
    (images,) = benchmark.images
    # Stereo joins both views. Some classifiers crop the frame and feature extractors use grayscale.
    if len(images) == 2:
        np.testing.assert_array_equal(timed, np.concatenate(images, axis=1))
    elif timed.size == images[0].size:
        np.testing.assert_array_equal(timed.reshape(images[0].shape), images[0], strict=True)
    else:
        model = benchmark.preflight_model
        expected = model.image_inputs(images[0])[0] if hasattr(model, "image_inputs") else model.frame_tensor(images[0])
        np.testing.assert_array_equal(timed, expected, strict=True)

    report = saved_report(benchmark.output)
    assert report["metrics"]["throughput_fps"] == CORE_REPORT["fps"]
    assert report["metrics"]["latency_avg_ms"] == CORE_REPORT["latency_ms"]
    assert list(report["components"]) == ["model"]
    assert report["components"]["model"]["mla_layer_stats"] == CORE_REPORT["mla_layer_stats"]
    assert report["components"]["model"]["mla_stage_stats"] == CORE_REPORT["mla_stage_stats"]
    return report


# A model whose inputs are not images, such as a keypoint matcher, benchmarks a sample its own tests cover.
@pytest.mark.parametrize(
    "script",
    [path for path in performance_scripts(components=False) if takes_images(path) and first_accuracy_dataset(path)],
    ids=lambda path: path.parents[1].name,
)
def test_single_component_benchmark_uses_a_dataset_image(script, benchmark):
    benchmark.run()

    report = assert_core_benchmark(benchmark)
    images = benchmark.images[0]
    if first_accuracy_dataset(script)["id"] == "scene-flow":
        left, right = images
        assert left.shape == right.shape == (720, 1280, 3)
        assert (left == STEREO_LEFT).all() and (right == STEREO_RIGHT).all()
    else:
        assert_letterboxed_frame(*images)
    files = (path for path in (benchmark.tmp_path / "dataset").rglob("*") if path.is_file())
    assert any(path.name in report["workload"] for path in files)


@pytest.mark.parametrize(
    "script",
    [path for path in performance_scripts(components=False) if takes_images(path) and not first_accuracy_dataset(path)],
    ids=lambda path: path.parents[1].name,
)
def test_single_component_benchmark_without_a_dataset_times_a_fixed_frame(
    script, tmp_path, monkeypatch, isolated_script_dir
):
    frames = []
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        benchmark = Benchmark(script, tmp_path / name, monkeypatch, isolated_script_dir)
        benchmark.run()
        assert assert_core_benchmark(benchmark)["workload"]
        frames += benchmark.images[0]

    first, second = frames
    assert first.shape == (720, 1280, 3) and first.std() > 0
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "script",
    [
        path
        for components in (False, True)
        for path in performance_scripts(components=components)
        if takes_images(path) and not components_measured_apart(path)
    ],
    ids=lambda path: path.parents[1].name,
)
def test_failed_prediction_stops_the_benchmark_before_timing(script, benchmark):
    benchmark.failure = RuntimeError("prediction failed")

    with pytest.raises(RuntimeError, match="prediction failed"):
        benchmark.run()

    assert benchmark.events[0] == "infer" and set(benchmark.events[1:]) == {"close"}
    assert not benchmark.requests and not (benchmark.output / "model-report.json").exists()
    if "components" in manifest(script)["compilation"]:
        assert_letterboxed_frame(*benchmark.images[0])


@pytest.mark.parametrize(
    "script",
    [path for path in performance_scripts(components=True) if not components_measured_apart(path)],
    ids=lambda path: path.parents[1].name,
)
def test_every_multi_component_script_measures_each_component_alone(script, monkeypatch, isolated_script_dir):
    loaded, requests = [], []

    class ScriptModel(Model):
        def __init__(self, *args):
            super().__init__("backbone")
            loaded.append(args)

        def benchmark(self, options):
            requests.append(options)
            return types.SimpleNamespace(
                fps=CORE_REPORT["fps"], latency_ms=CORE_REPORT["latency_ms"], save=Saved(CORE_REPORT).save
            )

    monkeypatch.setitem(
        sys.modules,
        "pyneat",
        types.SimpleNamespace(
            __version__="3.0.0",
            build_info=lambda: {"version": "3.0.0"},
            Model=ScriptModel,
            BenchmarkOptions=BenchmarkOptions,
        ),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace())

    model = ScriptModel("backbone.tar.gz", "the whole model's options")
    with isolated_script_dir(script.parent):
        report = runpy.run_path(str(script))["measure_component"]("backbone", model)

    # Core's synthetic inputs on the Model the whole model ran, with its options, for as long as a single-component
    # benchmark; the MPK is not loaded again.
    assert loaded == [("backbone.tar.gz", "the whole model's options")]
    (request,) = requests
    assert request.num_samples >= 1000 and request.min_duration_ms >= 60_000
    assert request.include_mla_layer_stats and request.include_mla_stage_stats
    assert not hasattr(request, "inputs")
    document = report.document
    SCHEMA.validate(document)
    assert list(document["components"]) == ["backbone"]
    assert document["metrics"]["throughput_fps"] == CORE_REPORT["fps"]
    assert document["metrics"]["latency_avg_ms"] == CORE_REPORT["latency_ms"]
    assert "backbone" in document["workload"] and "synthetic" in document["workload"].lower()
    assert document["components"]["backbone"]["mla_layer_stats"] == CORE_REPORT["mla_layer_stats"]
    assert document["components"]["backbone"]["mla_stage_stats"] == CORE_REPORT["mla_stage_stats"]


@pytest.mark.parametrize(
    "script",
    [path for path in performance_scripts(components=True) if takes_images(path) and not first_accuracy_dataset(path)],
    ids=lambda path: path.parents[1].name,
)
def test_every_multi_component_script_without_a_dataset_feeds_a_fixed_frame(script, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "pyneat",
        types.SimpleNamespace(
            ModelOptions=ModelOptions,
            Tensor=types.SimpleNamespace(from_numpy=lambda array, **options: array.copy()),
            **{name: Enum(name) for name in PYNEAT_ENUMS},
        ),
    )
    functions = runpy.run_path(str(script))

    first, second = functions["synthetic_frame"](), functions["synthetic_frame"]()

    # Every run measures the same realistic 720p frame, not a blank one, on Neat's image route.
    assert (first.shape, str(first.dtype)) == ((720, 1280, 3), "uint8")
    assert (first == second).all() and first.std() > 10
    options = functions["image_options"]()
    assert options.preprocess.kind == "InputKind.Image"
    assert_turns_each_step_on(options)
    height, width = first.shape[:2]
    assert (options.preprocess.input_max_width, options.preprocess.input_max_height) == (width, height)


def test_model_code_uses_cores_mla_stats_names():
    """Core renamed include_layer_stats and total_execution_time_us; PyNeat rejects the old option."""
    old_names = ("include_layer_stats", "total_execution_time_us")
    uses = [
        f"{path.relative_to(REPOSITORY)}: {name}"
        for path in sorted(REPOSITORY.glob("models/**/*.py"))
        for name in old_names
        if name in path.read_text(encoding="utf-8")
    ]
    assert uses == []


def test_model_code_sets_no_legacy_preprocessing_setting():
    """No model script sets the model-wide enable flag, the color or normalize enable flag On, scaling_type or a
    resize size. Each step turns on from the settings that describe it, and Neat takes the size from the MPK. The
    fake ModelOptions rejects them only in the scripts the tests run; this covers every script."""
    legacy = re.compile(
        r"\.preprocess\.(enable\s*=(?!=)|(color_convert|normalize)\.enable\s*=\s*\w+\.AutoFlag\.On\b"
        r"|resize\.(width|height|scaling_type)\s*=(?!=))"
    )
    uses = [
        f"{path.relative_to(REPOSITORY)}:{number}: {line.strip()}"
        for path in sorted(REPOSITORY.glob("models/**/*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if legacy.search(line)
    ]
    assert uses == []


def image_route_settings(path):
    """Each image-route ModelOptions a script builds, as its preprocessing settings by field, per function or module."""
    import ast

    def scope_nodes(statements):
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            yield statement
            for child in ast.iter_child_nodes(statement):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                yield from scope_nodes([child])

    tree = ast.parse(path.read_text(encoding="utf-8"))
    bodies = [tree.body] + [
        node.body for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for body in bodies:
        settings = {}
        for node in scope_nodes(body):
            for target in getattr(node, "targets", []) if isinstance(node, ast.Assign) else []:
                name, _, field = ast.unparse(target).partition(".preprocess.")
                if field:
                    settings.setdefault(name, {})[field] = ast.unparse(node.value)
        yield from (fields for fields in settings.values() if fields.get("kind", "").endswith("InputKind.Image"))


def test_image_routes_enable_configured_resize_modes_and_specify_normalization():
    """The source-level form of assert_turns_each_step_on, for the scripts no test runs, such as accuracy.py and a
    multi-component model's options."""
    missing = [
        f"{path.relative_to(REPOSITORY)}: {fields}"
        for path in sorted(REPOSITORY.glob("models/*/scripts/*.py"))
        for fields in image_route_settings(path)
        if ("resize.mode" in fields and not fields.get("resize.enable", "").endswith("AutoFlag.On"))
        or not (
            "preset" in fields
            or fields.get("normalize.has_explicit_stats") == "True"
            or fields.get("normalize.enable", "").endswith("AutoFlag.Off")
        )
    ]
    assert missing == []


def test_independent_components_keep_their_own_metrics_telemetry_and_evidence(tmp_path):
    image = model_report.from_performance(Saved(CORE_REPORT), {"image_encoder": Model("image")}, workload="image")
    text_core = {
        **CORE_REPORT,
        "fps": 600.0,
        "latency_ms": 2.0,
        "telemetry": {
            **CORE_REPORT["telemetry"],
            "power_som_watts": {**CORE_REPORT["telemetry"]["power_som_watts"], "mean": 4.0},
        },
    }
    text = model_report.from_performance(Saved(text_core), {"text_encoder": Model("text")}, workload="text")
    model_report.from_component_performance({"image_encoder": image, "text_encoder": text}).save(tmp_path)
    report = saved_report(tmp_path)
    assert report["scope"] == "components" and "metrics" not in report and "telemetry" not in report
    for name, expected in (("image_encoder", image), ("text_encoder", text)):
        component = report["components"][name]
        for key in ("metrics", "telemetry", "workload"):
            assert component[key] == expected.document[key]
        assert (tmp_path / f"{name}-benchmark-report.json").is_file()
    assert report["components"]["text_encoder"]["metrics"]["energy_per_inference_joules"] == pytest.approx(4 / 600)


def test_component_reports_reject_wrong_components_and_mixed_runtimes():
    image = model_report.from_performance(Saved(CORE_REPORT), {"image": Model("image")}, workload="image")
    with pytest.raises(ValueError, match="exactly that component"):
        model_report.from_component_performance({"text": image})
    image.document["runtime"]["pyneat"] = "another-runtime"
    with pytest.raises(ValueError, match="same runtime"):
        model_report.from_component_performance({"image": image})
    with pytest.raises(ValueError, match="at least one component"):
        model_report.from_component_performance({})
