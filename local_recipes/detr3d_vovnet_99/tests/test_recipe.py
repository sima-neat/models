"""Guards for source boundaries, interface layouts, deployment ownership and reporting."""

import json
import tarfile
from io import BytesIO

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper


def original_fixture():
    inputs = [
        helper.make_tensor_value_info(k, TensorProto.FLOAT, v)
        for k, v in {"images": [6, 3, 928, 1600], "lidar2img": [1, 6, 4, 4], "image_hw": [2]}.items()
    ]
    outputs = [
        helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 900, 10]) for n in ["class_logits", "box_predictions"]
    ]
    grid = numpy_helper.from_array(np.zeros((6, 1, 1, 2), np.float32), "grid")
    nodes = [
        helper.make_node(
            "GridSample",
            ["images", "grid"],
            [f"sample_{i}"],
            name=f"sample_{i}",
            mode="bilinear",
            padding_mode="zeros",
            align_corners=0,
        )
        for i in range(24)
    ]
    nodes += [
        helper.make_node(
            "Constant", [], [v.name], name=v.name, value=numpy_helper.from_array(np.zeros((1, 900, 10), np.float32))
        )
        for v in outputs
    ]
    return helper.make_model(
        helper.make_graph(nodes, "original", inputs, outputs, [grid]), opset_imports=[helper.make_opsetid("", 17)]
    )


@pytest.mark.parametrize("case", ["valid", "resolution", "cameras", "dtype", "sampling", "count", "opset"])
def test_source_rejects_a_different_export(script, case):
    surgery = script("surgery")
    model = original_fixture()
    if case == "resolution":
        model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 256
    elif case == "cameras":
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    elif case == "dtype":
        model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT16
    elif case == "sampling":
        model.graph.node[0].attribute[0].i = 1
    elif case == "count":
        del model.graph.node[0]
    elif case == "opset":
        model.opset_import[0].version += 1

    if case == "valid":
        surgery.validate_source(model)
    else:
        with pytest.raises(ValueError, match="Unsupported DETR3D graph"):
            surgery.validate_source(model)


def test_extraction_stops_at_boundary_without_reimporting_its_producer(script):
    surgery = script("surgery")
    model = original_fixture()
    model.graph.node.extend(
        [
            helper.make_node("Constant", [], ["boundary"], name="upstream", value_float=7.0),
            helper.make_node("Constant", [], ["bias"], name="bias", value_float=2.0),
            helper.make_node("Add", ["boundary", "bias"], ["out"], name="local"),
        ]
    )

    part = surgery.SourceGraph(model).extract("component", {"boundary": []}, {"out": []})

    assert {node.name for node in part.graph.node} == {"bias", "local"}
    onnx.checker.check_model(part)


def test_row_wrappers_preserve_attention_tensor_order(script):
    surgery = script("surgery")
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["internal_query"], ["internal_state"]),
            helper.make_node(
                "Constant",
                [],
                ["internal_weights"],
                value=numpy_helper.from_array(np.zeros((1, 1, 900, 6, 1, 4), np.float32)),
            ),
        ],
        "pre",
        [helper.make_tensor_value_info("internal_query", TensorProto.FLOAT, [900, 1, 256])],
        [
            helper.make_tensor_value_info("internal_state", TensorProto.FLOAT, [900, 1, 256]),
            helper.make_tensor_value_info("internal_weights", TensorProto.FLOAT, [1, 1, 900, 6, 1, 4]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    wrapped = surgery._wrap(
        model, "pre_0", [("internal_query", True)], [("internal_state", True), ("internal_weights", False)]
    )

    onnx.checker.check_model(wrapped)
    assert [v.name for v in wrapped.graph.output] == ["state", "weights"]
    assert [v.name for v in wrapped.graph.input] == ["query"]


def test_scene_sampling_is_reproducible_without_replacement(script):
    calibration = script("calibration")
    cases = [{"token": str(i)} for i in range(81)]

    first = calibration.selected_cases(cases, 10)
    second = calibration.selected_cases(cases, 10)

    assert first == second
    assert len({c["token"] for c in first}) == 10
    assert first != cases[:10]
    with pytest.raises(ValueError, match="Cannot select"):
        calibration.selected_cases(cases, 82)


def test_geometry_masks_points_behind_camera(script):
    calibration = script("calibration")
    refs = np.full((1, 900, 3), 0.5, np.float32)
    matrix = np.tile(np.eye(4, dtype=np.float32), (1, 6, 1, 1))
    matrix[..., 0, 3] = 800
    matrix[..., 1, 3] = 464
    matrix[..., 2, 3] = 2

    grid, mask = calibration.geometry(refs, matrix, np.array([928, 1600], np.float32))

    np.testing.assert_array_equal(grid, np.zeros_like(grid))
    assert mask.all()
    matrix[..., 2, 3] = 0
    assert not calibration.geometry(refs, matrix, np.array([928, 1600], np.float32))[1].any()


def test_initial_state_checksum_is_checked(script, tmp_path):
    performance = script("performance")
    state = tmp_path / "initial_query.bin"
    state.write_bytes(b"valid")
    metadata = {
        "initial_state": {
            "query": {
                "file": state.name,
                "sha256": performance.sha256(state),
                "shape": [1, 900, 256],
                "dtype": "float32",
            }
        }
    }
    (tmp_path / "partitions.json").write_text(json.dumps(metadata))
    state.write_bytes(b"changed")

    with pytest.raises(ValueError, match="checksum"):
        performance.deployment({}, tmp_path, tmp_path / "result")


def test_performance_sums_repeated_stage_names_per_scene(script):
    performance = script("performance")
    cases = [
        {"timings": [{"name": "backbone/execute", "milliseconds": x} for x in [2, 3]]},
        {"timings": [{"name": "backbone/execute", "milliseconds": 7}]},
    ]

    means = performance.stage_means(cases)

    assert means == {"backbone/execute": 6}


@pytest.mark.parametrize("bad", ["missing", "duplicate", "unknown"])
def test_mpk_arguments_reject_incomplete_or_duplicate_components(script, tmp_path, bad):
    performance = script("performance")
    artifact = tmp_path / "artifact"
    artifact.touch()
    values = [f"{name}={artifact}" for name in performance.COMPONENTS]
    if bad == "missing":
        values.pop()
    elif bad == "duplicate":
        values.append(values[0])
    else:
        values[-1] = f"unknown={artifact}"

    with pytest.raises(ValueError, match="--mpk must name exactly"):
        performance.parse_mpks(values)


@pytest.mark.parametrize("processor", ["MLA", "A65"])
def test_mpk_audit_rejects_host_fallback(script, tmp_path, processor):
    compiler = script("compile")
    manifest = {
        "input_nodes": [{"name": "query", "size": 900 * 256 * 4}],
        "plugins": [
            {"processor": processor, "sequence": 0},
            {"processor": "EV74", "sequence": 1, "output_nodes": [{"size": 900 * 256 * 4}, {"size": 900 * 24 * 4}]},
        ],
    }
    path = tmp_path / "component.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, data in [("component.elf", b"elf"), ("component_mpk.json", json.dumps(manifest).encode())]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))

    if processor == "MLA":
        compiler.audit_mpk(path, "pre_0")
    else:
        with pytest.raises(ValueError, match="without host fallback"):
            compiler.audit_mpk(path, "pre_0")


def test_low_accuracy_int8_profile_is_not_enabled(script):
    compiler = script("compile")

    assert compiler.profile_parameters("w8a16_w16a16") == {"backbone": "w8a16", "decoder": "w16a16"}
    with pytest.raises(ValueError, match="Unknown build profile"):
        compiler.profile_parameters("w8a8_w16a16")


def test_box_conversion_restores_gravity_center_and_old_yaw(script):
    pytest.importorskip("nuscenes")
    accuracy = script("accuracy")
    identity = {"rotation": [1, 0, 0, 0], "translation": [0, 0, 0]}
    case = {"token": "sample", "lidar": {"calibration": identity, "pose": identity}}
    detection = {"box": [1, 2, 0, 2, 4, 2, 0, 0, 0], "score": 0.8, "label": 0}

    box = accuracy.global_boxes(case, [detection])[0]

    np.testing.assert_allclose(box["translation"], [1, 2, 1])
    np.testing.assert_allclose(box["rotation"], [np.sqrt(0.5), 0, 0, -np.sqrt(0.5)])
    assert box["attribute_name"] == "vehicle.parked"
    assert box["size"] == [2, 4, 2]


def test_worker_control_messages_ignore_runtime_console_lines(script):
    from io import StringIO
    from types import SimpleNamespace

    accuracy = script("accuracy")
    process = SimpleNamespace(stdout=iter(["WARN: runtime log\n", '{"event":"completed","token":"sample"}\n']))
    log = StringIO()

    notice = accuracy.worker_message(process, log)

    assert notice == {"event": "completed", "token": "sample"}
    assert "runtime log" in log.getvalue()


def test_run_rejects_a_package_changed_after_compilation(script, tmp_path):
    runner = script("run")
    package = tmp_path / "model.tar.gz"
    package.write_bytes(b"changed")
    (tmp_path / "compile-outputs.json").write_text(
        json.dumps({"outputs": [{"component_id": "camera_backbone", "mpk_path": package.name, "mpk_sha256": "0" * 64}]})
    )

    with pytest.raises(ValueError, match="checksum mismatch"):
        runner.command("performance", tmp_path, tmp_path / "runner", tmp_path / "data", tmp_path / "output", [])


def test_official_scorer_excludes_unselected_samples(script, tmp_path):
    import importlib.util
    from pathlib import Path

    pytest.importorskip("nuscenes")
    accuracy = script("accuracy")
    specification = importlib.util.spec_from_file_location("fixture", Path(__file__).with_name("scorer_fixture.py"))
    fixture = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(fixture)
    dataset, predictions = fixture.write_fixture(tmp_path)

    full = accuracy.evaluate(dataset, predictions, tmp_path / "all", {"sample0", "sample1"})
    selected = accuracy.evaluate(dataset, predictions, tmp_path / "selected", {"sample0"})

    assert selected["mean_ap"] == pytest.approx(0.1)
    assert full["mean_ap"] < selected["mean_ap"]
