"""Measure the native Neat pipeline and save Core/model reports plus per-stage timings.

The workload starts at resident normalized six-camera tensors and ends at decoded
boxes. JPEG decode, preprocessing, fixture I/O, rendering and transport are excluded.
It measures serial scene inference, not a fully overlapped visualization application.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from calibration import FEATURE_HW, prepare_scene, scene_manifest, write_fixture

COMPONENTS = ["camera_backbone", *[n for i in range(6) for n in (f"pre_{i}", f"post_{i}")]]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_mpks(values: list[str]) -> dict[str, Path]:
    pairs = [value.split("=", 1) for value in values if "=" in value]
    mpks = dict(pairs)
    if len(pairs) != len(values) or len(mpks) != len(values) or set(mpks) != set(COMPONENTS):
        raise ValueError(f"--mpk must name exactly {', '.join(COMPONENTS)} as component=path")
    paths = {name: Path(mpks[name]).resolve() for name in COMPONENTS}
    if any(not p.is_file() for p in paths.values()):
        raise ValueError("Every --mpk must name an existing archive")
    return paths


def deployment(mpks: dict[str, Path], resources: Path, output: Path) -> Path:
    parts = json.loads((resources / "partitions.json").read_text())
    if (resources / "INCOMPLETE").exists():
        raise ValueError("The compiled build is marked INCOMPLETE")
    for spec in parts["initial_state"].values():
        if sha256(resources / spec["file"]) != spec["sha256"]:
            raise ValueError("Initial decoder state checksum mismatch")
    record = {
        "schema_version": 1,
        "cameras": 6,
        "layers": 6,
        "queries": 900,
        "channels": 256,
        "layout": "NHWC",
        "dtype": "float32",
        "image_hw": [928, 1600],
        "feature_hw": FEATURE_HW,
        "models": {name: {"package": str(path), "sha256": sha256(path)} for name, path in mpks.items()},
        "initial_state": {
            name: {**spec, "file": str((resources / spec["file"]).resolve())}
            for name, spec in parts["initial_state"].items()
        },
        "decode": {
            "top_k": 300,
            "score_threshold": 0,
            "bottom_center": True,
            "post_center_range": [-61.2, -61.2, -10, 61.2, 61.2, 10],
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    path = (output / "deployment.json").resolve()
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def validate_runner(path: Path) -> None:
    with path.open("rb") as stream:
        header = stream.read(20)
    if header[:4] != b"\x7fELF" or int.from_bytes(header[18:20], "little") != 183:
        raise ValueError("--runner must be the ARM64 detr3d_replay application")


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def stage_means(cases: list[dict]) -> dict[str, float]:
    totals = defaultdict(float)
    for case in cases:
        for timing in case["timings"]:
            totals[timing["name"]] += timing["milliseconds"]
    return {name: value / len(cases) for name, value in totals.items()}


def measure(runner: Path, config: Path, fixture: Path, output: Path, frames: int, duration_ms: int):
    import pyneat

    monitor = pyneat.TelemetryMonitor()
    telemetry = None
    native_report = output / "pipeline-timings.json"
    command = [
        str(runner),
        "--deployment",
        str(config),
        "--inputs",
        str(fixture),
        "--output",
        str(native_report),
        "--iterations",
        str(frames),
        "--min-duration-ms",
        str(duration_ms),
        "--measurement-handshake",
    ]
    with (output / "device.log").open("w") as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            for line in process.stdout:
                if not line.startswith("{"):
                    log.write(line)
                    continue
                event = json.loads(line)
                if event.get("event") == "measurement_started":
                    monitor.start()
                    process.stdin.write("go\n")
                    process.stdin.flush()
                elif event.get("event") == "measurement_finished":
                    telemetry = monitor.stop()
            if process.wait() != 0:
                raise RuntimeError(f"Native Neat replay failed; see {output / 'device.log'}")
        finally:
            if monitor.running():
                monitor.stop()
            stop_process(process)
            process.stdin.close()
            process.stdout.close()
    if telemetry is None:
        raise RuntimeError("The native measurement did not complete its telemetry window")
    raw = json.loads(native_report.read_text())
    if not raw.get("execution_completed") or len(raw["cases"]) != raw["samples"]:
        raise ValueError("Incomplete native timing report")
    latency = np.array([v["wall_ms"] for v in raw["cases"]])
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = float(latency.mean())
    benchmark.latency_p50_ms, benchmark.latency_p95_ms, benchmark.latency_p99_ms = map(
        float, np.percentile(latency, [50, 95, 99])
    )
    benchmark.fps = raw["samples"] / (raw["duration_ms"] / 1000)
    benchmark.throughput_duration_ms = raw["duration_ms"]
    benchmark.throughput_samples = raw["samples"]
    (output / "stage-means.json").write_text(json.dumps(stage_means(raw["cases"]), indent=2) + "\n")
    return benchmark, telemetry


def mla_stats(model):
    import pyneat

    options = pyneat.BenchmarkOptions()
    # Only the component's isolated MLA statistics are used. Pipeline latency
    # and throughput came from the native measured window above.
    options.num_samples = 1
    options.min_duration_ms = 0
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    report = model.benchmark(options)
    layers, stages = report.mla_layer_stats, report.mla_stage_stats
    return (
        {
            "status": layers.status,
            "layers": [
                {"stage_index": v.stage_index, "name": v.name, "latency_us": v.latency_us} for v in layers.layers
            ],
        },
        {
            "status": stages.status,
            "stages": [{"stage_index": v.stage_index, "latency_us": v.latency_us} for v in stages.stages],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True)
    parser.add_argument(
        "--resources", type=Path, required=True, help="compiled directory with partitions.json and state"
    )
    parser.add_argument("--dataset", required=True, help="nuscenes-mini-val=<directory or camera manifest>")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--min-duration-ms", type=int, default=60000)
    args = parser.parse_args()
    import model_report
    import pyneat

    if args.frames < 1 or args.min_duration_ms < 0:
        parser.error("--frames must be positive and --min-duration-ms nonnegative")
    mpks = parse_mpks(args.mpk)
    runner = args.runner.resolve()
    validate_runner(runner)
    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != "nuscenes-mini-val":
        parser.error("This local recipe uses nuscenes-mini-val")
    manifest = scene_manifest(Path(directory))
    case = random.Random(0).choice(manifest["cases"])
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config = deployment(mpks, args.resources.resolve(), args.output)
    fixture = args.output / "fixture.json"
    fixture.write_text(json.dumps(write_fixture(args.output / "fixture", case["token"], prepare_scene(case))))
    try:
        benchmark, telemetry = measure(runner, config, fixture, args.output, args.frames, args.min_duration_ms)
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.enable = pyneat.AutoFlag.Off
        options.processcvu.pre_run_target = "EV74"
        options.processcvu.post_run_target = "EV74"
        # Match the native application's bounded model routes. The default
        # component benchmark allocates eleven large feature carriers and exhausts CMA.
        options.advanced_execution.internal_queue_depth = 1
        models = {name: pyneat.Model(str(path), options) for name, path in mpks.items()}
        layers, stages = {}, {}
        for name, model in models.items():
            layers[name], stages[name] = mla_stats(model)
        report = model_report.from_performance(
            benchmark,
            models,
            telemetry=telemetry,
            mla_layer_stats=layers,
            mla_stage_stats=stages,
            workload=f"{dataset_id} scene {case['token']}; resident six 928x1600 BGR-normalized padded tensors, "
            "13 Neat components, 24 A65 GridSample calls, geometry, reduction and top-300 box decode; "
            "serial scenes; excludes JPEG/preprocessing, fixture I/O and visualization",
        )
        report.save(args.output)
        (args.output / "provenance.json").write_text(
            json.dumps(
                {
                    "runner_sha256": sha256(runner),
                    "components": {k: sha256(v) for k, v in mpks.items()},
                    "core_required": "0.6.2",
                    "source_sha256": json.loads((args.resources / "partitions.json").read_text())["source_sha256"],
                    "input_tensors": {
                        name: sha256(Path(spec["file"]))
                        for name, spec in json.loads(fixture.read_text()).items()
                        if isinstance(spec, dict) and "file" in spec
                    },
                    "token": case["token"],
                },
                indent=2,
            )
            + "\n"
        )
        print(json.dumps({"throughput_fps": benchmark.fps, "latency_avg_ms": benchmark.latency_ms}))
    finally:
        for path in (args.output / "fixture").glob("*.bin"):
            path.unlink()


if __name__ == "__main__":
    main()
