#!/usr/bin/env python3
"""SlowFast R50 4x16 runtime for the compiled Modalix MPK.

One model pipeline stays open. ``--video`` classifies that clip. Without it,
the first 100 videos in ``data/kinetics400_val`` are pushed through that same
pipeline. Each clip is decoded by neatdecoder. EV74 resizes the NV12 frames
and converts them to RGB across 8 decoder pipelines. Decoding stops once
the center window is in hand. Crop, normalize, and the MLA then run on
those frames.
The summary reports wall time and the MLA element's own execution time.

On x86, or wherever pyneat is not installed, the same clips run through the
source PyTorch model (``model.SlowFastR50`` with the official
checkpoint) on CUDA if available, else CPU. Clips are sampled and
preprocessed by ``data.sample_video``, the calibration path.
Results print in the same format. ``--backend`` overrides the choice.

    source "$HOME/pyneat/bin/activate"
    python3 slowfast_run.py
    python3 slowfast_run.py --video data/kinetics400_val/--GF746y6UM_000496_000506.mp4
"""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import queue
import select
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

try:
    import pyneat
except ImportError:
    pyneat = None


FAST_FRAMES = 32
SAMPLING_RATE = 2
CROP = 224
SHORT_SIDE = 256
NUM_CLASSES = 400
MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
STD = np.array([0.225, 0.225, 0.225], dtype=np.float32)
FRAME_BYTES = CROP * CROP * 3 * 4
PIPELINE_DEPTH = 4
DECODE_WORKERS = 8
DECODE_AHEAD = DECODE_WORKERS
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_MODEL = "compiled_slowfast/quantized_slowfast_w8a16_mpk.tar.gz"
DEFAULT_LABELS = "kinetics400_labels.txt"
DEFAULT_VIDEOS = "data/kinetics400_val"
DEFAULT_CLIP_COUNT = 100
EXAMPLE_VIDEO = "data/kinetics400_val/--GF746y6UM_000496_000506.mp4"
SCRIPT_DIR = Path(__file__).resolve().parent


def usage() -> str:
    return (
        "Usage: slowfast_run.py [--video CLIP] [options]\n"
        "  --video PATH        One clip. Example:\n"
        f"                      {EXAMPLE_VIDEO}\n"
        "                      Without --video, the first "
        f"{DEFAULT_CLIP_COUNT} files in\n"
        f"                      {DEFAULT_VIDEOS} are run through one pipeline.\n"
        f"  --model PATH        MPK archive (default: {DEFAULT_MODEL})\n"
        f"  --labels PATH       One Kinetics-400 name per line (default: {DEFAULT_LABELS})\n"
        "  --topk N            Predictions to print (default: 5)\n"
        "  --timeout-ms N      Per-clip wait (default: 180000)\n"
        "  --backend NAME      auto, neat (MPK on Modalix), or torch (source model).\n"
        "                      auto picks torch on x86 or without pyneat (default: auto)\n"
    )


def find_repo_root(start: Path) -> Path | None:
    for directory in [start, *start.parents]:
        if (directory / DEFAULT_MODEL).is_file():
            return directory
    return None


def resolve_repo_path(path: Path) -> Path:
    if path.is_absolute() or path.is_file():
        return path
    root = find_repo_root(Path.cwd()) or find_repo_root(SCRIPT_DIR)
    for base in (root, SCRIPT_DIR):
        if base is not None and (base / path).exists():
            return base / path
    return path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--video", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--timeout-ms", type=int, default=180000)
    parser.add_argument("--backend", choices=("auto", "neat", "torch"), default="auto")
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args(argv)
    if args.help:
        print(usage(), end="")
        raise SystemExit(0)
    if args.topk <= 0 or args.timeout_ms <= 0:
        raise SystemExit("--topk and --timeout-ms must be positive")
    args.video = Path(args.video) if args.video else None
    args.model = resolve_repo_path(Path(args.model))
    args.labels = resolve_repo_path(Path(args.labels))
    return args


def load_labels(path: Path) -> list[str]:
    if not path.is_file():
        return []
    labels = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if "," in line:
            line = line.split(",", 1)[1].strip()
        labels.append(line.strip('"'))
    if len(labels) != NUM_CLASSES:
        raise SystemExit(f"{path} has {len(labels)} labels, expected {NUM_CLASSES}")
    return labels


def list_videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise SystemExit(f"Video directory not found: {folder}")
    videos = sorted(path for path in folder.iterdir() if path.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"No videos in {folder}")
    return videos


def video_info(path: Path) -> tuple[int, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Failed to open video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"Video has no frame size: {path}")
    if width % 2 or height % 2:
        raise ValueError(f"{path.name} is {width}x{height}; NV12 decode needs even dimensions")
    return width, height, max(count, 0)


def scaled_size(width: int, height: int) -> tuple[int, int]:
    """Short side 256. NV12 chroma needs an even resize, so an odd edge loses one pixel."""
    scale = SHORT_SIDE / min(width, height)
    scaled_width = int(round(width * scale))
    scaled_height = int(round(height * scale))
    if scaled_width % 2:
        scaled_width -= 1
    if scaled_height % 2:
        scaled_height -= 1
    if scaled_width < CROP or scaled_height < CROP:
        raise ValueError(f"Scaled frame is {scaled_width}x{scaled_height}, smaller than {CROP}")
    return scaled_width, scaled_height


def clip_from_window(window: list[np.ndarray]) -> np.ndarray:
    span = FAST_FRAMES * SAMPLING_RATE
    if len(window) < span:
        tiled: list[np.ndarray] = []
        while len(tiled) < span:
            tiled.extend(window)
        window = tiled[:span]
    chosen = [center_crop_normalize(window[index * SAMPLING_RATE]) for index in range(FAST_FRAMES)]
    return np.ascontiguousarray(np.stack(chosen, axis=0))


def keep_first_pipeline_log() -> None:
    """The runtime prints every GStreamer launch string. Keep the first one."""
    read_fd, write_fd = os.pipe()
    saved = os.dup(2)
    os.dup2(write_fd, 2)
    os.close(write_fd)

    def forward() -> None:
        shown = False
        skip_launch = False
        pending = b""
        while True:
            chunk = os.read(read_fd, 65536)
            if not chunk:
                if pending:
                    os.write(saved, pending)
                break
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                text = line + b"\n"
                if text.startswith(b"Pipeline:"):
                    if shown:
                        skip_launch = True
                        continue
                    shown = True
                    os.write(saved, text)
                    continue
                if skip_launch:
                    skip_launch = False
                    continue
                os.write(saved, text)

    threading.Thread(target=forward, name="slowfast-log", daemon=True).start()


def decode_clip(path: Path, publish, prepare_stats: list[float]) -> None:
    """Decode with neatdecoder and stop once the center window is available."""
    width, height, reported = video_info(path)
    scaled_width, scaled_height = scaled_size(width, height)
    span = FAST_FRAMES * SAMPLING_RATE
    start = (reported - span) // 2 if reported >= span else None

    parse = pyneat.H264ParseOptions()
    parse.enforce_caps = True
    parse.alignment = pyneat.H264ParseAlignment.AU
    parse.stream_format = pyneat.H264ParseStreamFormat.ByteStream
    decode = pyneat.SimaDecodeOptions()
    decode.type = pyneat.SimaDecodeType.H264
    decode.out_format = pyneat.Format.NV12
    decode.next_element = "CVU"
    decode.dec_width = width
    decode.dec_height = height
    resize = pyneat.ResizeOptions()
    resize.width = scaled_width
    resize.height = scaled_height
    resize.interpolation = pyneat.ResizeInterpolation.Bilinear
    resize.fit = pyneat.ResizeFit.Stretch
    resize.max_input_width = width
    resize.max_input_height = height
    color = pyneat.ColorConvertOptions()
    color.output_format = pyneat.ImageFormat.RGB

    options = pyneat.GraphOptions()
    options.verbose = pyneat.VerboseOptions.quiet()
    nodes = [
        pyneat.nodes.file_input(str(path)),
        pyneat.nodes.video_track_select(0),
        pyneat.nodes.h264_parse(parse),
        pyneat.nodes.sima_decode(decode),
        pyneat.nodes.caps_raw("NV12", width, height),
        pyneat.nodes.resize(resize),
        pyneat.nodes.color_convert(color),
        pyneat.nodes.output("frames", pyneat.OutputOptions.every_frame(32)),
    ]
    session = pyneat.Graph("slowfast-decode", options)
    for left, right in zip(nodes, nodes[1:]):
        session.connect(left, right)
    runner = session.build_source()
    window: list[np.ndarray] = []
    seen = 0
    try:
        while start is None or seen < start + span:
            sample = runner.pull("frames", 20000)
            if sample is None:
                break
            if start is None or start <= seen < start + span:
                tensors = list(sample.tensors)
                if not tensors:
                    raise RuntimeError(f"Decoded sample from {path.name} has no image")
                window.append(np.array(tensors[0].cpu().to_numpy(), copy=True))
            seen += 1
        if not window:
            detail = runner.last_error()
            raise RuntimeError(
                f"Hardware decode produced no frames for {path.name}" + (f": {detail}" if detail else "")
            )
        started = time.perf_counter()
        clip = clip_from_window(window)
        prepare_stats.append(time.perf_counter() - started)
        publish(clip)
    finally:
        runner.close()


def center_crop_normalize(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape[0] < CROP or rgb.shape[1] < CROP:
        raise ValueError(f"Scaled frame is {rgb.shape[:2]}, smaller than {CROP}")
    y = (rgb.shape[0] - CROP) // 2
    x = (rgb.shape[1] - CROP) // 2
    crop = rgb[y:y + CROP, x:x + CROP]
    image = crop.astype(np.float32) / 255.0
    return (image - MEAN) / STD


def read_clip(path: Path) -> np.ndarray:
    holder: dict[str, np.ndarray] = {}

    def publish(clip: np.ndarray) -> None:
        holder["clip"] = clip

    decode_clip(path, publish, [])
    if "clip" not in holder:
        raise RuntimeError(f"Hardware decode produced no clip for {path.name}")
    return holder["clip"]


def build_runner(model: pyneat.Model) -> pyneat.Run:
    route = model.graph()
    options = pyneat.InputOptions()
    options.payload_type = pyneat.PayloadType.Tensor
    options.format = pyneat.FormatTag.FP32
    options.width = CROP
    options.height = CROP
    options.depth = 3
    session = pyneat.Graph("slowfast")
    for name in route.inputs():
        session.connect(pyneat.nodes.input(name, options), route)
    session.connect(route, pyneat.nodes.output("logits"))
    return session.build()


def frame_samples(clip: pyneat.Tensor, names: list[str], frame_id: int) -> list[tuple[str, pyneat.Sample]]:
    """Views of ``clip``. ``clip`` must stay alive until the clip is pulled."""
    clip.shape = [1, CROP, CROP, 3]
    clip.layout = pyneat.TensorLayout.HWC
    clip.axis_semantics = [
        pyneat.TensorAxisSemantic.N,
        pyneat.TensorAxisSemantic.H,
        pyneat.TensorAxisSemantic.W,
        pyneat.TensorAxisSemantic.C,
    ]
    samples = []
    for name in names:
        if not name.startswith("frame_") or len(name) != 8:
            raise RuntimeError(f"Unexpected model input name: {name}")
        index = int(name[6:])
        if index < 0 or index >= FAST_FRAMES:
            raise RuntimeError(f"Frame index out of range: {name}")
        clip.byte_offset = index * FRAME_BYTES
        sample = pyneat.make_tensor_sample(name, clip)
        sample.frame_id = frame_id
        sample.pts_ns = 0
        sample.port_name = name
        samples.append((name, sample))
    return samples


def push_clip(runner: pyneat.Run, names: list[str], holder: pyneat.Tensor, frame_id: int) -> None:
    for name, sample in frame_samples(holder, names, frame_id):
        if not runner.push(name, [sample]):
            detail = runner.last_error()
            raise RuntimeError(f"Push failed for {name}" + (f": {detail}" if detail else ""))


def logits_from(sample: pyneat.Sample) -> np.ndarray:
    tensors = list(sample.tensors)
    if not tensors and sample.tensor is not None:
        tensors = [sample.tensor]
    if not tensors and sample.fields:
        return logits_from(sample.fields[0])
    if not tensors:
        raise RuntimeError("Inference sample has no tensor")
    values = np.asarray(tensors[0].cpu().to_numpy(), dtype=np.float32).reshape(-1)
    if values.size != NUM_CLASSES:
        raise RuntimeError(f"Logits have {values.size} values, shape {tensors[0].shape}; expected 400")
    return values


def topk_rows(logits: np.ndarray, labels: list[str], k: int) -> list[str]:
    shifted = logits.astype(np.float64)
    shifted -= shifted.max()
    probs = np.exp(shifted)
    probs /= probs.sum()
    order = np.argsort(-probs)[:k]
    rows = []
    for index in order:
        name = labels[int(index)] if labels else f"class {int(index)}"
        rows.append(f"{name} {probs[int(index)]:.3f}")
    return rows


def stage_name(element_name: str) -> str:
    if element_name.startswith("MLA"):
        return "MLA"
    if element_name.startswith("post_cast"):
        return "output cast"
    if element_name.startswith("cast"):
        return "input cast"
    return element_name


def stage_rows(report: pyneat.MeasureReport) -> list[tuple[str, float, int]]:
    rows = []
    for node in list(report.node_metrics):
        for element in list(node.elements):
            if element.name.startswith("queue"):
                continue
            latency = element.latency
            if latency.samples == 0 or latency.avg_ms <= 0:
                continue
            rows.append((stage_name(element.name), float(latency.avg_ms), int(latency.samples)))
    rows.sort(key=lambda row: (row[0] != "MLA", -row[1]))
    return rows


def print_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    bold = sys.stdout.isatty()
    widths = [len(cell) for cell in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def rule(left: str, middle: str, right: str) -> str:
        return left + middle.join("─" * (width + 2) for width in widths) + right

    def render(row: tuple[str, ...], emphasize: bool) -> str:
        cells = [row[0].ljust(widths[0])]
        cells.extend(cell.rjust(widths[index]) for index, cell in enumerate(row[1:], start=1))
        line = "│ " + " │ ".join(cells) + " │"
        if emphasize and bold:
            return f"\033[1m{line}\033[0m"
        return line

    print(rule("┌", "┬", "┐"))
    print(render(headers, False))
    print(rule("├", "┼", "┤"))
    for row in rows:
        print(render(row, row[0] == "MLA"))
    print(rule("└", "┴", "┘"))


def print_summary(clips: int, wall_s: float, report: pyneat.MeasureReport) -> None:
    stages = stage_rows(report)
    mla = next((row for row in stages if row[0] == "MLA"), None)
    table: list[tuple[str, str, str]] = []
    if mla is not None:
        _name, avg_ms, samples = mla
        rate = 1000.0 / avg_ms
        print()
        unit = "clip" if samples == 1 else "clips"
        print(f"MLA   {avg_ms:.2f} ms/clip    {rate:.2f} clips/s    {samples} {unit}")
        print()
    for name, avg_ms, _samples in stages:
        table.append((name, f"{avg_ms:.2f}", f"{1000.0 / avg_ms:.2f}"))
    if clips and wall_s > 0:
        table.append(("wall", f"{wall_s * 1000.0 / clips:.2f}", f"{clips / wall_s:.2f}"))
    if table:
        print_table(("Stage", "ms/clip", "clips/s"), table)
    elif mla is None:
        print("MLA: no MLA element timing in the measurement")
    if clips:
        unit = "clip" if clips == 1 else "clips"
        print(f"{clips} {unit} in {wall_s:.1f} s. Wall time includes decode and preprocess.")


def benchmark_inputs(clip: np.ndarray) -> tuple[pyneat.Tensor, list[pyneat.Tensor]]:
    """32 views of one EV74 allocation, in ``frame_00`` .. ``frame_31`` order.

    Separate allocations exceed GStreamer's memory-slot limit. The returned
    holder must stay alive while the views are used.
    """
    expected = (FAST_FRAMES, CROP, CROP, 3)
    if tuple(clip.shape) != expected:
        raise RuntimeError(f"Clip shape is {clip.shape}, expected {expected}")
    holder = pyneat.Tensor.from_numpy(clip, copy=True, memory=pyneat.TensorMemory.EV74)
    holder.shape = [1, CROP, CROP, 3]
    holder.layout = pyneat.TensorLayout.HWC
    holder.axis_semantics = [
        pyneat.TensorAxisSemantic.N,
        pyneat.TensorAxisSemantic.H,
        pyneat.TensorAxisSemantic.W,
        pyneat.TensorAxisSemantic.C,
    ]
    views = []
    for index in range(FAST_FRAMES):
        holder.byte_offset = index * FRAME_BYTES
        sample = pyneat.make_tensor_sample(f"frame_{index:02d}", holder)
        tensors = list(sample.tensors)
        if not tensors:
            raise RuntimeError(f"No tensor view for frame {index}")
        views.append(tensors[0])
    return holder, views


def mla_latency_ms(report: pyneat.BenchmarkReport) -> float | None:
    """Uninterrupted MLA stage time. This model compiles to one MLA stage."""
    stats = report.mla_stage_stats
    stages = list(stats.stages)
    if stats.status != "ok" or not stages:
        return None
    return sum(stage.latency_us for stage in stages) / 1000.0


def _relay_benchmark_output(saved_fd: int, read_fd: int, done: threading.Event) -> None:
    """Copy the benchmark's own print-out back to the terminal."""
    pending = b""
    while True:
        readable, _, _ = select.select([read_fd], [], [], 0.2)
        if not readable:
            if done.is_set():
                break
            continue
        chunk = os.read(read_fd, 65536)
        if not chunk:
            break
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            text = line.decode("utf-8", "replace")
            if "MLA_0/" in text or "_unpack_bytes_" in text:
                continue
            os.write(saved_fd, line + b"\n")
    if pending:
        os.write(saved_fd, pending)


def layer_group(name: str) -> str:
    """Collapse compiler layer names such as ``conv2d_add_relu_12`` into one bucket."""
    short = name.split("/")[-1]
    if "unpack_bytes" in short:
        return "unpack"
    if "dq_quant" in short:
        return "dequant"
    if "dq_scale" in short:
        return "scale"
    if short.startswith("tuple_concat"):
        return "concat"
    if short.startswith("max_pool"):
        return "max pool"
    if short.startswith("avg_pool"):
        return "avg pool"
    if short.startswith("conv2d"):
        return "conv"
    if short.startswith("add"):
        return "add"
    parts = [part for part in short.split("_") if not part.isdigit()]
    return " ".join(parts[:3]) or short


def grouped_layer_rows(report: pyneat.BenchmarkReport) -> list[tuple[str, int, float, float]] | None:
    """Operator groups: name, layer count, total ms, average ms."""
    stats = report.mla_layer_stats
    layers = list(stats.layers)
    if stats.status != "ok" or not layers:
        return None
    grouped: dict[str, list[float]] = {}
    for layer in layers:
        grouped.setdefault(layer_group(layer.name), []).append(layer.latency_us / 1000.0)
    rows = []
    for name, samples in grouped.items():
        total = sum(samples)
        rows.append((name, len(samples), total, total / len(samples)))
    rows.sort(key=lambda row: row[2], reverse=True)
    return rows


def print_layer_latencies(report: pyneat.BenchmarkReport) -> None:
    """Print MLA time grouped by operator, not one row per compiled layer."""
    rows = grouped_layer_rows(report)
    if rows is None:
        print(f"MLA layer stats: {report.mla_layer_stats.status}", flush=True)
        return
    layer_count = sum(count for _name, count, _total, _average in rows)
    print(flush=True)
    print(f"MLA layers grouped: {layer_count} layers, {len(rows)} groups", flush=True)
    print_table(
        ("Group", "layers", "total ms", "avg ms"),
        [
            (name, str(count), f"{total:.2f}", f"{average:.3f}")
            for name, count, total, average in rows
        ],
    )
    grand = sum(total for _name, _count, total, _average in rows)
    print(f"Grouped layer total: {grand:.2f} ms. Each layer is timed on its own.", flush=True)


def write_grouped_report(path: Path, report: pyneat.BenchmarkReport) -> None:
    """The default benchmark file is the grouped table, not every compiled layer."""
    rows = grouped_layer_rows(report)
    lines = [
        f"latency_ms: {report.latency_ms:.6f}",
        f"fps: {report.fps:.6f}",
        f"mla_stage_status: {report.mla_stage_stats.status!r}",
        f"mla_layer_status: {report.mla_layer_stats.status!r}",
    ]
    mla_ms = mla_latency_ms(report)
    if mla_ms is not None:
        lines.append(f"mla_ms: {mla_ms:.6f}")
    if rows is None:
        path.write_text("\n".join(lines) + "\n")
        return
    lines.append("groups:")
    for name, count, total, average in rows:
        lines.append(f"  - name: {name}")
        lines.append(f"    layers: {count}")
        lines.append(f"    total_ms: {total:.6f}")
        lines.append(f"    avg_ms: {average:.6f}")
    lines.append(f"grouped_total_ms: {sum(total for _name, _count, total, _average in rows):.6f}")
    path.write_text("\n".join(lines) + "\n")


def benchmark_model(model: pyneat.Model, clip: np.ndarray, samples: int, report_path: Path) -> pyneat.BenchmarkReport:
    """Replay one real clip ``samples`` times, then measure each MLA layer.

    Layer timing runs the compiled stage on its own after the pipeline has
    stopped, so the model runner must already be closed.
    """
    options = pyneat.BenchmarkOptions()
    options.num_samples = samples
    options.min_duration_ms = 0
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    holder, views = benchmark_inputs(clip)
    options.inputs = views
    unit = "sample" if samples == 1 else "samples"
    print(
        f"Benchmark: {samples} {unit} of one preprocessed clip, then MLA layers. "
        "Latency and throughput are separate passes, so the model loads twice.",
        flush=True,
    )

    saved_fd = os.dup(1)
    saved_err = os.dup(2)
    read_fd, write_fd = os.pipe()
    os.dup2(write_fd, 1)
    os.dup2(write_fd, 2)
    os.close(write_fd)
    done = threading.Event()
    relay = threading.Thread(
        target=_relay_benchmark_output,
        args=(saved_fd, read_fd, done),
        daemon=True,
    )
    relay.start()
    report = None
    try:
        try:
            report = model.benchmark(options)
            ctypes.CDLL(None).fflush(None)
        finally:
            os.dup2(saved_fd, 1)
            os.dup2(saved_err, 2)
            done.set()
            relay.join()
            os.close(read_fd)
            os.close(saved_fd)
            os.close(saved_err)
    except pyneat.NeatError as error:
        print(error, flush=True)
        raise
    del holder

    if report is None:
        raise RuntimeError("Benchmark returned no report")
    mla_ms = mla_latency_ms(report)
    if mla_ms is None:
        print(f"MLA stage stats: {report.mla_stage_stats.status}", flush=True)
    else:
        print(f"Latency: {report.latency_ms:.2f} ms  MLA: {mla_ms:.2f} ms", flush=True)
    report.save(str(report_path.with_name("slowfast_benchmark_layers.yaml")))
    write_grouped_report(report_path, report)
    print(f"Grouped benchmark written to: {report_path}", flush=True)
    print_layer_latencies(report)
    return report


def run_pipeline(runner: pyneat.Run, names: list[str], videos: list[Path], labels: list[str], topk: int, timeout_ms: int) -> np.ndarray:
    warmup_clip = read_clip(videos[0])
    warmup_holder = pyneat.Tensor.from_numpy(warmup_clip, copy=True, memory=pyneat.TensorMemory.EV74)
    started = time.perf_counter()
    push_clip(runner, names, warmup_holder, 0)
    warmup_out = runner.pull("logits", timeout_ms)
    if warmup_out is None:
        raise SystemExit(runner.last_error() or "Warmup inference timed out")
    warmup_ms = (time.perf_counter() - started) * 1000.0
    del warmup_holder
    print(f"Warmup {videos[0].name}: {warmup_ms:.1f} ms (not included in the pipeline times)", flush=True)
    print(
        f"Decode: {DECODE_WORKERS} neatdecoder pipelines. Resize and NV12 to RGB: EV74. Model: MLA.",
        flush=True,
    )

    options = pyneat.MeasureOptions()
    options.warmup_ms = 0
    options.duration_ms = 3_600_000
    options.timeout_ms = timeout_ms
    options.title = "slowfast pipeline"
    scope = runner.start_measurement(options)

    pending: queue.Queue = queue.Queue(maxsize=PIPELINE_DEPTH)
    failures: list[BaseException] = []
    results: list[tuple[str, list[str]]] = []
    finished = object()
    decoded: dict[int, tuple[str, np.ndarray]] = {}
    prepare_stats: list[float] = []
    post_stats: list[float] = []
    state = threading.Condition()
    next_assign = 1
    next_push = 1
    total = len(videos)
    aborted = False

    def fail(exc: BaseException) -> None:
        nonlocal aborted
        with state:
            failures.append(exc)
            aborted = True
            state.notify_all()

    def enqueue(item: object) -> bool:
        while True:
            try:
                pending.put(item, timeout=0.2)
                return True
            except queue.Full:
                with state:
                    if aborted:
                        return False

    def decode_worker() -> None:
        nonlocal next_assign
        while True:
            with state:
                while not aborted and next_assign <= total and next_assign >= next_push + DECODE_AHEAD:
                    state.wait()
                if aborted or next_assign > total:
                    return
                frame_id = next_assign
                path = videos[frame_id - 1]
                next_assign += 1
            def publish(clip: np.ndarray) -> None:
                with state:
                    decoded[frame_id] = (path.name, clip)
                    state.notify_all()

            try:
                decode_clip(path, publish, prepare_stats)
            except BaseException as exc:
                fail(exc)
                return

    def produce() -> None:
        nonlocal next_push
        try:
            for frame_id in range(1, total + 1):
                with state:
                    while frame_id not in decoded and not aborted:
                        state.wait()
                    if frame_id not in decoded:
                        return
                    name, clip = decoded.pop(frame_id)
                    next_push = frame_id + 1
                    state.notify_all()
                holder = pyneat.Tensor.from_numpy(clip, copy=True, memory=pyneat.TensorMemory.EV74)
                del clip
                push_clip(runner, names, holder, frame_id)
                if not enqueue((name, holder)):
                    return
        except BaseException as exc:
            fail(exc)
        finally:
            enqueue(finished)

    def consume() -> None:
        file_index = 0
        try:
            while True:
                item = pending.get()
                if item is finished:
                    return
                name, holder = item
                sample = runner.pull("logits", timeout_ms)
                del holder
                if sample is None:
                    raise RuntimeError(runner.last_error() or f"Inference timed out for {name}")
                post_started = time.perf_counter()
                rows = topk_rows(logits_from(sample), labels, topk)
                post_stats.append(time.perf_counter() - post_started)
                results.append((name, rows))
                file_index += 1
                print_results(file_index, name, rows)
        except BaseException as exc:
            fail(exc)

    wall_start = time.perf_counter()
    workers = [
        threading.Thread(target=decode_worker, name=f"slowfast-decode-{index}")
        for index in range(DECODE_WORKERS)
    ]
    producer = threading.Thread(target=produce, name="slowfast-push")
    consumer = threading.Thread(target=consume, name="slowfast-pull")
    for worker in workers:
        worker.start()
    producer.start()
    consumer.start()
    producer.join()
    consumer.join()
    with state:
        aborted = True
        state.notify_all()
    for worker in workers:
        worker.join()
    wall_s = time.perf_counter() - wall_start
    report = scope.stop()
    if failures:
        raise SystemExit(failures[0])

    print_summary(len(results), wall_s, report)
    if prepare_stats:
        prepare_ms = 1000.0 * sum(prepare_stats) / len(prepare_stats)
        print(f"Host prepare (center crop, normalize): {prepare_ms:.2f} ms/clip")
    if post_stats:
        post_ms = 1000.0 * sum(post_stats) / len(post_stats)
        print(f"Host post (softmax, top-5): {post_ms:.2f} ms/clip")
    return warmup_clip


def use_torch(backend: str) -> bool:
    if backend != "auto":
        return backend == "torch"
    return pyneat is None or platform.machine().lower() in ("x86_64", "amd64")


def print_results(file_index: int, name: str, rows: list[str]) -> None:
    lines = [f"File {file_index}: {name}"]
    lines.extend(f"    {rank}: {row}" for rank, row in enumerate(rows, start=1))
    print("\n".join(lines), flush=True)
    print(flush=True)


def run_torch(videos: list[Path], labels: list[str], topk: int) -> None:
    """The source 3D PyTorch model on the same clips, preprocessed exactly as for calibration."""
    import torch

    sys.path.insert(0, str(SCRIPT_DIR))
    from config import DEFAULT_SNAPSHOT
    from data import sample_video
    from export import ensure_snapshot, load_snapshot
    from model import SlowFastR50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU ({platform.machine()})"
    snapshot = DEFAULT_SNAPSHOT if DEFAULT_SNAPSHOT.is_file() else ensure_snapshot(DEFAULT_SNAPSHOT)
    print(f'Loading "{snapshot}" into the PyTorch source model', flush=True)
    net = SlowFastR50().eval()
    load_snapshot(net, snapshot)
    net.to(device)
    print(f"{len(videos)} clip(s)", flush=True)

    def prepare(path: Path):
        started = time.perf_counter()
        slow, fast = sample_video(path)
        clips = [torch.from_numpy(np.ascontiguousarray(x.transpose(3, 0, 1, 2)))[None] for x in (slow, fast)]
        return clips, time.perf_counter() - started

    def infer(clips) -> tuple[np.ndarray, float]:
        slow, fast = (clip.to(device, non_blocking=True) for clip in clips)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = net(slow, fast)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        return logits.float().cpu().numpy().reshape(-1), elapsed

    clips, _ = prepare(videos[0])
    _, warmup_s = infer(clips)
    print(f"Warmup {videos[0].name}: {warmup_s * 1000.0:.1f} ms (not included in the pipeline times)", flush=True)
    print(f"Decode and preprocess: {DECODE_WORKERS} CPU threads (OpenCV). Model: PyTorch on {device_name}.",
          flush=True)

    prepare_stats: list[float] = []
    model_stats: list[float] = []
    post_stats: list[float] = []
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(DECODE_WORKERS) as pool:
        ahead: deque = deque()
        upcoming = iter(videos)
        for path in upcoming:
            ahead.append((path, pool.submit(prepare, path)))
            if len(ahead) >= DECODE_AHEAD:
                break
        file_index = 0
        while ahead:
            path, future = ahead.popleft()
            nxt = next(upcoming, None)
            if nxt is not None:
                ahead.append((nxt, pool.submit(prepare, nxt)))
            clips, prepare_s = future.result()
            prepare_stats.append(prepare_s)
            logits, model_s = infer(clips)
            model_stats.append(model_s)
            post_started = time.perf_counter()
            rows = topk_rows(logits, labels, topk)
            post_stats.append(time.perf_counter() - post_started)
            file_index += 1
            print_results(file_index, path.name, rows)
    wall_s = time.perf_counter() - wall_start

    clips_done = len(model_stats)
    model_ms = 1000.0 * sum(model_stats) / clips_done
    stage = f"PyTorch {device.type}"
    print()
    unit = "clip" if clips_done == 1 else "clips"
    print(f"{stage}   {model_ms:.2f} ms/clip    {1000.0 / model_ms:.2f} clips/s    {clips_done} {unit}")
    print()
    print_table(("Stage", "ms/clip", "clips/s"), [
        (stage, f"{model_ms:.2f}", f"{1000.0 / model_ms:.2f}"),
        ("wall", f"{wall_s * 1000.0 / clips_done:.2f}", f"{clips_done / wall_s:.2f}"),
    ])
    print(f"{clips_done} {unit} in {wall_s:.1f} s. Wall time includes decode and preprocess.")
    print(f"Host prepare (decode, resize, center crop, normalize): "
          f"{1000.0 * sum(prepare_stats) / len(prepare_stats):.2f} ms/clip")
    print(f"Host post (softmax, top-5): {1000.0 * sum(post_stats) / len(post_stats):.2f} ms/clip")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.video is not None and not args.video.is_file():
        raise SystemExit(f"Video not found: {args.video}")
    labels = load_labels(args.labels)
    if args.video is not None:
        videos = [args.video]
    else:
        videos = list_videos(resolve_repo_path(Path(DEFAULT_VIDEOS)))[:DEFAULT_CLIP_COUNT]

    if use_torch(args.backend):
        run_torch(videos, labels, args.topk)
        return 0
    if pyneat is None:
        raise SystemExit("pyneat is not installed; use --backend torch")
    if not args.model.is_file():
        raise SystemExit(f"Model archive not found: {args.model}")

    keep_first_pipeline_log()
    print(f'Loading "{args.model}"', flush=True)
    model = pyneat.Model(str(args.model))
    if len(model.input_specs()) != FAST_FRAMES:
        raise SystemExit(f"Model has {len(model.input_specs())} inputs; this runtime expects 32 frames")
    print(f"{len(videos)} clip(s)", flush=True)
    runner = build_runner(model)
    names = list(runner.input_names())
    if len(names) != FAST_FRAMES:
        raise SystemExit(f"Runner has {len(names)} inputs, clip has {FAST_FRAMES}")
    warmup_clip = run_pipeline(runner, names, videos, labels, args.topk, args.timeout_ms)
    runner.close()
    benchmark_model(model, warmup_clip, len(videos), SCRIPT_DIR / "slowfast_benchmark.yaml")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as error:
        if pyneat is None or not isinstance(error, pyneat.NeatError):
            raise
        print(error, file=sys.stderr)
        raise SystemExit(1)
