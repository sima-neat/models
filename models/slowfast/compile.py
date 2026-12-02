#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""SlowFast R50 4x16 PTQ end-to-end: checkpoint -> ONNX -> calibrate -> quantize -> compile.

Model: SlowFast R50 (ICCV 2019), Kinetics-400, config
``configs/Kinetics/c2/SLOWFAST_4x16_R50.yaml``. One clip, two pathways, RGB,
short side scaled to 256, center crop 224, mean 0.45, std 0.225:

    slow  frames 0, 10, 20, 31 of the fast clip
    fast  32 frames, stride 2

The MLA does not run NCDHW conv3d or max_pool3d; those fall back to the A65.
The exported graph is therefore 2D, with every frame as its own image, and
every 3D operator is written as exact 2D ones (see MLA_PLACEMENT.md):

    frame_00 .. frame_31  (1, 3, 224, 224) each   NHWC on the SDK side: (1, 224, 224, 3)
    logits                (1, 400, 1, 1)

The slow pathway reads frames 0, 10, 20, 31 of the same inputs.
The graph returns logits, not probabilities. Softmax and the 3x10 multi-crop
average stay outside the graph.

The 3D ``SlowFastR50`` loads the official Caffe2 checkpoint and is the
reference. ``SlowFastFrames`` copies its weights, with BatchNorm folded, into
per-frame Conv2d layers, and the export fails if the two disagree. ``--check-placement`` quantizes with a few
clips, counts MLA and A65 segments, and exits before the long compile.

MLA tessellation is off by default. Pass ``--mla-tessellation`` to pack MLA
I/O as HWC / HWC16.

Default quantization is w8a16: symmetric per-channel int8 weights and
bfloat16 activations. The fast pathway is 8 channels wide at the stem, which
is a poor fit for a single int8 scale. The Model SDK rejects INT16
activations. ``--precision int8`` keeps both at 8 bits, and ``--precision
bf16`` uses bfloat16 for weights and activations. bfloat16 is Modalix only.

The network is built here, with the same module names as PySlowFast. The
Caffe2 name map is in ``c2_model_loading.py``, so the official
pickle loads without the SlowFast repository, Detectron2, or PyTorchVideo.

Calibration clips are Kinetics-400 validation videos, the labeled split this
checkpoint is tested on. The CVDF archive is 30.4 GB compressed (19,906
clips in 20 parts). Each part is about 1.5 GB and about 1,000 clips. The
default download is part 0 (1.55 GB). ``--full-val`` fetches the whole
validation split. The full Kinetics-400 release is about 456 GB
(train 370 GB, validation 30 GB, test 56 GB).

Example:
    python3 compile.py --download-only
    python3 compile.py --calib_videos ./data/kinetics400_val --validate ./data/kinetics400_val/sample.mp4
    python3 compile.py --full-val --download-only
"""

import argparse
import shutil
import time
from pathlib import Path

from config import (
    CALIBRATION_CHOICES, DEFAULT_CALIB_DIR, DEFAULT_ONNX, DEFAULT_SNAPSHOT, EXAMPLE_ROOT, FRAME_NAMES,
    FRAME_SHAPE, LAYOUT_CHOICES, MODEL_NAME, PRECISION_CHOICES, duration, log, stage,
)
from data import (
    video_count, ensure_kinetics_val, load_calibration_videos, load_labels, pick_validate_video,
    resolve_validate_path, runtime_inputs,
)
from export import ensure_onnx, ensure_snapshot
from sdk import (
    ensure_compiler_path, import_sdk, mla_tessellate_params, placement, quant_config, validate,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantize and compile SlowFast R50 4x16 for SiMa.ai MLSoC/Modalix.")
    parser.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT),
                        help="SLOWFAST_4x16_R50 Caffe2 pickle, or a PyTorch checkpoint.")
    parser.add_argument("--onnx", default=str(DEFAULT_ONNX))
    parser.add_argument("--calib_videos", default=str(DEFAULT_CALIB_DIR),
                        help="Folder of calibration videos. The default is filled from Kinetics-400 validation.")
    parser.add_argument("--full-val", action="store_true",
                        help="Download the full Kinetics-400 validation split (30.4 GB, 19906 clips).")
    parser.add_argument("--download-only", action="store_true",
                        help="Download the calibration videos and exit.")
    parser.add_argument("--num_calib_samples", type=int, default=16)
    parser.add_argument("--calibration_method", choices=CALIBRATION_CHOICES, default="mse")
    parser.add_argument("--output", default=str(EXAMPLE_ROOT / "compiled_slowfast"))
    parser.add_argument("--device", "--boardtype", default="modalix", choices=["modalix", "mlsoc"])
    parser.add_argument("--precision", choices=PRECISION_CHOICES, default="w8a16",
                        help="w8a16: int8 weights, bfloat16 activations. int8: both 8-bit. bf16: both bfloat16.")
    parser.add_argument("--input-layout", choices=LAYOUT_CHOICES, default="nhwc",
                        help="Layout of the per-frame tensors passed to the Model SDK. The ONNX graph is NCHW.")
    parser.add_argument("--validate", metavar="VIDEO", default=None, help="Video used for the fidelity check.")
    parser.add_argument("--labels", default=None, help="Optional Kinetics-400 names, one class per line.")
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--mla-tessellation", action="store_true",
                        help="Pack MLA I/O as HWC/HWC16. The EV74 path is the default.")
    parser.add_argument("--check-placement", action="store_true",
                        help="Quantize, report MLA and A65 segments, and exit before compiling. Fails if any A65 segment remains.")
    args = parser.parse_args()

    ensure_compiler_path()
    if args.num_calib_samples <= 0:
        parser.error("--num_calib_samples must be positive")
    calib_dir = Path(args.calib_videos).expanduser()
    if (args.download_only or args.full_val
            or calib_dir.resolve() == DEFAULT_CALIB_DIR.resolve()):
        calib_dir = ensure_kinetics_val(calib_dir, args.num_calib_samples, args.full_val)
    if args.download_only:
        count = video_count(calib_dir)
        size_gb = sum(path.stat().st_size for path in calib_dir.glob("*") if path.is_file()) / 1e9
        print(f"Wrote {count} clips ({size_gb:.2f} GB) to {calib_dir.resolve()}", flush=True)
        return 0
    if args.precision in ("bf16", "w8a16") and args.device != "modalix":
        parser.error("BF16 activations are only supported on Modalix. Use --device modalix or --precision int8.")

    started = time.monotonic()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = ensure_snapshot(Path(args.snapshot).expanduser().resolve())
    with stage("ONNX export check"):
        onnx_path = ensure_onnx(snapshot_path, Path(args.onnx).expanduser().resolve())

    with stage("Importing the Model SDK"):
        sdk = import_sdk()
    if args.device == "modalix":
        target = sdk["gen2_target"]
    else:
        target = getattr(sdk["afe_defines"], "gen1_target", None)
        if target is None:
            parser.error("This Model SDK build does not support MLSoC (gen1_target). Use --device modalix.")

    shapes = {name: FRAME_SHAPE for name in FRAME_NAMES}
    dtypes = {name: sdk["ScalarType"].float32 for name in FRAME_NAMES}
    with stage(f"Loading {onnx_path.name} for {args.device}"):
        loaded_net = sdk["load_model"](sdk["onnx_source"](str(onnx_path), shapes, dtypes), target=target)

    with stage(f"Reading {args.num_calib_samples} calibration clips"):
        fast = load_calibration_videos(str(calib_dir), args.num_calib_samples)
        runtime = runtime_inputs(fast, args.input_layout)
        calibration = sdk["convert_data_generator_to_iterable"](sdk["DataGenerator"](runtime))

    model_name = f"quantized_{MODEL_NAME}" if args.precision == "int8" else f"quantized_{MODEL_NAME}_{args.precision}"
    with stage(f"Calibrating and quantizing ({args.precision}, {args.calibration_method}, {len(fast)} clips,"
               " no progress output until done)"):
        sdk_net = loaded_net.quantize(calibration, quant_config(sdk, args.precision, args.calibration_method),
                                      model_name=model_name)

    mla, a65 = placement(sdk_net)
    print(f"Placement: {len(mla)} MLA segments, {len(a65)} A65 segments", flush=True)
    if a65:
        print(f"A65 segments: {', '.join(a65)}", flush=True)
    if args.check_placement:
        return 1 if a65 else 0

    if not args.no_validate:
        labels = load_labels(args.labels)
        if not args.validate:
            try:
                args.validate = str(pick_validate_video(calib_dir, args.num_calib_samples))
            except FileNotFoundError as exc:
                parser.error(str(exc))
            log.info("Fidelity check uses %s", Path(args.validate).name)
        try:
            media_path = resolve_validate_path(args.validate)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        with stage("Fidelity check (quantized vs FP32 ONNX)"):
            validate(sdk_net, onnx_path, media_path, output_dir, args.input_layout, labels)

    with stage(f"Saving the quantized model to {output_dir}"):
        sdk_net.save(model_name=model_name, output_directory=str(output_dir))
    tess = mla_tessellate_params(sdk_net, sdk) if args.mla_tessellation else None
    if tess:
        log.info("MLA tessellation enabled (inputs HWC, outputs HWC16)")
    ensure_compiler_path()
    print(f"mla-masm: {shutil.which('mla-masm')}", flush=True)
    with stage(f"Compiling to an MPK in {output_dir} (about 30 min, no progress output until done)"):
        sdk_net.compile(output_path=str(output_dir), tessellate_parameters=tess)
    archives = sorted(output_dir.glob("*_mpk.tar.gz"))
    if not archives:
        raise SystemExit(f"Compilation did not produce an MPK archive in {output_dir}")
    print(f"Compiled MPK archive written to: {archives[-1]}", flush=True)
    log.info("Total time %s", duration(time.monotonic() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
