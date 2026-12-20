r"""Score Depth Anything 3 Small's FP32 ONNX (280x504) on a host with accuracy.py's NYU Depth V2 scoring.

The fp32_baseline entry in model.yaml scores NYU's official 654-image test split in its original lossless form: RGB
PNGs and float32 depth in meters from NYU's labeled MAT file and official splits.mat. Pass that split with
--original-nyu-test. Its directory holds test/rgb_NNNN.png, test/depth_NNNN.npy and a provenance.json that lists
test_indices_one_based. --dataset "nyu-depth-v2-default=$dataset" scores the registered JPEG and millimeter-PNG
archive instead, the one the accuracy stage reads.

Set nyu_test to that test split's directory, and dataset to the extracted nyu-depth-v2-default archive for the quick
check. From the repository root, with convert.py's output in build/depth_anything_3_small_1view_280x504/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install \
        -r models/depth_anything_3_small_1view_280x504/scripts/requirements-accuracy.txt onnxruntime
    python models/depth_anything_3_small_1view_280x504/scripts/fp32_baseline_accuracy.py \
        --onnx build/depth_anything_3_small_1view_280x504/onnx/model.onnx --original-nyu-test "$nyu_test" \
        --output build/depth_anything_3_small_1view_280x504/fp32-baseline.json

It writes build/depth_anything_3_small_1view_280x504/fp32-baseline.json.

For a quick check on the registered archive:

    python models/depth_anything_3_small_1view_280x504/scripts/fp32_baseline_accuracy.py \
        --onnx build/depth_anything_3_small_1view_280x504/onnx/model.onnx \
        --dataset "nyu-depth-v2-default=$dataset" --limit 100 \
        --output build/depth_anything_3_small_1view_280x504/fp32-baseline.json
"""

import argparse
import json
import time
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from model_inputs import subset
from preprocess import MEAN, STD, cover_crop, decode_image


def original_frames(directory: Path) -> list[Path]:
    provenance = json.loads((directory / "provenance.json").read_text())
    images = sorted((directory / "test").glob("rgb_*.png"), key=lambda path: int(path.stem.removeprefix("rgb_")))
    ids = [int(path.stem.removeprefix("rgb_")) for path in images]
    if len(ids) != accuracy.FRAMES or len(set(ids)) != accuracy.FRAMES or ids != provenance["test_indices_one_based"]:
        raise ValueError(f"expected all {accuracy.FRAMES} official test IDs from provenance.json")
    return images


def evaluate_original(images, infer):
    rows = []
    started = time.monotonic()
    for count, frame in enumerate(images, start=1):
        truth = np.load(frame.with_name(frame.stem.replace("rgb_", "depth_", 1) + ".npy"))
        if truth.dtype != np.float32 or truth.shape != (480, 640):
            raise ValueError(f"expected original 480x640 float32 depth in meters: {frame}")
        rows.append(accuracy.score(infer(decode_image(frame.read_bytes())), truth))
        if count == 1 or count % 100 == 0 or count == len(images):
            print(f"{count}/{len(images)} images; {(time.monotonic() - started) / count:.2f} s/image", flush=True)
    return {name: float(np.mean([row[name] for row in rows])) for name in ("abs_rel", "delta1")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help=f"{accuracy.DATASET}=<directory>")
    source.add_argument("--original-nyu-test", type=Path, help="directory of original test PNG/float32-NPY pairs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.original_nyu_test is not None:
        images = original_frames(args.original_nyu_test)
    else:
        dataset_id, directory = args.dataset.split("=", 1)
        if dataset_id != accuracy.DATASET:
            parser.error(f"--dataset must name {accuracy.DATASET}")
        images = accuracy.frames(Path(directory))
    images = subset.sample(images, args.limit)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])

    def infer(image):
        # The ONNX takes the cover-cropped, ImageNet-normalized image channels-first: [1, 3, 280, 504].
        prepared = (cover_crop(image).astype(np.float32) / np.float32(255) - MEAN) / STD
        inputs = {"image": np.ascontiguousarray(prepared.transpose(2, 0, 1)[None], dtype=np.float32)}
        return accuracy.depth_output(session.run(["depth", "depth_conf"], inputs))

    evaluate = evaluate_original if args.original_nyu_test is not None else accuracy.evaluate
    result = {"samples": len(images), "metrics": evaluate(images, infer)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
