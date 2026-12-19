"""Score the conversion's FP32 model.onnx with accuracy.py's NYU preprocessing, alignment and metrics.

The reference the builds are judged against: the same 392x518 input, the same bicubic resize and ImageNet
normalization, and the same per-image scale-and-shift alignment in inverse depth, on ONNX Runtime's CPU provider.
Use --dataset nyu-depth-v2-val=<extracted directory>, the archive model.yaml's accuracy names.
"""

import argparse
import json
import time
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import HEIGHT, VALIDATION_SPLIT, WIDTH
from model_inputs import subset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True, help="the conversion's model.onnx")
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != accuracy.DATASET:
        parser.error(f"--dataset must name {accuracy.DATASET}")
    root = Path(directory)
    available = sorted((root / VALIDATION_SPLIT).glob("rgb_*.jpg"))
    if len(available) != accuracy.FRAMES:
        parser.error(f"expected all {accuracy.FRAMES} NYU test images, found {len(available)}")
    images = subset.sample(available, args.limit)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    totals = np.zeros(2)
    started = time.monotonic()
    for count, image in enumerate(images, start=1):
        tensor, depth = accuracy.load_sample(root, image)
        inputs = {input_name: np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])}
        output = session.run(None, inputs)[0]
        totals += accuracy.score(output.reshape(HEIGHT, WIDTH), depth)
        if count == 1 or count % 100 == 0 or count == len(images):
            print(f"{count}/{len(images)} images; {(time.monotonic() - started) / count:.2f} s/image", flush=True)
    abs_rel, delta1 = totals / len(images)
    result = {"samples": len(images), "metrics": {"abs_rel": float(abs_rel), "delta1": float(delta1)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
