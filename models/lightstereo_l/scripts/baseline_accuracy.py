r"""Score LightStereo-L's converted FP32 graph on the Scene Flow finalpass test pairs, as accuracy.py scores the MPK.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/lightstereo_l/scripts/requirements-accuracy.txt

    python models/lightstereo_l/scripts/baseline_accuracy.py \
        --model-dir converted --dataset scene-flow-val=/path/to/scene-flow-val --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's test list, pair reader and OpenStereo's per-image EPE and D1-all over pixels with true disparity
above 0 and under 192. accuracy.read_pair joins both views side by side and normalizes them on the host in place of
Neat's ImageNet preset, so values can round differently. Scene Flow views are already 960x540, so neither run resizes
them. Then the frame moves from HWC to the graph's NCHW layout. The baseline runs model.onnx, the graph the builds
compile, in FP32; the graph pads each view to 544 rows itself.
"""

# Copied from models/lightstereo_s/scripts/baseline_accuracy.py

from __future__ import annotations

import accuracy
import numpy as np
from model_inputs import subset
from model_report import onnx_baseline
from scene_flow import INPUT
from surgery import OUTPUT


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    available = accuracy.listed_pairs(args.dataset_dir)
    pairs = subset.sample(available, args.limit)
    selected = pairs[:1] if args.validate_only else pairs

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def disparity_of(frame: np.ndarray) -> np.ndarray:
        (disparity,) = session.run([OUTPUT], {INPUT: np.ascontiguousarray(frame.transpose(2, 0, 1)[None])})
        return disparity

    metrics = accuracy.evaluate(args.dataset_dir, selected, disparity_of)

    if args.validate_only:
        return 0

    conditions = "each 960x540 view ImageNet-normalized, pixels with true disparity above 0 and under 192"
    names = [pair[0] for pair in pairs]
    onnx_baseline.save(args, {graph: session}, names, len(available), metrics, conditions, split=accuracy.SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
