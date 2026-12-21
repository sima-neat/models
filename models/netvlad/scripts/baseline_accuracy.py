r"""Score NetVLAD's converted FP32 graph on Pittsburgh 30k test Recall@1/5/10, as Patch-NetVLAD evaluates.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md sets
up, with models/netvlad/scripts/requirements-accuracy.txt installed. --model-dir is the directory that step 4 of
docs/getting-started.md writes. $dataset is a directory with pitts30k_test.tsv and images/.

    python models/netvlad/scripts/baseline_accuracy.py \
        --model-dir build/netvlad/onnx \
        --dataset "pitts30k-val=$dataset" \
        --output build/netvlad/baseline

It writes reference.json and reference-metrics.yaml to build/netvlad/baseline.

Use accuracy.py's listing, query selection, 25 m positives, L2 nearest neighbours and Recall@N. Every selected query
is matched against the whole database. Pillow decodes each image to RGB as on the DevKit. calibration.preprocess_image,
Patch-NetVLAD's Pillow bilinear resize to 640x480 and ImageNet normalization, stands in for Neat's stretch resize and
normalization, so resampled pixels can differ from the DevKit's.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, preprocess_image
from model_report import log, onnx_baseline
from surgery import INTERFACE

INPUT, OUTPUT = INTERFACE


def describe(session: ort.InferenceSession, dataset: Path, names: list[str], label: str) -> np.ndarray:
    """Return the descriptors of the named images in order."""

    def load_image(name: str) -> np.ndarray:
        image = preprocess_image((dataset / accuracy.IMAGES / name).read_bytes())
        channels = image.transpose(2, 0, 1)
        return np.ascontiguousarray(channels[None], dtype=np.float32)

    descriptors = np.empty((len(names), accuracy.DESCRIPTOR_SIZE), dtype=np.float32)
    total = len(names)
    with contextlib.closing(accuracy.prefetched(load_image, names)) as images:
        for index, image in enumerate(images):
            (descriptor,) = session.run([OUTPUT], {INPUT: image})
            if (
                descriptor.shape != tuple(INTERFACE[OUTPUT])
                or not descriptor.any()
                or not np.isfinite(descriptor).all()
            ):
                raise ValueError(f"{names[index]}: expected a finite nonzero {INTERFACE[OUTPUT]} descriptor")

            descriptors[index] = descriptor[0]

            count = index + 1
            if count == 1 or count % 1000 == 0 or count == total:
                log(f"{label}: {count}/{total}")

    return descriptors


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    listing, measured = accuracy.load_dataset(args.dataset_dir, args.limit)
    queries = [listing.queries[index] for index in measured]

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    if args.validate_only:
        describe(session, args.dataset_dir, queries[:1], "Pitts30k query")
        return 0

    database_descriptors = describe(session, args.dataset_dir, listing.database, "Pitts30k database")
    query_descriptors = describe(session, args.dataset_dir, queries, "Pitts30k queries")

    predictions = accuracy.nearest(database_descriptors, query_descriptors, max(accuracy.RECALL_AT))
    recalls = accuracy.recall_at(predictions, accuracy.positives(listing.database_utm, listing.query_utm[measured]))
    metrics = {f"recall_at_{n}": recalls[n] for n in accuracy.PUBLISHED}

    conditions = (
        f"{IMAGE_WIDTH}x{IMAGE_HEIGHT} Pillow bilinear stretch, ImageNet normalization, "
        f"{len(listing.database)} database images, {accuracy.POSITIVE_METERS:g} m tolerance"
    )
    onnx_baseline.save(
        args,
        {graph: session},
        measured,
        len(listing.queries),
        metrics,
        conditions,
        split=accuracy.SPLIT,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
