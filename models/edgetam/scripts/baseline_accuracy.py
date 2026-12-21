r"""Score EdgeTAM's four converted FP32 graphs on DAVIS 2017 val with accuracy.py's tracking protocol and scorer.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/edgetam/scripts/requirements-accuracy.txt opencv-python-headless

    python models/edgetam/scripts/baseline_accuracy.py \
        --model-dir converted --dataset davis-2017-val=/path/to/davis --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's sequence draw, frame reader, label map and J&F scorer, and the steps of Edgetam.infer: one image
encoder run per frame; each object's memory started from its ground-truth mask and its first object pointer from the
mask decoder prompted with the mask's box; then memory attention, mask decoder and memory encoder per object on later
frames, with calibration.py's mask choice and memory bank. OpenCV's bilinear stretch and NumPy's ImageNet
normalization stand in for Neat's preprocessing, so resize rounding can differ from the DevKit.
"""

from __future__ import annotations

import accuracy
import cv2
import numpy as np
import onnxruntime as ort
from calibration import MEAN, NO_PROMPT, STD, Prompt, Tracker, select_mask
from model_report import log, onnx_baseline
from surgery import COMPONENTS, IMAGE_SIZE, INTERFACES

# A mask-prompted frame returns its masks as these logits, as Edgetam.infer does.
MASK_LOGIT = 1024.0


def preprocess(frame_rgb: np.ndarray) -> np.ndarray:
    """Stretch RGB pixels to the image encoder's ImageNet-normalized [1, 3, 1024, 1024] input."""
    resized = cv2.resize(frame_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    pixels = resized.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    return np.ascontiguousarray((pixels - MEAN) / STD)


def run(session: ort.InferenceSession, component: str, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One component's named outputs, refusing non-finite values as Edgetam.infer does."""
    names = list(INTERFACES[component]["outputs"])
    outputs = dict(zip(names, session.run(names, inputs), strict=True))
    if not all(np.isfinite(value).all() for value in outputs.values()):
        raise ValueError(f"{component} returned non-finite values")

    return outputs


class ObjectTrack(Tracker):
    """One object's memories and pointers, with calibration.py's memory bank, recording no inputs."""

    def run(self, component: str, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return run(self.sessions[component], component, inputs)

    def remember(self, embeddings: np.ndarray, mask: np.ndarray, pointer: np.ndarray) -> None:
        """Add a frame's memory of a [1024, 1024] mask, as probabilities, and its object pointer."""
        memory = self.run("memory_encoder", {"image_embeddings": embeddings, "mask": mask[None, None]})
        self.memories.append(memory["memory"])
        self.pointers.append(pointer)


class OnnxEdgetam:
    """The new_state and infer calls accuracy.score_sequence makes, on the FP32 graphs."""

    def __init__(self, sessions: dict[str, ort.InferenceSession]):
        self.sessions = sessions

    @staticmethod
    def new_state() -> list[ObjectTrack]:
        return []

    def infer(self, frame_rgb: np.ndarray, state: list[ObjectTrack], *, mask: np.ndarray | None = None) -> np.ndarray:
        """[N, H, W] mask logits at the frame's size, prompting with [N, H, W] masks or tracking every object."""
        height, width = frame_rgb.shape[:2]
        encoded = run(self.sessions["image_encoder"], "image_encoder", {"image": preprocess(frame_rgb)})
        embeddings = encoded["image_embeddings"]
        features = {name: encoded[name] for name in ("high_res_features_0", "high_res_features_1")}

        if mask is not None:
            for object_mask in mask:
                # Resized bilinearly and thresholded at 0.5, as Edgetam takes a mask prompt.
                model_mask = cv2.resize(object_mask.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE)) >= 0.5
                rows, columns = np.nonzero(model_mask)
                corners = (columns.min(), rows.min()), (columns.max() + 1, rows.max() + 1)
                prompt = Prompt(corners, ("box_top_left", "box_bottom_right"))
                track = ObjectTrack(self.sessions)
                decoded = track.run("mask_decoder", {"image_embeddings": embeddings, **features, **prompt.inputs()})
                _, pointer = select_mask(decoded, multimask=False)
                track.remember(embeddings, model_mask.astype(np.float32), pointer)
                state.append(track)

            return np.where(mask, MASK_LOGIT, -MASK_LOGIT).astype(np.float32)

        logits = []
        for track in state:
            bank = {"image_embeddings": embeddings, **track.bank()}
            conditioned = track.run("memory_attention", bank)["conditioned_embeddings"]
            decoded = track.run("mask_decoder", {"image_embeddings": conditioned, **features, **NO_PROMPT.inputs()})
            mask_logits, pointer = select_mask(decoded, multimask=True)
            upsampled = cv2.resize(mask_logits, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            # The no-object logit overflows exp to infinity, which gives the probability 0 it should.
            with np.errstate(over="ignore"):
                probabilities = 1 / (1 + np.exp(-upsampled))
            track.remember(embeddings, probabilities, pointer)
            logits.append(cv2.resize(mask_logits, (width, height), interpolation=cv2.INTER_LINEAR))

        return np.stack(logits)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    sequences, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        sequences = sequences[:1]

    graphs = {component: args.model_dir / f"{component}.onnx" for component in COMPONENTS}
    sessions = {component: onnx_baseline.open_session(graph) for component, graph in graphs.items()}
    model = OnnxEdgetam(sessions)

    object_scores: list[tuple[float, float]] = []
    for count, sequence in enumerate(sequences, start=1):
        scores = accuracy.score_sequence(model, args.dataset_dir, sequence)
        object_scores += scores.values()
        overlap, f_measure = np.mean(list(scores.values()), axis=0)
        log(f"{count}/{len(sequences)} {sequence}: {len(scores)} objects, J {overlap:.3f}, F {f_measure:.3f}")

    if args.validate_only:
        return 0

    j_mean, f_mean = np.mean(object_scores, axis=0).tolist()
    metrics = {"jf_mean": (j_mean + f_mean) / 2, "j_mean": j_mean, "f_mean": f_mean}
    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} bilinear stretch, ImageNet normalization; every object tracked from its "
        f"first-frame mask, its first object pointer from the mask's box; {len(object_scores)} objects"
    )
    onnx_baseline.save(
        args,
        {graphs[component]: sessions[component] for component in COMPONENTS},
        sequences,
        available,
        metrics,
        conditions,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
