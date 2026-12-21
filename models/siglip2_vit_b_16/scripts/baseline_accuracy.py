r"""Score SigLIP 2 ViT-B/16's converted FP32 encoders on ImageNet val with accuracy.py's zero-shot protocol.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up, with models/siglip2_vit_b_16/scripts/requirements-accuracy.txt installed. --model-dir is the directory that
step 4 of docs/getting-started.md writes. $dataset is a directory with val2012/ and annotations/.

    python models/siglip2_vit_b_16/scripts/baseline_accuracy.py \
        --model-dir build/siglip2_vit_b_16/onnx \
        --dataset "imagenet-2012-val=$dataset" \
        --output build/siglip2_vit_b_16/baseline

It writes reference.json and reference-metrics.yaml to build/siglip2_vit_b_16/baseline.

Use accuracy.py's image selection, text encoder check, 81 canonicalized prompt templates per class, class embeddings
and ranking, and Siglip2VitB16's lowercasing tokenizer, token embedding table and Big Vision resize and crop on the
CPU. ONNX Runtime runs the converted encoders, and the host normalizes the crop as Neat does on the DevKit, with the
same mean and standard deviation. --validate-only scores the first selected image against the first class only.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import CLASS_NAMES
from inference import Siglip2VitB16
from model_report import embedding_baseline, onnx_baseline, preproc
from surgery import GRAPH_FILES, TOKEN_EMBEDDINGS_FILE, TOKENIZER_FILE
from utils.accuracy_helpers import prefetched


class OnnxSiglip2VitB16(Siglip2VitB16):
    """inference.py's Siglip2VitB16 with the converted FP32 encoders on the host in place of the MPKs."""

    def __init__(self, model_dir: Path, image_encoder: ort.InferenceSession, text_encoder: ort.InferenceSession):
        self._tokenizer = self._load_tokenizer(model_dir / TOKENIZER_FILE)
        self._token_table = self._load_token_table(model_dir / TOKEN_EMBEDDINGS_FILE)
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder

    def encode_text(self, prompts: Sequence[str]) -> np.ndarray:
        prompts = self._validate_prompts(prompts)

        embeddings = np.empty((len(prompts), self.EMBEDDING_SIZE), np.float32)
        for index, prompt in enumerate(prompts):
            ids = self._token_ids(prompt)
            # The text encoder pools the final token itself.
            (embedding,) = self.text_encoder.run(["text_embeds"], {"token_embeds": self._token_table[ids[None, :]]})
            embeddings[index] = self._normalized(embedding.reshape(-1), "text encoder")

        return embeddings

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        pixels = preproc.normalize(self.prepare_image(image), self.MEAN, self.STD)
        pixels = pixels.transpose(2, 0, 1)[None]
        (embedding,) = self.image_encoder.run(["image_embeds"], {"pixel_values": pixels})

        return self._normalized(embedding.reshape(-1), "image encoder")


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    labels, names, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    class_names = CLASS_NAMES
    if args.validate_only:
        names, class_names = names[:1], CLASS_NAMES[:1]

    image_graph = args.model_dir / GRAPH_FILES["image_encoder"]
    text_graph = args.model_dir / GRAPH_FILES["text_encoder"]
    image_encoder = onnx_baseline.open_session(image_graph)
    text_encoder = onnx_baseline.open_session(text_graph)
    model = OnnxSiglip2VitB16(args.model_dir, image_encoder, text_encoder)

    accuracy.check_text_encoder(model, accuracy.load_text_check())
    class_embeddings = accuracy.encode_classes(model, class_names)

    def load_image(name: str) -> np.ndarray:
        return accuracy.decode_rgb((args.dataset_dir / name).read_bytes())

    with contextlib.closing(prefetched(load_image, names)) as images:
        embeddings = (model.encode_image(image) for image in images)
        metrics = embedding_baseline.zero_shot_accuracy(class_embeddings, names, labels, embeddings)

    if args.validate_only:
        return 0

    conditions = (
        f"zero-shot over {len(CLASS_NAMES)} classes, {len(accuracy.TEMPLATES)} canonicalized prompt templates per "
        f"class from the FP32 text encoder; Big Vision's bilinear 256x256 resize and a centered 224x224 crop"
    )
    graphs = {image_graph: image_encoder, text_graph: text_encoder}
    onnx_baseline.save(args, graphs, names, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
