"""Adapt SigLIP 2 in PyTorch, export ONNX and split its image and text encoders.

convert.py calls prepare_model on the fetched checkpoint. prepare_model exports both encoders as one graph and
splits it into image_encoder.onnx and text_encoder.onnx, the graphs the conversion publishes and compile.py compiles.
The image and text encoders return their raw embeddings. The text encoder starts after token lookup,
which the CPU performs, and pools the last of its 64 tokens. ImageNet scoring stays in accuracy.py.
The conversion also publishes prompts.npz, 64 prompts for text-encoder fidelity checks against FP32.

To regenerate the committed runtime probes, use --checkpoint <fetched model.safetensors> --text-check check.npz
--onnx <converted text_encoder.onnx>, with the converted prompts.npz beside it, and update TEXT_CHECK_SHA256 in
this script, accuracy.py and performance.py.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from calibration import CLASS_NAMES
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version

IMAGE_SIZE = 224
TEXT_LENGTH = 64
EMBED_DIM = 768
CLASS_COUNT = 1000
FIDELITY_PROMPTS = 64
# The files the conversion publishes after the two encoder graphs, in the order of conversion.outputs in model.yaml:
# upstream's tokenizer, its token embedding table, and the fidelity prompts compile.py reads.
TOKENIZER_FILE = "tokenizer.json"
TOKEN_EMBEDDINGS_FILE = "token_embeddings.npy"
PROMPTS_FILE = "prompts.npz"
# The files the package ships under text_encoder/, as the conversion published them.
RUNTIME_FILES = (TOKENIZER_FILE, TOKEN_EMBEDDINGS_FILE)
INTERFACE = {
    "pixel_values": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
    "token_embeds": [1, TEXT_LENGTH, EMBED_DIM],
    "image_embeds": [1, EMBED_DIM],
    "text_embeds": [1, EMBED_DIM],
}
INPUTS = ("pixel_values", "token_embeds")
OUTPUTS = ("image_embeds", "text_embeds")

# OpenAI's ImageNet class names and the 7 prompt templates its forward selection chose over the 80, from
# https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/notebooks/Prompt_Engineering_for_ImageNet.ipynb
# The names follow the ImageNet class index order (sorted WordNet IDs). SigLIP 2 was trained on lowercase text.
# The text-encoder check's classes, one per template: ImageNet classes the 64 fidelity prompts leave out, each named by
# one token, so the check file stores few token embedding rows.
CHECK_CLASSES = (1, 107, 291, 340, 879, 963, 980)
# Fixed fidelity and regression prompts are independent of the ImageNet accuracy recipe.
PROBE_TEMPLATES = (
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
)

TEXT_CHECK_SHA256 = "273bfe20216fb3c1ef681f453335b37b066f687744dec2893154384e3c1305e5"


def validate_config(directory):
    model_type = json.loads((directory / "config.json").read_text(encoding="utf-8")).get("model_type")
    if model_type != "siglip":
        raise ValueError(f"config.json names model_type {model_type!r}, expected 'siglip'")


def load_siglip(source):
    """Load upstream SigLIP 2 from the fetched checkpoint file and its processor from the files beside it."""
    from safetensors.torch import load_file
    from transformers import AutoProcessor, SiglipConfig, SiglipModel

    validate_config(source.parent)
    processor = AutoProcessor.from_pretrained(source.parent, local_files_only=True)
    config = SiglipConfig.from_dict(json.loads((source.parent / "config.json").read_text(encoding="utf-8")))
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    model = SiglipModel(config).float().eval()
    model.load_state_dict(load_file(str(source), device="cpu"), strict=True)
    return model, processor


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    if [value.name for value in model.graph.input] != list(INPUTS) or [
        value.name for value in model.graph.output
    ] != list(OUTPUTS):
        raise ValueError(f"Expected inputs {INPUTS} and outputs {OUTPUTS} in that order")
    for value in [*model.graph.input, *model.graph.output]:
        tensor = value.type.tensor_type
        if (
            tensor.elem_type != onnx.TensorProto.FLOAT
            or [d.dim_value for d in tensor.shape.dim] != INTERFACE[value.name]
        ):
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def fold_constants(path):
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={name: INTERFACE[name] for name in INPUTS},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded SigLIP 2 export")
    onnx.save(model, path)


def fidelity_prompts():
    """The 64 fidelity prompts: the templates in turn, with classes spread over the 1,000."""
    return [
        PROBE_TEMPLATES[index % len(PROBE_TEMPLATES)]
        .format(CLASS_NAMES[index * CLASS_COUNT // FIDELITY_PROMPTS])
        .lower()
        for index in range(FIDELITY_PROMPTS)
    ]


def check_prompts():
    """The text-encoder check's prompts: each template once, with the class CHECK_CLASSES gives it."""
    pairs = zip(PROBE_TEMPLATES, CHECK_CLASSES, strict=True)
    return [template.format(CLASS_NAMES[index]).lower() for template, index in pairs]


def write_text_check(checkpoint, text_encoder_graph, output):
    """Write the text-encoder check: each check prompt's token IDs, the token embedding rows they use, and each
    prompt's text embedding from the converted FP32 text encoder."""
    import onnxruntime as ort

    siglip, processor = load_siglip(checkpoint)
    tokenizer = processor.tokenizer

    def token_ids(texts):
        # Padded to the end to 64 tokens, as prepare_model() tokenizes.
        return np.asarray(
            tokenizer(texts, padding="max_length", max_length=TEXT_LENGTH, truncation=True)["input_ids"], np.int32
        )

    texts = check_prompts()
    check_ids, prompt_ids = token_ids(texts), token_ids(fidelity_prompts())
    table = siglip.text_model.embeddings.token_embedding.weight.detach().numpy()
    needed = np.unique(np.concatenate([check_ids, prompt_ids])).tolist()
    rows = {token: table[token] for token in needed}

    def lookup(ids):
        return np.stack([rows[token] for token in ids.tolist()])

    session = ort.InferenceSession(str(text_encoder_graph), providers=["CPUExecutionProvider"])

    def text_embeds(token_embeds):
        (embeds,) = session.run(["text_embeds"], {"token_embeds": token_embeds[None]})
        return embeds[0]

    # The fidelity prompts the conversion published beside the text encoder.
    with np.load(text_encoder_graph.with_name(PROMPTS_FILE), allow_pickle=False) as saved:
        embedded = saved["prompts"]
    np.testing.assert_array_equal(
        np.stack([lookup(ids) for ids in prompt_ids]),
        embedded,
        err_msg="this tokenizer and lookup differ from the conversion's",
    )
    row_ids = np.unique(check_ids)
    # Given an open file, np.savez keeps the output's name; it dates every entry 1980-01-01, so the same arrays give
    # the same bytes.
    with open(output, "wb") as stream:
        np.savez(
            stream,
            prompts=np.asarray(texts),
            token_ids=check_ids,
            row_ids=row_ids,
            rows=lookup(row_ids),
            text_embeds=np.stack([text_embeds(lookup(ids)) for ids in check_ids]),
        )


def tokenize(tokenizer, texts):
    return tokenizer(list(texts), padding="max_length", max_length=TEXT_LENGTH, truncation=True, return_tensors="pt")[
        "input_ids"
    ]


def adapted_model(siglip):
    import torch

    class SigLIP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.siglip = siglip

        def forward(self, pixel_values, token_embeds):
            image_embeds = self.siglip.vision_model(pixel_values=pixel_values).pooler_output
            text = self.siglip.text_model
            hidden = text.encoder(inputs_embeds=text.embeddings(inputs_embeds=token_embeds)).last_hidden_state
            text_embeds = text.head(text.final_layer_norm(hidden)[:, -1, :])
            return image_embeds, text_embeds

    return SigLIP().eval()


def prepare_prompts(siglip, tokenizer):
    """Prepare the fixed token IDs and embeddings used for export and fidelity checks."""
    import torch

    prompt_ids = tokenize(tokenizer, fidelity_prompts())
    with torch.inference_mode():
        prompt_embeds = siglip.text_model.embeddings.token_embedding(prompt_ids)
    return prompt_ids, prompt_embeds


def seeded_images():
    """Three seeded random images of different shapes."""
    from PIL import Image

    rng = np.random.RandomState(0)
    return [
        Image.fromarray(rng.randint(0, 256, (h, w, 3), dtype=np.uint8))
        for h, w in ((300, 400), (400, 300), (224, 224))
    ]


def seeded_pixel_values(processor):
    """The seeded images, preprocessed by the checkpoint's processor."""
    return processor(images=seeded_images(), return_tensors="pt")["pixel_values"]


def export_onnx(model, pixel_values, prompt_embeds, output):
    """Export the fixed interface and fold constant ONNX expressions."""
    import torch

    with torch.inference_mode():
        torch.onnx.export(
            model,
            (pixel_values, prompt_embeds[:1]),
            str(output),
            input_names=list(INPUTS),
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(output)
    validate_export(output)


COMPONENT_GRAPHS = {
    "image_encoder": {
        "inputs": {"pixel_values": tuple(INTERFACE["pixel_values"])},
        "outputs": {"image_embeds": tuple(INTERFACE["image_embeds"])},
    },
    "text_encoder": {
        "inputs": {"token_embeds": tuple(INTERFACE["token_embeds"])},
        "outputs": {"text_embeds": tuple(INTERFACE["text_embeds"])},
    },
}


# The graph file of each component, the first conversion outputs.
GRAPH_FILES = {component: f"{component}.onnx" for component in COMPONENT_GRAPHS}


def split_encoders(export, output_dir):
    """Extract each encoder from the export into its own graph in output_dir."""
    extractor = onnx.utils.Extractor(onnx.load(export))
    paths = {component: output_dir / filename for component, filename in GRAPH_FILES.items()}
    for component, path in paths.items():
        graph = COMPONENT_GRAPHS[component]
        model = extractor.extract_model(list(graph["inputs"]), list(graph["outputs"]))
        onnx.checker.check_model(model)
        onnx.save(model, path)
    return paths


def prepare_model(source, output_dir):
    """Adapt SigLIP 2 in PyTorch, export it, and split the independent encoders into output_dir. Returns the path
    of each encoder graph."""
    import torch

    torch.set_num_threads(4)
    siglip, processor = load_siglip(source)
    _, prompt_embeds = prepare_prompts(siglip, processor.tokenizer)
    # The export of both encoders is a work file; only the split graphs stay in output_dir.
    with tempfile.TemporaryDirectory(prefix="export-", dir=output_dir) as work_dir:
        export = Path(work_dir) / "model.onnx"
        export_onnx(adapted_model(siglip), seeded_pixel_values(processor)[:1], prompt_embeds, export)
        return split_encoders(export, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="the fetched model.safetensors")
    parser.add_argument("--text-check", type=Path, required=True, help="write the accuracy stage's text-encoder check")
    parser.add_argument(
        "--onnx",
        type=Path,
        metavar="ONNX",
        required=True,
        help="the converted text_encoder.onnx, which embeds the check prompts, with prompts.npz beside it",
    )
    args = parser.parse_args()
    write_text_check(args.checkpoint.resolve(), args.onnx.resolve(), args.text_check.resolve())
    checksum = hashlib.sha256(args.text_check.read_bytes()).hexdigest()
    print(f"Wrote {args.text_check}; set TEXT_CHECK_SHA256 in surgery.py, accuracy.py and performance.py to {checksum}")


if __name__ == "__main__":
    main()
