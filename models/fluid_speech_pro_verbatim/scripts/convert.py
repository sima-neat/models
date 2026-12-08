"""Bundle the pinned Fluid Speech Pro NeMo checkpoint in verbatim mode, under transformers' Parakeet TDT tensor
names, with its frame cleaner block, its processor files and its log-mel frontend arrays for surgery.py, with no
graph change and no ONNX export.

The NeMo checkpoint is the full model: Parakeet TDT 0.6B v3's tensors, the frame cleaner block that upstream's
fluid_speech.py runs between the encoder's subsampling and its first Conformer block, and clean mode's low-rank
adapter. The bundle renames the Parakeet tensors as transformers' NeMo converter does, so surgery.py restores them
into transformers' ParakeetForTDT, and keeps the frame cleaner's tensors and kernel size beside them, because
transformers has no such block. It leaves clean mode's adapter out, as fluid_speech.py does when clean mode is off,
and keeps every other tensor value unchanged.

It adds the two arrays the upstream feature extractor computes at load time, its mel filters and its analysis
window, because the Model Compiler environment has no librosa to compute the filters with. NeMo's own copies of
them, which the bundle leaves out, must equal them.
"""

import argparse
import json
import re
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "fluid-speech-pro.nemo"
# The processor and model configuration surgery.py restores the checkpoint with, kept as their original text.
ASSETS = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
PROCESSOR_CONFIG = "processor_config.json"
# The two members of the NeMo archive the bundle reads. The archive holds no other file it needs.
NEMO_CONFIG, NEMO_WEIGHTS = "model_config.yaml", "model_weights.ckpt"
# NeMo's own log-mel filters and window, by the frontend_arrays entry that replaces each in the bundle.
NEMO_FRONTEND_TENSORS = {"preprocessor.featurizer.fb": "mel_filters", "preprocessor.featurizer.window": "window"}
# The largest difference check_nemo_frontend allows. The pinned checkpoint's filters equal frontend_arrays' exactly,
# and its window differs by at most 6e-8, a float32 rounding; a periodic window would differ by 6e-3.
NEMO_FRONTEND_ATOL = 1e-6
FRAME_CLEANER_PREFIX = "encoder.fv_insert."
FRAME_CLEANER_TENSORS = (
    "ln.weight", "ln.bias", "down.weight", "down.bias", "mix.weight", "mix.bias", "up.weight", "up.bias"
)
CLEAN_MODE_PREFIX = "clean_mode."
# transformers' NeMo-to-transformers tensor names for Parakeet TDT, copied from
# https://github.com/huggingface/transformers/blob/f36c750069f0aef45179207a680b592f138450ec/src/transformers/models/parakeet/convert_nemo_to_hf.py
# The converter is not part of the transformers release requirements-convert.txt pins.
NEMO_TO_HF_WEIGHT_MAPPING = {
    r"encoder\.pre_encode\.conv\.": r"encoder.subsampling.layers.",
    r"encoder\.pre_encode\.out\.": r"encoder.subsampling.linear.",
    r"encoder\.pos_enc\.": r"encoder.encode_positions.",
    r"encoder\.layers\.(\d+)\.conv\.batch_norm\.": r"encoder.layers.\1.conv.norm.",
    r"decoder\.decoder_layers\.0\.(weight|bias)": r"ctc_head.\1",
    r"linear_([kv])": r"\1_proj",
    r"linear_out": r"o_proj",
    r"linear_q": r"q_proj",
    r"pos_bias_([uv])": r"bias_\1",
    r"linear_pos": r"relative_k_proj",
}
NEMO_TDT_WEIGHT_MAPPING = {
    r"decoder\.prediction\.embed\.": r"decoder.embedding.",
    r"decoder\.prediction\.dec_rnn\.lstm\.": r"decoder.lstm.",
    r"joint\.enc\.": r"encoder_projector.",
    r"joint\.pred\.": r"decoder.decoder_projector.",
    r"joint\.joint_net\.2\.": r"joint.head.",
}
# Each NeMo encoder setting and the transformers configuration field that must hold the same value.
ENCODER_FIELDS = {
    "feat_in": "num_mel_bins",
    "n_layers": "num_hidden_layers",
    "d_model": "hidden_size",
    "n_heads": "num_attention_heads",
    "subsampling_factor": "subsampling_factor",
    "subsampling_conv_channels": "subsampling_conv_channels",
    "conv_kernel_size": "conv_kernel_size",
    "pos_emb_max_len": "max_position_embeddings",
    "xscaling": "scale_input",
    "use_bias": "attention_bias",
}
# Each NeMo preprocessor setting and the processor_config.json feature extractor field that must hold the same value.
PREPROCESSOR_FIELDS = {"sample_rate": "sampling_rate", "n_fft": "n_fft", "features": "feature_size"}
# The NeMo preprocessor settings the feature extractor has no field for, at the values it applies. Dither is left
# out: NeMo adds it only while training.
FIXED_PREPROCESSOR_SETTINGS = {
    "window": "hann", "normalize": "per_feature", "log": True, "frame_splicing": 1, "pad_to": 0
}
# NeMo's pre-emphasis when its configuration leaves preemph out, as the pinned one does.
NEMO_DEFAULT_PREEMPHASIS = 0.97
BUNDLE_ENTRIES = {"state_dict", "assets", "frontend", "frame_cleaner"}
SEEDS = range(440, 443)
# Samples of each seeded check recording: 3 s at 16 kHz.
CHECK_SAMPLES = 48000


def validate_source(source):
    declared = (source.get("entrypoint"), sorted(item["path"] for item in source.get("files", [])))
    expected = (CHECKPOINT, sorted((CHECKPOINT, *ASSETS)))
    if declared != expected:
        raise ValueError(f"Expected the checkpoint and files {expected}, model.yaml declares {declared}")


def read_nemo(path, directory):
    """The NeMo archive's model configuration and its tensors, memory-mapped from the extracted weights file."""
    import torch
    import yaml

    with tarfile.open(path) as archive:
        members = {Path(member.name).name: member for member in archive.getmembers() if member.isfile()}
        missing = {NEMO_CONFIG, NEMO_WEIGHTS} - set(members)
        if missing:
            raise ValueError(f"{path.name} holds no {sorted(missing)}; it holds {sorted(members)}")
        for name in (NEMO_CONFIG, NEMO_WEIGHTS):
            member = members[name]
            member.name = name
            archive.extract(member, directory, filter="data")
    config = yaml.safe_load((directory / NEMO_CONFIG).read_text(encoding="utf-8"))
    tensors = torch.load(directory / NEMO_WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    return config, tensors


def check_config(nemo_config, config, extractor):
    """Check that the pinned transformers configuration describes the NeMo checkpoint's model, and the pinned
    feature extractor settings `extractor` its preprocessor."""
    encoder, decoder = nemo_config["encoder"], nemo_config["decoder"]["prednet"]
    found = {nemo: (encoder[nemo], config.encoder_config.to_dict()[field]) for nemo, field in ENCODER_FIELDS.items()}
    intermediate_size = encoder["ff_expansion_factor"] * encoder["d_model"]
    found["ff_expansion_factor"] = (intermediate_size, config.encoder_config.intermediate_size)
    found["pred_hidden"] = (decoder["pred_hidden"], config.decoder_hidden_size)
    found["pred_rnn_layers"] = (decoder["pred_rnn_layers"], config.num_decoder_layers)
    found["durations"] = (list(nemo_config["decoding"]["durations"]), list(config.durations))
    # The vocabulary adds the blank token after NeMo's labels.
    found["labels"] = (len(nemo_config["labels"]) + 1, config.vocab_size)
    preprocessor = nemo_config["preprocessor"]
    found |= {nemo: (preprocessor[nemo], extractor[field]) for nemo, field in PREPROCESSOR_FIELDS.items()}
    # NeMo sets the analysis window and the hop in seconds, the feature extractor in samples.
    for nemo, field in (("window_size", "win_length"), ("window_stride", "hop_length")):
        found[nemo] = (round(preprocessor[nemo] * preprocessor["sample_rate"]), extractor[field])
    found["preemph"] = (preprocessor.get("preemph", NEMO_DEFAULT_PREEMPHASIS), extractor["preemphasis"])
    found |= {name: (preprocessor.get(name), value) for name, value in FIXED_PREPROCESSOR_SETTINGS.items()}
    differing = {name: values for name, values in found.items() if values[0] != values[1]}
    if differing or encoder["subsampling"] != "dw_striding":
        raise ValueError(
            f"config.json and {PROCESSOR_CONFIG} differ from {NEMO_CONFIG} as (NeMo, transformers): {differing}, "
            f"subsampling {encoder['subsampling']!r} where dw_striding was expected"
        )


def hf_name(name):
    for pattern, replacement in {**NEMO_TO_HF_WEIGHT_MAPPING, **NEMO_TDT_WEIGHT_MAPPING}.items():
        name = re.sub(pattern, replacement, name)
    return name


def split_checkpoint(tensors):
    """The Parakeet TDT tensors under transformers' names and the frame cleaner's tensors, without clean mode's."""
    tensors = {name: tensor for name, tensor in tensors.items() if not name.startswith(CLEAN_MODE_PREFIX)}
    frame_cleaner = {
        name.removeprefix(FRAME_CLEANER_PREFIX): tensor
        for name, tensor in tensors.items()
        if name.startswith(FRAME_CLEANER_PREFIX)
    }
    missing = [name for name in NEMO_FRONTEND_TENSORS if name not in tensors]
    if sorted(frame_cleaner) != sorted(FRAME_CLEANER_TENSORS) or missing:
        raise ValueError(
            f"Expected the frame cleaner tensors {sorted(FRAME_CLEANER_TENSORS)} and NeMo's frontend tensors, "
            f"found {sorted(frame_cleaner)} and no {missing}"
        )
    state_dict = {
        hf_name(name): tensor
        for name, tensor in tensors.items()
        if not name.startswith(FRAME_CLEANER_PREFIX) and name not in NEMO_FRONTEND_TENSORS
    }
    if len(state_dict) != len(tensors) - len(frame_cleaner) - len(NEMO_FRONTEND_TENSORS):
        raise ValueError("Two NeMo tensors map to the same transformers name")
    return state_dict, frame_cleaner


def check_state_dict(state_dict, config):
    """Check that the renamed tensors are exactly the tensors of transformers' Parakeet TDT model, shape for shape."""
    import torch
    from transformers import AutoModelForTDT

    with torch.device("meta"):
        expected = AutoModelForTDT.from_config(config).state_dict()
    missing, unexpected = sorted(set(expected) - set(state_dict)), sorted(set(state_dict) - set(expected))
    reshaped = [name for name in set(expected) & set(state_dict) if expected[name].shape != state_dict[name].shape]
    if missing or unexpected or reshaped:
        raise ValueError(
            f"The renamed checkpoint differs from transformers' model: missing {missing}, unexpected {unexpected}, "
            f"other shapes {sorted(reshaped)}"
        )


def check_frame_cleaner(frame_cleaner, spec, hidden_size):
    """Check that the frame cleaner's tensors have the sizes NeMo's fluid_speech configuration declares."""
    dim, kernel_size = spec["insert_dim"], spec["insert_kernel"]
    expected = {
        "ln.weight": [hidden_size], "ln.bias": [hidden_size],
        "down.weight": [dim, hidden_size], "down.bias": [dim],
        "mix.weight": [dim, 1, kernel_size], "mix.bias": [dim],
        "up.weight": [hidden_size, dim], "up.bias": [hidden_size],
    }
    found = {name: list(tensor.shape) for name, tensor in frame_cleaner.items()}
    # fluid_speech.py runs the block on the subsampling's output, before the first Conformer block.
    if spec["insert"] != "pre" or found != expected:
        raise ValueError(
            f"Expected the frame cleaner after the subsampling with the shapes {expected}, "
            f"found insert {spec['insert']!r} and {found}"
        )


def frontend_arrays(extractor):
    """The mel filters and the analysis window the upstream feature extractor applies, as float32 tensors."""
    import torch

    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).contiguous(),
        # The extractor builds this window inside each call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32),
    }


def check_nemo_frontend(tensors, frontend):
    """Check that NeMo's own log-mel filters and window, which the bundle leaves out, equal the bundled arrays."""
    import torch

    for nemo, name in NEMO_FRONTEND_TENSORS.items():
        tensor, expected = tensors[nemo], frontend[name]
        # NeMo stores its filters as [1, mel bins, FFT bins], frontend_arrays as [mel bins, FFT bins].
        if tensor.numel() != expected.numel() or not torch.allclose(
            tensor.reshape(expected.shape).double(), expected.double(), rtol=0, atol=NEMO_FRONTEND_ATOL
        ):
            raise ValueError(
                f"NeMo's {nemo} {list(tensor.shape)} differs from the bundled {name} {list(expected.shape)} by more "
                f"than {NEMO_FRONTEND_ATOL}"
            )


def log_mel(audio, frontend, extractor):
    """The extractor's normalized log-mel features of one recording, from the bundled arrays alone."""
    filters, window = frontend["mel_filters"].numpy(), frontend["window"].numpy()
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(extractor.preemphasis) * audio[:-1]))
    padded = np.pad(emphasized, extractor.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, extractor.n_fft)[:: extractor.hop_length]
    spectrum = np.fft.rfft(frames * np.pad(window, (extractor.n_fft - extractor.win_length) // 2), axis=-1)
    features = np.log((np.abs(spectrum) ** 2) @ filters.T + 2.0**-24)[: len(audio) // extractor.hop_length]
    return (features - features.mean(axis=0)) / (features.std(axis=0, ddof=1) + 1e-5)


def compare_frontend(frontend, extractor):
    """Check that the bundled arrays reproduce the upstream feature extractor on seeded recordings."""
    for seed in SEEDS:
        audio = np.random.default_rng(seed).uniform(-0.5, 0.5, CHECK_SAMPLES).astype(np.float32)
        expected = extractor(audio, sampling_rate=extractor.sampling_rate, return_tensors="np")["input_features"][0]
        actual = log_mel(audio, frontend, extractor)
        # The extractor returns one more frame, which its attention mask marks as padding.
        np.testing.assert_allclose(actual, expected[: len(actual)], rtol=1e-3, atol=1e-3)


def validate_bundle(path, tensors, frame_cleaner, assets):
    """Check that the written bundle loads without pickled code and holds every tensor and file unchanged."""
    import torch

    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if set(bundle) != BUNDLE_ENTRIES:
        raise ValueError(f"Unexpected bundle entries: {sorted(bundle)}")
    if bundle["assets"] != assets:
        raise ValueError("The bundle changed a processor or configuration file")
    if set(bundle["frame_cleaner"]) != {"state_dict", "kernel_size"}:
        raise ValueError(f"Unexpected frame cleaner entries: {sorted(bundle['frame_cleaner'])}")
    for saved, expected in ((bundle["state_dict"], tensors), (bundle["frame_cleaner"]["state_dict"], frame_cleaner)):
        if saved.keys() != expected.keys():
            raise ValueError("The bundle holds other tensors than the checkpoint")
        for name, tensor in expected.items():
            if saved[name].dtype != tensor.dtype or not torch.equal(saved[name], tensor):
                raise ValueError(f"The bundle changed the tensor {name}")


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    (filename,) = conversion_outputs(MODEL_DIR)
    output = output_dir / filename

    import torch
    from transformers import AutoConfig, ParakeetFeatureExtractor

    assets = {name: (source.parent / name).read_bytes().decode("utf-8") for name in ASSETS}
    config = AutoConfig.from_pretrained(source.parent, local_files_only=True)
    extractor = ParakeetFeatureExtractor.from_pretrained(source.parent, local_files_only=True)
    frontend = frontend_arrays(extractor)
    compare_frontend(frontend, extractor)
    with tempfile.TemporaryDirectory(dir=output_dir, prefix="nemo-") as directory:
        nemo_config, tensors = read_nemo(source, Path(directory))
        check_config(nemo_config, config, json.loads(assets[PROCESSOR_CONFIG])["feature_extractor"])
        spec = nemo_config["fluid_speech"]
        state_dict, frame_cleaner = split_checkpoint(tensors)
        check_nemo_frontend(tensors, frontend)
        check_state_dict(state_dict, config)
        check_frame_cleaner(frame_cleaner, spec, config.encoder_config.hidden_size)
        cleaner = {"state_dict": frame_cleaner, "kernel_size": spec["insert_kernel"]}
        torch.save(
            {"state_dict": state_dict, "assets": assets, "frontend": frontend, "frame_cleaner": cleaner}, output
        )
        validate_bundle(output, state_dict, frame_cleaner, assets)
    print(
        f"Checkpoint bundle check passed with {len(state_dict)} transformers tensors and {len(frame_cleaner)} frame "
        f"cleaner tensors, without clean mode's, and upstream log-mel check passed with seeds "
        f"{SEEDS.start}-{SEEDS.stop - 1}: {output}"
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
