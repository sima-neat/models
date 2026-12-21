"""Read the NeMo checkpoint into transformers' layout, check it, and compare the exported graphs with the upstream
model."""

from __future__ import annotations

import math
import re
import shutil
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from surgery import (
    ENCODER_WEIGHTS_FILE,
    FRONTEND_FILE,
    HOP_LENGTH,
    INPUTS,
    JOINER_INPUTS,
    MEL_BINS,
    OUTPUT,
    PREDICTOR_INPUTS,
    PROCESSOR_FILE,
    SAMPLE_RATE,
    SUBSAMPLING_STRIDES,
    TOKENIZER_FILE,
    Window,
    decoder_shapes,
    padding_inputs,
)

# The two members of the NeMo archive the conversion reads. The archive holds no other file it needs.
NEMO_CONFIG, NEMO_WEIGHTS = "model_config.yaml", "model_weights.ckpt"
# NeMo's own log-mel filters and window, by the frontend_arrays entry each must equal.
NEMO_FRONTEND_TENSORS = {"preprocessor.featurizer.fb": "mel_filters", "preprocessor.featurizer.window": "window"}
FRAME_CLEANER_PREFIX = "encoder.fv_insert."
FRAME_CLEANER_TENSORS = (
    "ln.weight",
    "ln.bias",
    "down.weight",
    "down.bias",
    "mix.weight",
    "mix.bias",
    "up.weight",
    "up.bias",
)
CLEAN_MODE_PREFIX = "clean_mode."
# Each module clean mode adapts in every Conformer block, by its NeMo name, and the transformers weight its adapter
# is folded into.
ADAPTED_MODULES = {
    "self_attn.linear_q": "self_attn.q_proj",
    "self_attn.linear_k": "self_attn.k_proj",
    "self_attn.linear_v": "self_attn.v_proj",
    "self_attn.linear_out": "self_attn.o_proj",
    "self_attn.linear_pos": "self_attn.relative_k_proj",
    "feed_forward1.linear1": "feed_forward1.linear1",
    "feed_forward1.linear2": "feed_forward1.linear2",
    "feed_forward2.linear1": "feed_forward2.linear1",
    "feed_forward2.linear2": "feed_forward2.linear2",
    "conv.pointwise_conv1": "conv.pointwise_conv1",
    "conv.pointwise_conv2": "conv.pointwise_conv2",
}
ADAPTER_KEY = re.compile(r"layers\.(\d+)\.(.+)\.([AB])")
# Clean mode's two decoder vectors, and the transformers tensors fluid_speech.py folds each into.
DECODER_INPUT, JOINT_HIDDEN = "decoder_input", "joint_hidden"
LSTM_INPUT_WEIGHT, LSTM_INPUT_BIAS = "decoder.lstm.weight_ih_l0", "decoder.lstm.bias_ih_l0"
PREDICTOR_PROJECTION_BIAS = "decoder.decoder_projector.bias"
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
    "window": "hann",
    "normalize": "per_feature",
    "log": True,
    "frame_splicing": 1,
    "pad_to": 0,
}
# NeMo's pre-emphasis when its configuration leaves preemph out, as the pinned one does.
NEMO_DEFAULT_PREEMPHASIS = 0.97


def read_nemo(path: Path, directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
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


def check_config(nemo_config: dict[str, Any], config: Any, extractor: dict[str, Any]) -> None:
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
            f"config.json and {PROCESSOR_FILE} differ from {NEMO_CONFIG} as (NeMo, transformers): {differing}, "
            f"subsampling {encoder['subsampling']!r} where dw_striding was expected"
        )


def split_checkpoint(tensors: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The Parakeet TDT tensors under transformers' names, the frame cleaner's tensors, and clean mode's adapter
    without its name prefix."""
    adapter = {
        name.removeprefix(CLEAN_MODE_PREFIX): tensor
        for name, tensor in tensors.items()
        if name.startswith(CLEAN_MODE_PREFIX)
    }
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

    return state_dict, frame_cleaner, adapter


def hf_name(name: str) -> str:
    for pattern, replacement in {**NEMO_TO_HF_WEIGHT_MAPPING, **NEMO_TDT_WEIGHT_MAPPING}.items():
        name = re.sub(pattern, replacement, name)

    return name


def check_state_dict(state_dict: dict[str, Any], config: Any) -> None:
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


def fold_clean_mode(
    state_dict: dict[str, Any], adapter: dict[str, Any], clean_mode: dict[str, Any], num_layers: int
) -> dict[str, Any]:
    """The weights with clean mode folded in, as fluid_speech.fold_clean_mode adds it, summed in float64."""
    rank = int(clean_mode["rank"])
    scale = float(clean_mode["alpha"]) / rank
    folded = dict(state_dict)

    def add(name: str, delta: Any) -> None:
        tensor = state_dict[name]
        folded[name] = (tensor.double() + delta.view(tensor.shape)).to(tensor.dtype)

    for weight, (a, b) in adapter_targets(adapter, state_dict, rank, num_layers).items():
        add(weight, scale * (adapter[b].double() @ adapter[a].double()))

    add(LSTM_INPUT_BIAS, state_dict[LSTM_INPUT_WEIGHT].double() @ adapter[DECODER_INPUT].double())
    add(PREDICTOR_PROJECTION_BIAS, adapter[JOINT_HIDDEN].double())

    return folded


def adapter_targets(
    adapter: dict[str, Any], state_dict: dict[str, Any], rank: int, num_layers: int
) -> dict[str, tuple[str, str]]:
    """The transformers weight each A and B pair of clean mode's adapter folds into, after checking that the adapter
    holds a rank-`rank` pair for each adapted module of every block and the two decoder vectors, at their shapes."""
    expected_count = 2 * num_layers * len(ADAPTED_MODULES) + 2
    if len(adapter) != expected_count or not {DECODER_INPUT, JOINT_HIDDEN} <= set(adapter):
        raise ValueError(
            f"Expected {expected_count} clean mode tensors, an A and B pair for {len(ADAPTED_MODULES)} modules in "
            f"each of {num_layers} blocks with {DECODER_INPUT} and {JOINT_HIDDEN}, found {len(adapter)}"
        )

    targets = {}
    for name in sorted(set(adapter) - {DECODER_INPUT, JOINT_HIDDEN}):
        match = ADAPTER_KEY.fullmatch(name)
        if match is None or match[2] not in ADAPTED_MODULES or int(match[1]) >= num_layers:
            raise ValueError(
                f"The clean mode tensor {CLEAN_MODE_PREFIX}{name} adapts no known weight; expected "
                f"layers.<0 to {num_layers - 1}>.<module>.<A or B> with a module of {sorted(ADAPTED_MODULES)}"
            )
        layer, module, factor = match.groups()
        targets.setdefault(f"encoder.layers.{layer}.{ADAPTED_MODULES[module]}.weight", {})[factor] = name

    found, expected = {}, {}
    for weight, factors in targets.items():
        outputs, inputs = state_dict[weight].shape[0], math.prod(state_dict[weight].shape[1:])
        found[weight] = (list(adapter[factors["A"]].shape), list(adapter[factors["B"]].shape))
        expected[weight] = ([rank, inputs], [outputs, rank])

    found[DECODER_INPUT] = list(adapter[DECODER_INPUT].shape)
    expected[DECODER_INPUT] = [state_dict[LSTM_INPUT_WEIGHT].shape[1]]
    found[JOINT_HIDDEN] = list(adapter[JOINT_HIDDEN].shape)
    expected[JOINT_HIDDEN] = list(state_dict[PREDICTOR_PROJECTION_BIAS].shape)
    differing = {name: (found[name], shape) for name, shape in expected.items() if found[name] != shape}
    if differing:
        raise ValueError(f"Clean mode tensor shapes differ as (found, expected with rank {rank}): {differing}")

    return {weight: (factors["A"], factors["B"]) for weight, factors in targets.items()}


def check_frame_cleaner(frame_cleaner: dict[str, Any], spec: dict[str, Any], hidden_size: int) -> None:
    """Check that the frame cleaner's tensors have the sizes NeMo's fluid_speech configuration declares."""
    dim, kernel_size = spec["insert_dim"], spec["insert_kernel"]
    expected = {
        "ln.weight": [hidden_size],
        "ln.bias": [hidden_size],
        "down.weight": [dim, hidden_size],
        "down.bias": [dim],
        "mix.weight": [dim, 1, kernel_size],
        "mix.bias": [dim],
        "up.weight": [hidden_size, dim],
        "up.bias": [hidden_size],
    }
    found = {name: list(tensor.shape) for name, tensor in frame_cleaner.items()}
    # fluid_speech.py runs the block on the subsampling's output, before the first Conformer block.
    if spec["insert"] != "pre" or found != expected:
        raise ValueError(
            f"Expected the frame cleaner after the subsampling with the shapes {expected}, "
            f"found insert {spec['insert']!r} and {found}"
        )


def check_nemo_frontend(tensors: dict[str, Any], frontend: dict[str, Any], atol: float) -> None:
    """Check that NeMo's own log-mel filters and window equal the frontend arrays the conversion publishes."""
    import torch

    for nemo, name in NEMO_FRONTEND_TENSORS.items():
        tensor, expected = tensors[nemo], frontend[name]
        # NeMo stores its filters as [1, mel bins, FFT bins], frontend_arrays as [mel bins, FFT bins].
        if tensor.numel() != expected.numel() or not torch.allclose(
            tensor.reshape(expected.shape).double(), expected.double(), rtol=0, atol=atol
        ):
            raise ValueError(
                f"NeMo's {nemo} {list(tensor.shape)} differs from the published {name} {list(expected.shape)} by more "
                f"than {atol}"
            )


def log_mel(audio: np.ndarray, frontend: dict[str, Any], extractor: Any) -> np.ndarray:
    """The extractor's normalized log-mel features of one recording, from the frontend arrays alone."""
    filters, window = frontend["mel_filters"].numpy(), frontend["window"].numpy()
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(extractor.preemphasis) * audio[:-1]))
    padded = np.pad(emphasized, extractor.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, extractor.n_fft)[:: extractor.hop_length]
    spectrum = np.fft.rfft(frames * np.pad(window, (extractor.n_fft - extractor.win_length) // 2), axis=-1)
    features = np.log((np.abs(spectrum) ** 2) @ filters.T + 2.0**-24)[: len(audio) // extractor.hop_length]

    return (features - features.mean(axis=0)) / (features.std(axis=0, ddof=1) + 1e-5)


def compare_encoder(
    graph: Path, model: Any, cleaner: Any, window: Window, seeds: range, *, atol: float, rtol: float, threads: int
) -> float:
    """Compare the exported encoder with the upstream model on one seeded window per seed; the largest difference."""
    encoder = session(graph, threads)
    largest = 0.0
    for seed, valid in zip(seeds, parity_windows(window), strict=True):
        features = np.random.default_rng(seed).normal(size=(1, window.mel_frames, MEL_BINS)).astype(np.float32)
        features[:, valid:] = 0
        masks, bias = padding_inputs(window, valid)
        rows = math.ceil(valid / SUBSAMPLING_STRIDES[-1])

        expected = upstream_encoded(model, cleaner, features[:, :valid])
        (actual,) = encoder.run([OUTPUT], dict(zip(INPUTS, (features[:, None], masks, bias), strict=True)))

        # The decoder reads only the rows that hold audio.
        np.testing.assert_allclose(actual[:, :rows], expected, atol=atol, rtol=rtol)
        largest = max(largest, float(np.max(np.abs(actual[:, :rows] - expected))))

    return largest


def upstream_encoded(model: Any, cleaner: Any, features: np.ndarray) -> np.ndarray:
    """The upstream encoder's output for the log-mel frames `features` alone, without padding.

    Upstream's frame cleaner `cleaner` runs as fluid_speech.py attaches it to NeMo's subsampling: a forward hook,
    here on transformers' subsampling, that replaces the subsampling's output with the cleaner's. The output
    therefore depends on none of the export's rewrites.
    """
    import torch

    hook = model.encoder.subsampling.register_forward_hook(lambda module, inputs, output: cleaner(output))
    try:
        with torch.inference_mode():
            return model.get_audio_features(torch.from_numpy(features)).pooler_output.numpy()
    finally:
        hook.remove()


def parity_windows(window: Window) -> list[int]:
    """Valid log-mel frames of each seeded window: a full one, a recording's first one, and one that ends
    between two encoder rows."""
    first = (window.chunk_seconds + window.right_seconds) * SAMPLE_RATE // HOP_LENGTH
    return [window.mel_frames, first, first - SUBSAMPLING_STRIDES[-1] // 2 - 1]


def compare_decoder(graphs: dict[str, Path], model: Any, seed: int, *, atol: float, rtol: float, threads: int) -> None:
    """Compare one decoder step of the exported predictor and joiner with the upstream model on seeded inputs."""
    import torch

    rng = np.random.default_rng(seed)
    shapes = decoder_shapes(model)
    token = rng.integers(0, model.config.vocab_size, size=(1, 1))
    state = np.zeros(shapes["predictor"]["hidden"], np.float32)
    frame = rng.normal(size=shapes["joiner"]["encoder_frame"]).astype(np.float32)

    with torch.inference_mode():
        # Without a cache the upstream predictor starts from the zero state.
        prediction = model.decoder(torch.from_numpy(token))
        logits = model.joint(prediction, torch.from_numpy(frame)).numpy()

    predictor_inputs = dict(zip(PREDICTOR_INPUTS, (token, state, state), strict=True))
    (predicted,) = session(graphs["predictor"], threads).run(["prediction"], predictor_inputs)
    np.testing.assert_allclose(predicted, prediction.numpy(), atol=atol, rtol=rtol)

    joiner_inputs = dict(zip(JOINER_INPUTS, (frame, predicted), strict=True))
    heads = session(graphs["joiner"], threads).run(None, joiner_inputs)
    np.testing.assert_allclose(np.concatenate(heads, axis=-1), logits, atol=atol, rtol=rtol)


def session(path: Path, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # The check measures each graph as written, without ONNX Runtime's own rewrites.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def frontend_arrays(extractor: Any) -> dict[str, Any]:
    """The mel filters and the analysis window the upstream feature extractor applies, as float32 tensors."""
    import torch

    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).contiguous(),
        # The extractor builds this window inside each call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32),
    }


def write_application_files(fetched_dir: Path, frontend: dict[str, Any], converted_dir: Path) -> None:
    """Write upstream's tokenizer and processor configuration as they are, and the log-mel frontend arrays."""
    for name in (TOKENIZER_FILE, PROCESSOR_FILE):
        shutil.copyfile(fetched_dir / name, converted_dir / name)

    np.savez(converted_dir / FRONTEND_FILE, **{name: array.numpy() for name, array in frontend.items()})


def publish_outputs(converted_dir: Path, output_dir: Path, declared_outputs: Sequence[str]) -> None:
    """Move every declared conversion output, and the encoder's external weights, into a new output_dir."""
    names = [*declared_outputs, ENCODER_WEIGHTS_FILE]
    missing = [name for name in names if not (converted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the conversion did not write {', '.join(missing)} in {converted_dir}")

    output_dir.mkdir()
    for name in names:
        (converted_dir / name).rename(output_dir / name)
