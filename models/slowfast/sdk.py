"""Model SDK glue: compiler PATH, SDK imports, quantization settings, placement, and validation."""

import os
import re
import sys
from pathlib import Path

from config import LOGITS_NAME, restore_logging
from data import as_logits, clip_from_path, cosine_snr, runtime_inputs, topk


def compiler_bindir() -> Path:
    # Do not resolve(): the venv interpreter is a symlink to /usr/bin/python3.12.
    return Path(sys.executable).absolute().parent


def ensure_compiler_path() -> None:
    """Keep mla-masm visible. The Model SDK resets PATH while quantizing."""
    masm = compiler_bindir() / "mla-masm"
    if not masm.is_file():
        return
    os.environ["PATH"] = str(masm.parent) + os.pathsep + os.environ.get("PATH", "")
    _patch_masm_subprocess(masm)


def _patch_masm_subprocess(masm: Path) -> None:
    """Rewrite mla-masm launches to the venv binary even if PATH was replaced."""
    import subprocess

    if getattr(subprocess, "_slowfast_masm_patched", False):
        return

    def rewrite(args):
        if isinstance(args, (list, tuple)) and args and Path(str(args[0])).name == "mla-masm":
            return [str(masm), *list(args)[1:]]
        if isinstance(args, str) and args.split()[:1] == ["mla-masm"]:
            return str(masm) + args[len("mla-masm"):]
        return args

    def with_path(env):
        if env is None:
            return None
        env = dict(env)
        env["PATH"] = str(masm.parent) + os.pathsep + env.get("PATH", "")
        return env

    real_popen = subprocess.Popen

    def popen(args, *pos, **kwargs):
        kwargs["env"] = with_path(kwargs.get("env"))
        return real_popen(rewrite(args), *pos, **kwargs)

    subprocess.Popen = popen
    real_execvp = os.execvp

    def execvp(file, args):
        if Path(str(file)).name == "mla-masm":
            file = str(masm)
            args = [str(masm), *list(args)[1:]]
        return real_execvp(file, args)

    os.execvp = execvp
    real_execvpe = os.execvpe

    def execvpe(file, args, env):
        if Path(str(file)).name == "mla-masm":
            file = str(masm)
            args = [str(masm), *list(args)[1:]]
        env = dict(env)
        env["PATH"] = str(masm.parent) + os.pathsep + env.get("PATH", "")
        return real_execvpe(file, args, env)

    os.execvpe = execvpe
    subprocess._slowfast_masm_patched = True


def import_sdk():
    import afe.apis.defines as afe_defines
    from afe.apis.defines import (
        CalibrationMethod,
        QuantizationParams,
        TensorDRAMLayout,
        TensorTessellateParameters,
        bfloat16_scheme,
        gen2_target,
        quantization_scheme,
    )
    from afe.apis.loaded_net import load_model
    from afe.core.utils import convert_data_generator_to_iterable
    from afe.ir.node import node_is_tuple
    from afe.ir.tensor_type import ScalarType
    from afe.load.importers.general_importer import onnx_source
    from sima_utils.data.data_generator import DataGenerator

    restore_logging()
    return {
        "afe_defines": afe_defines,
        "CalibrationMethod": CalibrationMethod,
        "QuantizationParams": QuantizationParams,
        "TensorDRAMLayout": TensorDRAMLayout,
        "TensorTessellateParameters": TensorTessellateParameters,
        "bfloat16_scheme": bfloat16_scheme,
        "gen2_target": gen2_target,
        "quantization_scheme": quantization_scheme,
        "load_model": load_model,
        "convert_data_generator_to_iterable": convert_data_generator_to_iterable,
        "node_is_tuple": node_is_tuple,
        "ScalarType": ScalarType,
        "onnx_source": onnx_source,
        "DataGenerator": DataGenerator,
    }


def mla_tessellate_params(quant_model, sdk):
    """Map every MLA input to HWC and every MLA output to HWC16 (direct MLA)."""
    in_tess = sdk["TensorTessellateParameters"](
        tile_shape=(0, 0, 0, 0), enable_mla=True, dram_layout=sdk["TensorDRAMLayout"].HWC)
    out_tess = sdk["TensorTessellateParameters"](
        tile_shape=(0, 0, 0, 0), enable_mla=True, dram_layout=sdk["TensorDRAMLayout"].HWC16)
    params = {}
    mla_nodes = [node for name, node in quant_model._net.nodes.items() if re.fullmatch(r"MLA_\d+", name)]
    if not mla_nodes:
        raise RuntimeError("No MLA subgraph found in the quantized model")
    for mla in mla_nodes:
        params.update({name: in_tess for name in mla.input_names})
        out_node = mla.ir.nodes[mla.ir.output_node_name]
        out_names = out_node.input_node_names if sdk["node_is_tuple"](out_node) else [out_node.name]
        for name in out_names:
            params[f"{name}_output"] = out_tess
    return params


def placement(sdk_net) -> tuple:
    """MLA and A65 (APU) segment names after quantization. Their sources are in the mla_checkers warnings."""
    names = list(sdk_net._net.nodes)
    return ([name for name in names if re.fullmatch(r"MLA_\d+", name)],
            [name for name in names if re.fullmatch(r"APU_\d+", name)])


def quant_config(sdk, precision: str, method: str):
    calibration = sdk["CalibrationMethod"].from_str(method)
    if precision == "bf16":
        return sdk["QuantizationParams"](
            calibration_method=calibration,
            activation_quantization_scheme=sdk["bfloat16_scheme"](),
            weight_quantization_scheme=sdk["bfloat16_scheme"](),
        )
    if precision == "w8a16":
        # INT16 activations are rejected by the SDK. bfloat16 is its 16-bit activation type.
        return sdk["QuantizationParams"](
            calibration_method=calibration,
            activation_quantization_scheme=sdk["bfloat16_scheme"](),
            weight_quantization_scheme=sdk["quantization_scheme"](asymmetric=False, per_channel=True, bits=8),
        )
    return sdk["QuantizationParams"](
        calibration_method=calibration,
        activation_quantization_scheme=sdk["quantization_scheme"](asymmetric=True, per_channel=False, bits=8),
        weight_quantization_scheme=sdk["quantization_scheme"](asymmetric=False, per_channel=True, bits=8),
    )


def validate(sdk_net, onnx_path: Path, media_path: Path, output_dir: Path, layout: str, labels) -> None:
    import onnxruntime as ort

    _, fast = clip_from_path(media_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_inputs = runtime_inputs(fast[None], "nchw")
    reference = as_logits(session.run([LOGITS_NAME], onnx_inputs)[0])
    quantized_out = sdk_net.execute(inputs=runtime_inputs(fast[None], layout))
    if isinstance(quantized_out, (list, tuple)):
        quantized_out = quantized_out[0]
    quantized = as_logits(quantized_out)
    cosine, snr = cosine_snr(reference, quantized)
    print(f"Logit fidelity (quantized vs FP32 ONNX): cosine={cosine:.5f}  SNR={snr:6.2f} dB", flush=True)
    for label, tensor in (("FP32 ONNX", reference), ("Quantized", quantized)):
        print(f"{label} top-5 on {media_path.name}:", flush=True)
        for row in topk(tensor, labels):
            print(f"  {row}", flush=True)
        if label == "Quantized":
            out_path = output_dir / f"{media_path.stem}_quantized_topk.txt"
            out_path.write_text("\n".join(topk(tensor, labels)) + "\n")
            print(f"Top-5 written to: {out_path}", flush=True)
