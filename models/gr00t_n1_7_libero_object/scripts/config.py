"""Choose the precision of each GR00T N1.7 graph LLiMa compiles: INT4 weights in the action head's diffusion
transformer blocks; INT8 weights in the vision encoder, the language model's layers, the action head's context
layers and the graphs that produce the diffusion transformer's attention keys and values; BF16 activations in all
of them; and BF16 for the rest, the attention cache and the action head's state and action encoders and decoder."""

# LLiMa's parts: PRE and POST hold the language model's layers, CONTEXT_LAYER the action head's context layers.
INT8_PARTS = {"PRE", "POST", "VISION", "CONTEXT_LAYER", "KV_PRODUCER"}


def get_layer_configuration(model_properties, layer):
    if layer["part"] == "DIT_BLOCK":
        return {"precision": "A_BF16_W_INT4"}
    return {"precision": "A_BF16_W_INT8" if layer["part"] in INT8_PARTS else "BF16"}
