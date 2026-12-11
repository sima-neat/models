"""Choose the precision of each SmolVLA graph LLiMa compiles: INT8 weights with BF16 activations, and BF16 for
the attention cache graph."""


def get_layer_configuration(model_properties, layer):
    if layer["part"] == "CACHE":
        return {"precision": "BF16"}
    return {"precision": "A_BF16_W_INT8"}
