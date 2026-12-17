"""Choose the precision of each OpenFlyV2 graph LLiMa compiles: INT8 weights with BF16 activations in the vision
tower, the language model's Gated DeltaNet and attention layers, the action expert and the memory encoder, and BF16
for the rest, the motion prior."""

INT8_PARTS = {"VISION", "LINEAR", "PRE", "CACHE", "POST", "ACTION_EXPERT", "MEMORY_ENCODER"}


def get_layer_configuration(model_properties, layer):
    return {"precision": "A_BF16_W_INT8" if layer["part"] in INT8_PARTS else "BF16"}
