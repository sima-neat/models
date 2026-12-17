"""One BlueV3 velocity prediction, before the compiler batches the two guidance branches."""

MAX_SEQUENCE_LENGTH = 192
LATENT_CHANNELS = 144
COMPILED_INPUT_SHAPES = {
    "noisy_latent": (1, LATENT_CHANNELS, 1, MAX_SEQUENCE_LENGTH),
    "text_emb": (1, 256, 1, MAX_SEQUENCE_LENGTH),
    "style_ttl": (1, 256, 1, 50),
    "style_key": (1, 256, 1, 50),
    "latent_mask": (1, 1, 1, MAX_SEQUENCE_LENGTH),
    "text_mask": (1, MAX_SEQUENCE_LENGTH, 1, 1),
    "time_sinusoidal": (1, 64, 1, 1),
    "rope_tables": (1, 128, 1, MAX_SEQUENCE_LENGTH),
}
COMPILED_OUTPUT_SHAPES = {"velocity": COMPILED_INPUT_SHAPES["noisy_latent"]}
