"""Build SuperGlue outdoor's matcher for the MLA from the pinned checkpoint and export it.

The rebuilt matcher runs the keypoint encoder, the attentional GNN and the final projection of one image pair as
4D, batch-one operations on [1, C, 1, N] tensors, and returns the Sinkhorn couplings: the descriptor scores bordered
by the learned dustbin score. The application runs the Sinkhorn iterations and match extraction on the CPU.

convert.py calls prepare_model on the fetched checkpoint and checks the export against transformers' own layers.
compile.py compiles the published ONNX, and quantize.py marks a mixed build's BF16 regions.
"""

from model_registry.dependencies import onnx_opset_version
from utils import surgery_helpers as graph

# transformers' SuperGlueConfig default, which convert.py checks the exported couplings under.
SINKHORN_ITERATIONS = 100
KEYPOINTS = 512
DESCRIPTOR_SIZE = 256
# SuperGlueConfig of magic-leap-community/superglue_outdoor, written out so surgery needs only the weights.
CONFIG = {
    "hidden_size": DESCRIPTOR_SIZE,
    "keypoint_encoder_sizes": [32, 64, 128, 256],
    "gnn_layers_types": ["self", "cross"] * 9,
    "num_attention_heads": 4,
    "sinkhorn_iterations": SINKHORN_ITERATIONS,
    "matching_threshold": 0.0,
}
# Each image's keypoints run as the W axis of a [1, C, 1, N] tensor, so every layer is a 4D, batch-one MLA operation.
# A Neat tensor input is channels-last: the application passes [N, 2], [N] and [N, 256] arrays.
INPUTS = {
    "keypoints0": [1, 2, 1, KEYPOINTS],
    "scores0": [1, 1, 1, KEYPOINTS],
    "descriptors0": [1, DESCRIPTOR_SIZE, 1, KEYPOINTS],
    "keypoints1": [1, 2, 1, KEYPOINTS],
    "scores1": [1, 1, 1, KEYPOINTS],
    "descriptors1": [1, DESCRIPTOR_SIZE, 1, KEYPOINTS],
}
# couplings[0, j, 0, i] scores image-0 keypoint i against image-1 keypoint j. Index KEYPOINTS is the dustbin.
OUTPUT = {"couplings": [1, KEYPOINTS + 1, 1, KEYPOINTS + 1]}


def prepare_model(checkpoint, output_dir):
    """Export the rebuilt matcher of the checkpoint to model.onnx in output_dir; return its path."""
    import torch

    torch.set_num_threads(4)
    output_graph = output_dir / "model.onnx"
    matcher = build_matcher(load_superglue(checkpoint))
    torch.onnx.export(
        matcher,
        tuple(torch.zeros(shape) for shape in INPUTS.values()),
        str(output_graph),
        input_names=list(INPUTS),
        output_names=list(OUTPUT),
        opset_version=onnx_opset_version(),
        do_constant_folding=True,
        dynamo=False,
    )
    graph.fold_constants(output_graph)

    return output_graph


def load_superglue(checkpoint):
    """Return transformers' SuperGlue with the checkpoint's weights."""
    from safetensors.torch import load_file
    from transformers import SuperGlueConfig, SuperGlueForKeypointMatching

    model = SuperGlueForKeypointMatching(SuperGlueConfig(**CONFIG))
    model.load_state_dict(load_file(str(checkpoint)), strict=True)
    return model.eval()


def build_matcher(model):
    """Return the matcher with every layer as a 4D, batch-one operation on [1, C, 1, N] tensors.

    Linear layers become 1x1 convolutions with their BatchNorm folded in, and each attention runs per head as
    [1, 64, heads, N] Einsums with the softmax over keys on axis 1, the layout RF-DETR's decoder uses on the MLA.
    """
    import torch

    heads = CONFIG["num_attention_heads"]
    head_size = DESCRIPTOR_SIZE // heads

    def conv(linear, norm=None, scale=1.0):
        weight, bias = linear.weight.detach().clone(), linear.bias.detach().clone()
        if norm is not None:
            factor = norm.weight.detach() / torch.sqrt(norm.running_var.detach() + norm.eps)
            weight, bias = weight * factor[:, None], (bias - norm.running_mean.detach()) * factor + norm.bias.detach()
        layer = torch.nn.Conv2d(weight.shape[1], weight.shape[0], 1)
        layer.weight.data = (weight * scale)[:, :, None, None]
        layer.bias.data = bias * scale
        return layer

    def perceptron(layers):
        """An MLP of SuperGlueMultiLayerPerceptron blocks ending in a Linear, as 1x1 convolutions."""
        blocks = []
        for layer in layers[:-1]:
            blocks += [conv(layer.linear, layer.batch_norm), torch.nn.ReLU()]
        return torch.nn.Sequential(*blocks, conv(layers[-1]))

    class Attention(torch.nn.Module):
        def __init__(self, attention):
            super().__init__()
            self.query = conv(attention.self.query, scale=head_size**-0.5)
            self.key = conv(attention.self.key)
            self.value = conv(attention.self.value)
            self.output = conv(attention.output.dense)

        @staticmethod
        def split(tensor):
            # [1, heads*64, 1, N] -> [1, 64, heads, N]. Channel h*64+d is head h, as transformers splits heads.
            return tensor.reshape(1, heads, head_size, KEYPOINTS).transpose(1, 2)

        def forward(self, hidden, source):
            query = self.split(self.query(hidden))
            key, value = self.split(self.key(source)), self.split(self.value(source))
            scores = torch.einsum("nchw,nchq->nqhw", query, key)
            probabilities = torch.softmax(scores, dim=1)
            context = torch.einsum("nchw,nqhc->nqhw", probabilities, value)
            merged = torch.cat(torch.split(context, 1, dim=2), dim=1)
            return self.output(merged)

    class Propagation(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.attention = Attention(layer.attention)
            self.mlp = perceptron(layer.mlp)

        def forward(self, hidden, source):
            return self.mlp(torch.cat([hidden, self.attention(hidden, source)], dim=1))

    class Matcher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = perceptron(model.keypoint_encoder.encoder)
            self.layers = torch.nn.ModuleList(Propagation(layer) for layer in model.gnn.layers)
            self.projection = conv(model.final_projection.final_proj, scale=DESCRIPTOR_SIZE**-0.25)
            self.register_buffer("bin_column", model.bin_score.detach().expand(1, KEYPOINTS, 1, 1).clone())
            self.register_buffer("bin_row", model.bin_score.detach().expand(1, 1, 1, KEYPOINTS + 1).clone())

        def forward(self, keypoints0, scores0, descriptors0, keypoints1, scores1, descriptors1):
            hidden0 = descriptors0 + self.encoder(torch.cat([keypoints0, scores0], dim=1))
            hidden1 = descriptors1 + self.encoder(torch.cat([keypoints1, scores1], dim=1))
            for layer, kind in zip(self.layers, CONFIG["gnn_layers_types"]):
                source0, source1 = (hidden1, hidden0) if kind == "cross" else (hidden0, hidden1)
                hidden0, hidden1 = hidden0 + layer(hidden0, source0), hidden1 + layer(hidden1, source1)
            # Both projections carry 256**-0.25, so their product carries SuperGlue's 1/sqrt(256).
            scores = torch.einsum("nchw,nchq->nqhw", self.projection(hidden0), self.projection(hidden1))
            # Image 0's dustbin is the last W column, and image 1's is the last C row.
            return torch.cat([torch.cat([scores, self.bin_column], dim=3), self.bin_row], dim=1)

    return Matcher().eval()
