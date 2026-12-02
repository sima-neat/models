"""SlowFast R50 4x16: the 3D reference network and its frame-unrolled 2D form."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    ALPHA, FAST_FRAMES, FAST_PACK, FAST_POOL_CHANNELS, FUSION_KERNEL, FUSION_OUT_T, NUM_CLASSES,
    POOL_CHANNELS, SLOW_INDEX, SLOW_POOL_CHANNELS,
)


# ---------------------------------------------------------------------------
# SlowFast R50 4x16. Module names match c2_model_loading.py.
# ---------------------------------------------------------------------------

class ResNetBasicStem(nn.Module):
    def __init__(self, dim_in, dim_out, kernel, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(
            dim_in, dim_out, kernel_size=kernel, stride=stride, padding=padding, bias=False,
        )
        self.bn = nn.BatchNorm3d(dim_out)
        self.relu = nn.ReLU(inplace=False)
        self.pool_layer = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

    def forward(self, x):
        return self.pool_layer(self.relu(self.bn(self.conv(x))))


class VideoModelStem(nn.Module):
    def __init__(self, dim_in, dim_out, kernel, stride, padding):
        super().__init__()
        self.num_pathways = len(dim_in)
        for pathway in range(self.num_pathways):
            self.add_module(
                f"pathway{pathway}_stem",
                ResNetBasicStem(
                    dim_in[pathway], dim_out[pathway],
                    kernel[pathway], stride[pathway], padding[pathway],
                ),
            )

    def forward(self, xs):
        return [getattr(self, f"pathway{i}_stem")(xs[i]) for i in range(self.num_pathways)]


class Bottleneck(nn.Module):
    """Tx1x1, 1x3x3, 1x1x1. Spatial stride sits on the 3x3 (STRIDE_1X1 is false)."""

    def __init__(self, dim_in, dim_out, dim_inner, temp_kernel, stride):
        super().__init__()
        self.a = nn.Conv3d(
            dim_in, dim_inner,
            kernel_size=(temp_kernel, 1, 1),
            padding=(temp_kernel // 2, 0, 0),
            bias=False,
        )
        self.a_bn = nn.BatchNorm3d(dim_inner)
        self.a_relu = nn.ReLU(inplace=False)
        self.b = nn.Conv3d(
            dim_inner, dim_inner,
            kernel_size=(1, 3, 3),
            stride=(1, stride, stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.b_bn = nn.BatchNorm3d(dim_inner)
        self.b_relu = nn.ReLU(inplace=False)
        self.c = nn.Conv3d(dim_inner, dim_out, kernel_size=1, bias=False)
        self.c_bn = nn.BatchNorm3d(dim_out)

    def forward(self, x):
        x = self.a_relu(self.a_bn(self.a(x)))
        x = self.b_relu(self.b_bn(self.b(x)))
        return self.c_bn(self.c(x))


class ResBlock(nn.Module):
    def __init__(self, dim_in, dim_out, dim_inner, temp_kernel, stride):
        super().__init__()
        if dim_in != dim_out or stride != 1:
            self.branch1 = nn.Conv3d(
                dim_in, dim_out, kernel_size=1, stride=(1, stride, stride), bias=False,
            )
            self.branch1_bn = nn.BatchNorm3d(dim_out)
        self.branch2 = Bottleneck(dim_in, dim_out, dim_inner, temp_kernel, stride)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        residual = self.branch2(x)
        if hasattr(self, "branch1"):
            x = self.branch1_bn(self.branch1(x)) + residual
        else:
            x = x + residual
        return self.relu(x)


class ResStage(nn.Module):
    def __init__(self, dim_in, dim_out, dim_inner, kernels, stride, blocks):
        super().__init__()
        self.blocks = blocks
        self.num_pathways = 2
        for pathway in range(self.num_pathways):
            for index in range(blocks):
                self.add_module(
                    f"pathway{pathway}_res{index}",
                    ResBlock(
                        dim_in[pathway] if index == 0 else dim_out[pathway],
                        dim_out[pathway],
                        dim_inner[pathway],
                        kernels[pathway][index],
                        stride[pathway] if index == 0 else 1,
                    ),
                )

    def forward(self, xs):
        outputs = []
        for pathway in range(self.num_pathways):
            x = xs[pathway]
            for index in range(self.blocks):
                x = getattr(self, f"pathway{pathway}_res{index}")(x)
            outputs.append(x)
        return outputs


class FuseFastToSlow(nn.Module):
    """Time-strided fusion, written as stride-1 convolutions.

    The checkpoint convolution is kernel ``(5, 1, 1)``, stride ``(8, 1, 1)``,
    padding ``(2, 0, 0)``. A temporal stride of 8 is not an MLA stride. Each
    of the four output frames is that same kernel applied to one five-frame
    window of the time-padded clip.
    """

    def __init__(self, dim_in, channel_ratio, kernel, stride, out_t, spatial):
        super().__init__()
        self.kernel = kernel
        self.alpha = stride
        self.out_t = out_t
        self.channels = dim_in
        self.spatial = spatial
        self.conv_f2s = nn.Conv3d(
            dim_in,
            dim_in * channel_ratio,
            kernel_size=(kernel, 1, 1),
            stride=(stride, 1, 1),
            padding=(kernel // 2, 0, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm3d(dim_in * channel_ratio)
        self.relu = nn.ReLU(inplace=False)

    def _conv(self, fast):
        # Constant zeros, not F.pad. F.pad exports a Pad whose shape the
        # importer treats as dynamic, and one dynamic tensor rejects the model.
        pad = self.kernel // 2
        zeros = torch.zeros(
            1, self.channels, pad, self.spatial, self.spatial,
            dtype=fast.dtype, device=fast.device,
        )
        padded = torch.cat((zeros, fast, zeros), dim=2)
        weight = self.conv_f2s.weight
        frames = [
            F.conv3d(padded[:, :, i * self.alpha:i * self.alpha + self.kernel], weight)
            for i in range(self.out_t)
        ]
        return torch.cat(frames, dim=2)

    def forward(self, xs):
        fused = self.relu(self.bn(self._conv(xs[1])))
        return [torch.cat([xs[0], fused], dim=1), xs[1]]


class Head(nn.Module):
    """Global pool, concatenate pathways, 1x1x1 classifier.

    At 224 the official pools are ``4x7x7`` and ``32x7x7``, which cover the
    whole feature map, so a mean is the same pool. The Caffe2 ``pred`` matrix
    ``(400, 2304)`` is the weight of this convolution.
    """

    def __init__(self, channels, num_classes):
        super().__init__()
        self.projection = nn.Conv3d(channels, num_classes, kernel_size=1)

    def forward(self, xs):
        pooled = [x.mean(dim=(2, 3, 4), keepdim=True) for x in xs]
        return self.projection(torch.cat(pooled, dim=1))


def temporal_kernels(basis, blocks, keep):
    expanded = list(basis) * blocks
    return expanded[:keep] + [1] * (blocks - keep)


class SlowFastR50(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1 = VideoModelStem(
            dim_in=[3, 3],
            dim_out=[64, 8],
            kernel=[(1, 7, 7), (5, 7, 7)],
            stride=[(1, 2, 2), (1, 2, 2)],
            padding=[(0, 3, 3), (2, 3, 3)],
        )
        self.s1_fuse = FuseFastToSlow(8, 2, FUSION_KERNEL, ALPHA, FUSION_OUT_T, spatial=56)
        self.s2 = ResStage(
            [80, 8], [256, 32], [64, 8],
            [temporal_kernels([1], 3, 3), temporal_kernels([3], 3, 3)],
            [1, 1], 3,
        )
        self.s2_fuse = FuseFastToSlow(32, 2, FUSION_KERNEL, ALPHA, FUSION_OUT_T, spatial=56)
        self.s3 = ResStage(
            [320, 32], [512, 64], [128, 16],
            [temporal_kernels([1], 4, 4), temporal_kernels([3], 4, 4)],
            [2, 2], 4,
        )
        self.s3_fuse = FuseFastToSlow(64, 2, FUSION_KERNEL, ALPHA, FUSION_OUT_T, spatial=28)
        self.s4 = ResStage(
            [640, 64], [1024, 128], [256, 32],
            [temporal_kernels([3], 6, 6), temporal_kernels([3], 6, 6)],
            [2, 2], 6,
        )
        self.s4_fuse = FuseFastToSlow(128, 2, FUSION_KERNEL, ALPHA, FUSION_OUT_T, spatial=14)
        self.s5 = ResStage(
            [1280, 128], [2048, 256], [512, 64],
            [temporal_kernels([3], 3, 3), temporal_kernels([3], 3, 3)],
            [2, 2], 3,
        )
        self.head = Head(POOL_CHANNELS, NUM_CLASSES)

    def forward(self, slow, fast):
        x = [slow, fast]
        x = self.s1(x)
        x = self.s1_fuse(x)
        x = self.s2(x)
        x = self.s2_fuse(x)
        x = self.s3(x)
        x = self.s3_fuse(x)
        x = self.s4(x)
        x = self.s4_fuse(x)
        x = self.s5(x)
        return self.head(x)


def check_rewrites(model):
    """The stride-1 fusion and the global mean match the official operators."""
    for name in ("s1_fuse", "s2_fuse", "s3_fuse", "s4_fuse"):
        fusion = getattr(model, name)
        channels = fusion.conv_f2s.weight.shape[1]
        clip = torch.randn(1, channels, FAST_FRAMES, fusion.spatial, fusion.spatial)
        with torch.no_grad():
            reference = F.conv3d(
                clip, fusion.conv_f2s.weight,
                stride=(ALPHA, 1, 1), padding=(FUSION_KERNEL // 2, 0, 0),
            )
            rewritten = fusion._conv(clip)
        if reference.shape[2] != FUSION_OUT_T:
            raise RuntimeError(f"{name} reference temporal length is {reference.shape[2]}, expected {FUSION_OUT_T}")
        if not torch.allclose(reference, rewritten, atol=1e-5, rtol=1e-5):
            diff = (reference - rewritten).abs().max().item()
            raise RuntimeError(f"Rewritten fusion diverges on {name} (max |diff| = {diff})")

    for temporal, spatial in ((4, 7), (32, 7)):
        sample = torch.randn(2, 4, temporal, spatial, spatial)
        pooled = F.avg_pool3d(sample, (temporal, spatial, spatial), stride=1)
        reduced = sample.mean(dim=(2, 3, 4), keepdim=True)
        if not torch.allclose(pooled, reduced, atol=1e-5, rtol=1e-5):
            diff = (pooled - reduced).abs().max().item()
            raise RuntimeError(f"Global mean diverges from AvgPool3d (max |diff| = {diff})")


# ---------------------------------------------------------------------------
# Frame-unrolled graph. Frames are (N, C, H, W) images, so every spatial
# operator is an ordinary Conv2d or MaxPool2d at ImageNet sizes. Temporal taps
# concatenate neighbouring frame tensors on channels. Taps that fall outside
# the clip are the temporal zero padding and are dropped. The fast pathway
# packs several frames into one tensor; the only zeros in the graph are the
# off-diagonal weight blocks that keep those frames apart.
# ---------------------------------------------------------------------------

def _fold_bn(weight, bn):
    scale = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    folded = weight * scale.view(-1, *([1] * (weight.dim() - 1)))
    return folded, bn.bias.detach() - bn.running_mean.detach() * scale


class FrameConv(nn.Module):
    """Conv3d (kt x k x k, stride st x s x s, padding kt//2 x k//2 x k//2) with its BN folded in.

    Frames travel in groups: tensor g holds frames ``g*pack .. g*pack+pack-1``
    stacked on channels. Each output group is one Conv2d over the channel
    concat of the input groups its taps reach. Its weight places every
    (output frame, tap) block where that pair meets and is zero elsewhere, so
    frames in one tensor never mix except through a real temporal tap. With
    pack 1 this is one Conv2d per frame over its temporal neighbours.

    When the kernel is also spatial (the fast stem), input frames are never
    concatenated: a concat of full-resolution frames sends the MLA compiler
    into its large-tensor path. Instead each input frame gets one Conv2d per
    output group it reaches, writing its tap into the block of every output
    frame in that group, and the group sums them. Each frame is then read once
    per group instead of once per tap.
    """

    def __init__(self, conv, bn, frames, pack_in=1, pack_out=None):
        super().__init__()
        pack_out = pack_in if pack_out is None else pack_out
        kt, k, _ = conv.kernel_size
        st, s = conv.stride[0], conv.stride[1]
        if (conv.groups != 1 or conv.bias is not None or conv.stride[2] != s
                or tuple(conv.padding) != (kt // 2, k // 2, k // 2)):
            raise ValueError(f"Unsupported Conv3d {conv}")
        centers = list(range(0, frames, st))
        if frames % pack_in or len(centers) % pack_out:
            raise ValueError(f"{frames} frames do not split into packs of {pack_in} -> {pack_out}")
        weight, bias = _fold_bn(conv.weight.detach(), bn)
        out_ch, in_ch = weight.shape[:2]
        half = kt // 2
        self.per_tap = kt > 1 and k > 1
        if self.per_tap and pack_in != 1:
            raise ValueError("Spatio-temporal kernels read one frame per tensor")
        self.plan, index = [], {}
        convs = []

        def add_conv(key, w, b):
            if key not in index:
                conv2d = nn.Conv2d(w.shape[1], w.shape[0], k, stride=s, padding=k // 2, bias=b is not None)
                with torch.no_grad():
                    conv2d.weight.copy_(w)
                    if b is not None:
                        conv2d.bias.copy_(b)
                index[key] = len(convs)
                convs.append(conv2d)
            return index[key]

        if self.per_tap:
            for first_out in range(0, len(centers), pack_out):
                outs = centers[first_out:first_out + pack_out]
                lo, hi = max(0, outs[0] - half), min(frames, outs[-1] + half + 1)
                taps = []
                for f in range(lo, hi):
                    blocks = tuple((p, f - center + half) for p, center in enumerate(outs) if abs(f - center) <= half)
                    w = weight.new_zeros(len(outs) * out_ch, in_ch, k, k)
                    for p, tap in blocks:
                        w[p * out_ch:(p + 1) * out_ch] = weight[:, :, tap]
                    # The first output frame's centre tap always exists and carries the bias.
                    with_bias = f == outs[0]
                    key = ("tap", blocks, len(outs), with_bias)
                    taps.append((f, add_conv(key, w, bias.repeat(len(outs)) if with_bias else None)))
                self.plan.append(taps)
            self.convs = nn.ModuleList(convs)
            return

        for first_out in range(0, len(centers), pack_out):
            outs = centers[first_out:first_out + pack_out]
            lo, hi = max(0, outs[0] - half), min(frames, outs[-1] + half + 1)
            group_lo, group_hi = lo // pack_in, (hi - 1) // pack_in + 1
            blocks = tuple(
                (p, f - group_lo * pack_in, f - center + half)
                for p, center in enumerate(outs)
                for f in range(max(0, center - half), min(frames, center + half + 1))
            )
            w = weight.new_zeros(len(outs) * out_ch, (group_hi - group_lo) * pack_in * in_ch, k, k)
            for p, column, tap in blocks:
                w[p * out_ch:(p + 1) * out_ch, column * in_ch:(column + 1) * in_ch] = weight[:, :, tap]
            key = (blocks, group_hi - group_lo)
            self.plan.append((group_lo, group_hi, add_conv(key, w, bias.repeat(len(outs)))))
        self.convs = nn.ModuleList(convs)

    def forward(self, xs):
        if self.per_tap:
            outs = []
            for taps in self.plan:
                total = None
                for frame, i in taps:
                    y = self.convs[i](xs[frame])
                    total = y if total is None else total + y
                outs.append(total)
            return outs
        return [self.convs[i](xs[lo] if hi - lo == 1 else torch.cat(xs[lo:hi], dim=1))
                for lo, hi, i in self.plan]


def _relu(xs):
    return [F.relu(x) for x in xs]


class FrameResBlock(nn.Module):
    def __init__(self, block, frames, pack):
        super().__init__()
        branch = block.branch2
        self.branch1 = (FrameConv(block.branch1, block.branch1_bn, frames, pack)
                        if hasattr(block, "branch1") else None)
        self.a = FrameConv(branch.a, branch.a_bn, frames, pack)
        self.b = FrameConv(branch.b, branch.b_bn, frames, pack)
        self.c = FrameConv(branch.c, branch.c_bn, frames, pack)

    def forward(self, xs):
        residual = self.c(_relu(self.b(_relu(self.a(xs)))))
        shortcut = self.branch1(xs) if self.branch1 is not None else xs
        return [F.relu(x + r) for x, r in zip(shortcut, residual)]


class FrameFusion(nn.Module):
    """Fast-to-Slow fusion: conv 5x1x1 at temporal stride 8, BN, ReLU, channel concat onto slow."""

    def __init__(self, fuse, frames, pack):
        super().__init__()
        self.conv = FrameConv(fuse.conv_f2s, fuse.bn, frames, pack_in=pack, pack_out=1)

    def forward(self, xs):
        slow, fast = xs
        fused = _relu(self.conv(fast))
        if len(fused) != len(slow):
            raise RuntimeError(f"Fusion made {len(fused)} frames for {len(slow)} slow frames")
        return [[torch.cat([s, f], dim=1) for s, f in zip(slow, fused)], fast]


class FrameHead(nn.Module):
    """Per pathway, one mean over every frame tensor and pixel, then the 1x1 classifier.

    A packed fast tensor pools to ``fast_pack`` copies of the fast channels,
    each the mean over one slot of every group. The fast mean is their
    average, so the classifier repeats the fast weight once per slot, divided
    by the pack.
    """

    def __init__(self, head, fast_pack):
        super().__init__()
        proj = head.projection
        weight = proj.weight.detach()[:, :, 0]
        slow, fast = weight[:, :SLOW_POOL_CHANNELS], weight[:, SLOW_POOL_CHANNELS:]
        if fast.shape[1] != FAST_POOL_CHANNELS:
            raise ValueError(f"Head has {fast.shape[1]} fast channels, expected {FAST_POOL_CHANNELS}")
        weight = torch.cat([slow, (fast / fast_pack).repeat(1, fast_pack, 1, 1)], dim=1)
        self.projection = nn.Conv2d(weight.shape[1], proj.out_channels, 1)
        with torch.no_grad():
            self.projection.weight.copy_(weight)
            self.projection.bias.copy_(proj.bias.detach())

    def forward(self, xs):
        pooled = [torch.cat(frames, dim=2).mean(dim=(2, 3), keepdim=True) for frames in xs]
        return self.projection(torch.cat(pooled, dim=1))


class SlowFastFrames(nn.Module):
    """SlowFast R50 4x16 with every frame as its own image, built from a loaded ``SlowFastR50``.

    Inputs: the 32 fast frames, each (1, 3, 224, 224). The slow pathway reads
    frames ``SLOW_INDEX`` of the same inputs. Output: logits (1, 400, 1, 1).

    From the stem's output on, the fast pathway carries ``fast_pack`` frames
    per tensor on channels (see ``FrameConv``). The slow pathway stays one
    frame per tensor; it is already wide enough for the MLA.
    """

    def __init__(self, ref: SlowFastR50, fast_pack: int = FAST_PACK):
        super().__init__()
        if FAST_FRAMES % fast_pack:
            raise ValueError(f"FAST_FRAMES={FAST_FRAMES} is not a multiple of fast_pack={fast_pack}")
        self.fast_pack = fast_pack
        self.frames = (len(SLOW_INDEX), FAST_FRAMES)
        self.packs = (1, fast_pack)
        stems = (ref.s1.pathway0_stem, ref.s1.pathway1_stem)
        self.stems = nn.ModuleList(FrameConv(stem.conv, stem.bn, t, pack_out=pack)
                                   for stem, t, pack in zip(stems, self.frames, self.packs))
        self.fuses = nn.ModuleList(FrameFusion(getattr(ref, f"s{i}_fuse"), FAST_FRAMES, fast_pack)
                                   for i in range(1, 5))
        self.stages = nn.ModuleList()
        for index in range(2, 6):
            stage = getattr(ref, f"s{index}")
            self.stages.append(nn.ModuleList(
                nn.Sequential(*[FrameResBlock(getattr(stage, f"pathway{p}_res{b}"), t, pack)
                                for b in range(stage.blocks)])
                for p, (t, pack) in enumerate(zip(self.frames, self.packs))))
        self.head = FrameHead(ref.head, fast_pack)

    def forward(self, *frames):
        if len(frames) != FAST_FRAMES:
            raise ValueError(f"Expected {FAST_FRAMES} frames, got {len(frames)}")
        pathways = ([frames[t] for t in SLOW_INDEX], list(frames))
        xs = [[F.max_pool2d(F.relu(x), 3, stride=2, padding=1) for x in stem(group)]
              for stem, group in zip(self.stems, pathways)]
        for fuse, stage in zip(self.fuses, self.stages):
            xs = fuse(xs)
            xs = [stage[i](x) for i, x in enumerate(xs)]
        return self.head(xs)
