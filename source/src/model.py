"""ResNext-50: modified ResNet-50 for 6-class garbage classification.

Modifications (as required by the assignment):
  1. 20 convolution layers are replaced by multi-scale convolution modules
     (two parallel kernels, e.g. 3x3 + 7x7), and the ReLU of these layers is
     replaced by GELU.
        - 16 x conv2 (the 3x3 conv of every bottleneck): 3x3 + 7x7
        -  4 x conv1 (last block of every stage)       : 1x1 + 3x3
  2. 5 *different* convolution layers are replaced by attention modules
     (CBAM: channel attention + spatial attention). They are conv3 (the 1x1
     expansion conv) of five selected blocks.
  3. The two sets are disjoint; all other layers keep the original ResNet-50
     structure and ReLU.

Total modified layers: 20 + 5 = 25.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

__all__ = [
    "ResNext50",
    "MultiScaleConv",
    "AttnConv",
    "CBAM",
    "build_model",
    "MS_CONV1_BLOCKS",
    "ATTN_CONV3_BLOCKS",
]

# ---------------------------------------------------------------------------
# Layer selection (stage, block_index), blocks are 0-based.
# stage 1..4 corresponds to layer1..layer4 (conv2_x .. conv5_x).
# ---------------------------------------------------------------------------
# 4 conv1 layers (1x1 -> 1x1 + 3x3): last block of each stage.
MS_CONV1_BLOCKS = {(1, 2), (2, 3), (3, 5), (4, 2)}
# Every conv2 (3x3 -> 3x3 + 7x7) is multi-scale: 16 layers.
# 5 attention conv3 layers (CBAM), disjoint from the multi-scale layers.
ATTN_CONV3_BLOCKS = {(2, 0), (2, 2), (3, 1), (3, 4), (4, 1)}

_STAGE_BLOCKS = {1: 3, 2: 4, 3: 6, 4: 3}


def _make_act(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "silu" or name == "swish":
        return nn.SiLU(inplace=True)
    if name == "relu":
        return nn.ReLU(inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class ConvBN(nn.Module):
    """Conv2d + BatchNorm2d (no activation)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class ConvBNReLU(ConvBN):
    """Conv2d + BatchNorm2d + ReLU (standard ResNet layer)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class MultiScaleConv(nn.Module):
    """Multi-scale convolution with two parallel kernel sizes.

    The primary branch keeps the original kernel and the full output width, so
    ImageNet weights transfer without slicing channels.  The second branch uses
    a different kernel size.  Its last convolution is zero-initialised, so the
    layer starts equivalent to the pretrained convolution and then learns how
    much of the second scale to add.

    Modes
    -----
    ``3x3_7x7``: primary 3x3, secondary 1x1 reduction followed by 7x7.
    ``1x1_3x3``: primary 1x1, secondary 3x3.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        mode: str = "3x3_7x7",
        act: str = "gelu",
    ) -> None:
        super().__init__()
        if mode not in ("3x3_7x7", "1x1_3x3"):
            raise ValueError(f"Unknown multi-scale mode: {mode}")
        self.mode = mode
        mid = max(out_channels // 4, 8)

        if mode == "3x3_7x7":
            self.branch_small = nn.Conv2d(
                in_channels, out_channels, 3, stride=stride, padding=1, bias=False
            )
            self.branch_large = nn.Sequential(
                nn.Conv2d(in_channels, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
                nn.Conv2d(mid, out_channels, 7, stride=stride, padding=3, bias=False),
            )
            nn.init.zeros_(self.branch_large[-1].weight)
        else:
            self.branch_small = nn.Conv2d(
                in_channels, out_channels, 1, stride=stride, padding=0, bias=False
            )
            self.branch_large = nn.Conv2d(
                in_channels, out_channels, 3, stride=stride, padding=1, bias=False
            )
            nn.init.zeros_(self.branch_large.weight)

        self.bn = nn.BatchNorm2d(out_channels)
        self.act = _make_act(act)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch_small(x) + self.branch_large(x)
        return self.act(self.bn(out))


class ChannelAttention(nn.Module):
    """CBAM channel attention (avg-pool + max-pool shared MLP)."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(self.avg_pool(x))
        mx = self.mlp(self.max_pool(x))
        return self.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    """CBAM spatial attention (channel avg/max -> 7x7 conv -> sigmoid)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.max(x, dim=1, keepdim=True)[0]
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel + spatial)."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class AttnConv(nn.Module):
    """Convolution layer wrapped with a CBAM attention module.

    Replaces a plain Conv2d + BN layer (attention is applied on its output).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.attn = CBAM(out_channels, reduction)

        # Starts at 0, so the layer is initially the pretrained conv + BN.
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn(self.conv(x))
        return y + self.gamma * (self.attn(y) - y)


class Bottleneck(nn.Module):
    """ResNet-50 bottleneck with optional multi-scale / attention layers.

    torchvision naming is kept: conv1 (1x1 reduce), conv2 (3x3), conv3 (1x1
    expand).  When a layer is multi-scale, its BN and activation are fused
    inside MultiScaleConv (GELU instead of ReLU).
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        width: int,
        stride: int = 1,
        ms_conv1: bool = False,
        ms_conv2: bool = False,
        attn_conv3: bool = False,
        act: str = "gelu",
        attn_reduction: int = 16,
    ) -> None:
        super().__init__()
        out_channels = width * self.expansion

        if ms_conv1:
            self.conv1 = MultiScaleConv(in_channels, width, stride=1, mode="1x1_3x3", act=act)
        else:
            self.conv1 = ConvBNReLU(in_channels, width, 1)

        if ms_conv2:
            self.conv2 = MultiScaleConv(width, width, stride=stride, mode="3x3_7x7", act=act)
        else:
            self.conv2 = ConvBNReLU(width, width, 3, stride=stride, padding=1)

        if attn_conv3:
            self.conv3 = AttnConv(width, out_channels, 1, reduction=attn_reduction)
        else:
            self.conv3 = ConvBN(width, out_channels, 1)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = out + identity
        return self.relu(out)


class ResNext50(nn.Module):
    """ResNet-50 backbone with 20 multi-scale convs and 5 CBAM convs."""

    def __init__(
        self,
        num_classes: int = 6,
        act: str = "gelu",
        attn_reduction: int = 16,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.act_name = act
        self.attn_reduction = attn_reduction

        self.conv1 = ConvBNReLU(3, 64, 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        widths = {1: 64, 2: 128, 3: 256, 4: 512}
        self.layer1 = self._make_layer(widths[1], _STAGE_BLOCKS[1], stride=1, stage=1)
        self.layer2 = self._make_layer(widths[2], _STAGE_BLOCKS[2], stride=2, stage=2)
        self.layer3 = self._make_layer(widths[3], _STAGE_BLOCKS[3], stride=2, stage=3)
        self.layer4 = self._make_layer(widths[4], _STAGE_BLOCKS[4], stride=2, stage=4)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[4] * Bottleneck.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, width: int, blocks: int, stride: int, stage: int) -> nn.Sequential:
        layers: List[nn.Module] = []
        in_channels = 64 if stage == 1 else width * 2  # previous stage output
        for block_idx in range(blocks):
            layers.append(
                Bottleneck(
                    in_channels=in_channels,
                    width=width,
                    stride=stride if block_idx == 0 else 1,
                    ms_conv1=(stage, block_idx) in MS_CONV1_BLOCKS,
                    ms_conv2=True,  # all 16 conv2 layers are multi-scale
                    attn_conv3=(stage, block_idx) in ATTN_CONV3_BLOCKS,
                    act=self.act_name,
                    attn_reduction=self.attn_reduction,
                )
            )
            in_channels = width * Bottleneck.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    # ------------------------------------------------------------------
    # Introspection helpers (used by export_arch.py / smoke_test.py)
    # ------------------------------------------------------------------
    def layer_modifications(self) -> List[Dict[str, object]]:
        """Return one record per modified layer (20 multi-scale + 5 attention)."""
        records: List[Dict[str, object]] = []
        for stage in range(1, 5):
            layer = getattr(self, f"layer{stage}")
            for block_idx, block in enumerate(layer):
                for conv_name in ("conv1", "conv2", "conv3"):
                    module = getattr(block, conv_name)
                    if isinstance(module, MultiScaleConv):
                        kind = "multi_scale"
                        if module.mode == "3x3_7x7":
                            kernels = "3x3 + 1x1->7x7"
                        else:
                            kernels = "1x1 + 1x1->3x3"
                        records.append(
                            {
                                "stage": stage,
                                "block": block_idx,
                                "conv": conv_name,
                                "kind": kind,
                                "structure": kernels,
                                "activation": "GELU",
                                "params": sum(p.numel() for p in module.parameters()),
                            }
                        )
                    elif isinstance(module, AttnConv):
                        records.append(
                            {
                                "stage": stage,
                                "block": block_idx,
                                "conv": conv_name,
                                "kind": "attention",
                                "structure": "CBAM (channel + spatial)",
                                "activation": "ReLU (block output)",
                                "params": sum(p.numel() for p in module.parameters()),
                            }
                        )
        return records


def build_model(num_classes: int = 6, act: str = "gelu", attn_reduction: int = 16,
                pretrained: bool = False) -> ResNext50:
    model = ResNext50(num_classes=num_classes, act=act, attn_reduction=attn_reduction)
    if pretrained:
        load_imagenet_weights(model)
    return model


@torch.no_grad()
def load_imagenet_weights(model: ResNext50) -> None:
    """Load ImageNet ResNet-50 weights into compatible layers.

    Only layers that keep the same shape are copied (stem, conv3, downsample,
    BN statistics).  For a multi-scale layer the small-kernel branch receives
    the corresponding slice of the original kernel; the large-kernel branch is
    zero-initialised (see below).  The classifier is always re-initialised.
    """
    import os
    from pathlib import Path
    from torchvision.models import ResNet50_Weights, resnet50

    # Prefer the bundled local checkpoint so Ascend machines without internet
    # can still initialise from ImageNet weights.
    local = os.environ.get("RESNET50_WEIGHTS", "")
    candidates = [Path(local)] if local else []
    candidates.append(Path(__file__).resolve().parent.parent / "pretrained" / "resnet50-11ad3fa6.pth")
    ref_sd = None
    for cand in candidates:
        if cand and cand.is_file():
            ref_sd = torch.load(cand, map_location="cpu", weights_only=True)
            print(f"loaded local ImageNet weights: {cand}")
            break
    if ref_sd is None:
        ref = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        ref_sd = ref.state_dict()

    def bn_prefix(conv_prefix: str) -> str:
        if conv_prefix == "conv1":
            return "bn1"
        head, tail = conv_prefix.rsplit(".", 1)
        return head + "." + tail.replace("conv", "bn")

    def copy_bn(dst_bn: nn.BatchNorm2d, conv_prefix: str) -> None:
        src = bn_prefix(conv_prefix)
        for key in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
            src_key = f"{src}.{key}"
            dst = getattr(dst_bn, key, None)
            if dst is not None and src_key in ref_sd and ref_sd[src_key].shape == dst.shape:
                dst.copy_(ref_sd[src_key])

    def copy_conv_bn(dst_conv: nn.Conv2d, dst_bn: nn.BatchNorm2d, prefix: str,
                     out_slice=None) -> None:
        w = ref_sd[prefix + ".weight"]
        if out_slice is not None:
            w = w[out_slice]
        if w.shape == dst_conv.weight.shape:
            dst_conv.weight.copy_(w)
        else:
            raise RuntimeError(
                f"shape mismatch for {prefix}: checkpoint {tuple(w.shape)} vs model {tuple(dst_conv.weight.shape)}"
            )
        copy_bn(dst_bn, prefix)

    copy_conv_bn(model.conv1.conv, model.conv1.bn, "conv1")

    for stage in range(1, 5):
        layer = getattr(model, f"layer{stage}")
        for block_idx, block in enumerate(layer):
            ref_prefix = f"layer{stage}.{block_idx}"
            # conv1
            if isinstance(block.conv1, MultiScaleConv):
                copy_conv_bn(block.conv1.branch_small, block.conv1.bn,
                             ref_prefix + ".conv1")
            else:
                copy_conv_bn(block.conv1.conv, block.conv1.bn, ref_prefix + ".conv1")
            # conv2
            if isinstance(block.conv2, MultiScaleConv):
                copy_conv_bn(block.conv2.branch_small, block.conv2.bn,
                             ref_prefix + ".conv2")
            else:
                copy_conv_bn(block.conv2.conv, block.conv2.bn, ref_prefix + ".conv2")
            # conv3
            if isinstance(block.conv3, AttnConv):
                copy_conv_bn(block.conv3.conv, block.conv3.bn, ref_prefix + ".conv3")
            else:
                copy_conv_bn(block.conv3.conv, block.conv3.bn, ref_prefix + ".conv3")
            # downsample
            if block.downsample is not None:
                ds_conv = block.downsample[0]
                ds_bn = block.downsample[1]
                ds_conv.weight.copy_(ref_sd[ref_prefix + ".downsample.0.weight"])
                for key in ("weight", "bias", "running_mean", "running_var"):
                    getattr(ds_bn, key).copy_(ref_sd[f"{ref_prefix}.downsample.1.{key}"])

    # _init_weights() runs before loading and would overwrite the zero init.
    for module in model.modules():
        if isinstance(module, MultiScaleConv):
            last = module.branch_large[-1] if isinstance(module.branch_large, nn.Sequential) else module.branch_large
            nn.init.zeros_(last.weight)

    if 'ref' in locals():
        del ref
