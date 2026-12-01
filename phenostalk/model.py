"""PhenoStalkNet: a lightweight, structure-aware network for wheat main-shoot organ segmentation.

Architecture (see the Methods of the paper):
    * EdgeNeXt-X-Small encoder (ImageNet-pretrained, via segmentation-models-pytorch / timm);
    * all-MLP decoder with pyramid pooling (PPM);
    * high-resolution detail branch (three 3 x 3 convolutions, 48 channels, 1/4 resolution);
    * axial node prior (ANP) module, which aggregates the fused features along the image height
      into a one-dimensional sequence, predicts a node-position profile, adds the axial context
      back to the features as a zero-initialized residual, and adds the node-position logit to the
      logit of the node class;
    * training-only heads: boundary head, node head, and the axial three-class head of ANP.
"""
from __future__ import annotations

from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import NODE_CLASS, NUM_CLASSES

DEFAULT_CONFIG = {
    "encoder": "tu-edgenext_x_small",
    "embed": 128,
    "num_classes": NUM_CLASSES,
    "detail_channels": 48,
}


class DetailBranch(nn.Module):
    """Shallow high-resolution branch: input image -> 48-channel features at 1/4 resolution."""

    def __init__(self, out_ch: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.Conv2d(48, out_ch, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PyramidPooling(nn.Module):
    """PSPNet-style pyramid pooling on the decoder features."""

    def __init__(self, ch: int, scales: tuple[int, ...] = (1, 2, 3, 6)) -> None:
        super().__init__()
        mid = ch // 4
        self.scales = scales
        self.stages = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
            for _ in scales])
        self.fuse = nn.Sequential(nn.Conv2d(ch + mid * len(scales), ch, 1, bias=False),
                                  nn.BatchNorm2d(ch), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        outs = [x]
        for s, stage in zip(self.scales, self.stages):
            p = stage(F.adaptive_avg_pool2d(x, s))
            outs.append(F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False))
        return self.fuse(torch.cat(outs, 1))


class AxialNodePrior(nn.Module):
    """Axial node prior (ANP).

    1. Stem attention: a 1 x 1 convolution normalized along the width within each row.
    2. The attention aggregates the fused feature F into a sequence along the image height.
    3. Phi: depthwise 1-D convolution (k = 7) and dilated 1-D convolution (k = 5, dilation 2),
       each followed by batch normalization and ReLU, gives the axial context.
    4. A node-position head (1-D 1 x 1 convolution) gives the node-position logit; an axial
       three-class head (other / internode / node) is used only for the training loss.
    5. The axial context is broadcast along the width and added back to F through a
       zero-initialized scale gamma; the node-position logit is added to the node-class logit
       through a zero-initialized scalar beta (applied in the decoder).
    """

    def __init__(self, ch: int, n_axial: int = 3) -> None:
        super().__init__()
        self.attn = nn.Conv2d(ch, 1, 1)
        self.seq = nn.Sequential(
            nn.Conv1d(ch, ch, 7, padding=3, groups=ch, bias=False),
            nn.BatchNorm1d(ch), nn.ReLU(inplace=True),
            nn.Conv1d(ch, ch, 5, padding=4, dilation=2, bias=False),
            nn.BatchNorm1d(ch), nn.ReLU(inplace=True),
        )
        self.axial_cls = nn.Conv1d(ch, n_axial, 1)
        self.node_pos = nn.Conv1d(ch, 1, 1)
        self.ctx = nn.Sequential(nn.Conv2d(ch, ch, 1, bias=False), nn.BatchNorm2d(ch))
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.node_beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        a = torch.softmax(self.attn(x).view(b, 1, h, w), dim=3)
        s = self.seq((x * a).sum(dim=3))                       # [B, C, H]
        axial_logit = self.axial_cls(s)                        # [B, 3, H]
        node_pos = self.node_pos(s)                            # [B, 1, H]
        x = x + self.gamma * self.ctx(s.unsqueeze(3).expand(b, c, h, w))
        node_prior = node_pos.unsqueeze(3).expand(b, 1, h, w)  # [B, 1, H, W]
        return x, axial_logit, node_pos, node_prior, self.node_beta


class MLPDecoder(nn.Module):
    """All-MLP decoder + pyramid pooling + detail fusion + ANP + segmentation head."""

    def __init__(self, in_chs: list[int], embed: int, num_classes: int, detail_ch: int) -> None:
        super().__init__()
        self.linears = nn.ModuleList([nn.Conv2d(c, embed, 1) for c in in_chs])
        self.fuse = nn.Sequential(nn.Conv2d(embed * 4, embed, 1, bias=False),
                                  nn.BatchNorm2d(embed), nn.ReLU(inplace=True))
        self.ppm = PyramidPooling(embed)
        self.detail_fuse = nn.Sequential(nn.Conv2d(embed + detail_ch, embed, 3, padding=1, bias=False),
                                         nn.BatchNorm2d(embed), nn.ReLU(inplace=True))
        self.anp = AxialNodePrior(embed)
        self.cls = nn.Conv2d(embed, num_classes, 1)

    def forward(self, feats: list[torch.Tensor], out_size: tuple[int, int], detail: torch.Tensor):
        t = feats[0].shape[2:]
        ups = [F.interpolate(lin(f), size=t, mode="bilinear", align_corners=False) for lin, f in zip(self.linears, feats)]
        fused = self.ppm(self.fuse(torch.cat(ups, 1)))
        if detail.shape[2:] != fused.shape[2:]:
            detail = F.interpolate(detail, size=fused.shape[2:], mode="bilinear", align_corners=False)
        fused = self.detail_fuse(torch.cat([fused, detail], 1))
        fused, axial_logit, axial_node, node_prior, node_beta = self.anp(fused)
        node_prior = F.interpolate(node_prior, size=out_size, mode="bilinear", align_corners=False)
        logit = F.interpolate(self.cls(fused), size=out_size, mode="bilinear", align_corners=False)
        bias = torch.zeros_like(logit)
        bias[:, NODE_CLASS] = node_beta * node_prior[:, 0]
        return logit + bias, fused, axial_logit, axial_node


class BoundaryHead(nn.Module):
    """Training-only head predicting class boundaries (morphological gradient of the mask)."""

    def __init__(self, cin: int, ch: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, 1, 1))

    def forward(self, x: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(self.net(x), size=out_size, mode="bilinear", align_corners=False)


class NodeHead(nn.Module):
    """Training-only binary node head on the highest-resolution encoder features and the fused features."""

    def __init__(self, c_hi: int, c_fuse: int, ch: int = 64) -> None:
        super().__init__()
        self.reduce_hi = nn.Conv2d(c_hi, ch, 1)
        self.net = nn.Sequential(nn.Conv2d(ch + c_fuse, ch, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, 1, 1))

    def forward(self, hi_feat: torch.Tensor, fuse_feat: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        hi = self.reduce_hi(hi_feat)
        f = F.interpolate(fuse_feat, size=hi.shape[2:], mode="bilinear", align_corners=False)
        return F.interpolate(self.net(torch.cat([hi, f], 1)), size=out_size, mode="bilinear", align_corners=False)


class PhenoStalkNet(nn.Module):
    """PhenoStalkNet.

    Args:
        encoder: encoder name in segmentation-models-pytorch (default ``tu-edgenext_x_small``).
        embed: decoder width (128).
        num_classes: number of segmentation classes (8, background included).
        detail_channels: width of the detail branch (48).
        encoder_weights: ``"imagenet"`` for training from the ImageNet-pretrained encoder,
            ``None`` when trained weights are loaded afterwards.
        training_heads: build the boundary and node heads (needed for training only).

    ``forward`` returns a dict with ``seg`` (logits at the input resolution) and, during training,
    ``boundary``, ``node``, ``axial`` (axial three-class logits), and ``axial_node`` (node-position logits).
    """

    def __init__(self, encoder: str = "tu-edgenext_x_small", embed: int = 128, num_classes: int = NUM_CLASSES,
                 detail_channels: int = 48, encoder_weights: str | None = "imagenet", training_heads: bool = True) -> None:
        super().__init__()
        self.encoder = smp.encoders.get_encoder(encoder, in_channels=3, depth=5, weights=encoder_weights)
        self.stage_idx = [2, 3, 4, 5]                    # features at 1/4, 1/8, 1/16, 1/32
        in_chs = [self.encoder.out_channels[i] for i in self.stage_idx]
        self.detail = DetailBranch(detail_channels)
        self.decoder = MLPDecoder(in_chs, embed, num_classes, detail_channels)
        self.training_heads = training_heads
        if training_heads:
            self.boundary_head = BoundaryHead(embed)
            self.node_head = NodeHead(in_chs[0], embed)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, w = x.shape[2:]
        enc = self.encoder(x)
        feats = [enc[i] for i in self.stage_idx]
        seg, fused, axial, axial_node = self.decoder(feats, (h, w), self.detail(x))
        out = {"seg": seg}
        if self.training_heads:
            out["axial"] = axial
            out["axial_node"] = axial_node
            out["boundary"] = self.boundary_head(fused, (h, w))
            out["node"] = self.node_head(feats[0], fused, (h, w))
        return out


TRAINING_ONLY_PREFIXES = ("boundary_head.", "node_head.", "decoder.anp.axial_cls.")


def count_parameters(model: nn.Module, deployment: bool = False) -> int:
    """Parameter count; with ``deployment=True`` the training-only heads are excluded."""
    return sum(p.numel() for n, p in model.named_parameters()
               if not (deployment and n.startswith(TRAINING_ONLY_PREFIXES)))


def load_phenostalknet(weights: str | Path, device: str | torch.device = "cpu",
                       training_heads: bool = False) -> PhenoStalkNet:
    """Build PhenoStalkNet from a released checkpoint (``weights/PhenoStalkNet.pth``) in eval mode."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = {**DEFAULT_CONFIG, **ckpt.get("config", {})}
    model = PhenoStalkNet(encoder=cfg["encoder"], embed=cfg["embed"], num_classes=cfg["num_classes"],
                          detail_channels=cfg["detail_channels"], encoder_weights=None, training_heads=training_heads)
    state = ckpt["state_dict"]
    if not training_heads:
        state = {k: v for k, v in state.items() if not k.startswith(("boundary_head.", "node_head."))}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
