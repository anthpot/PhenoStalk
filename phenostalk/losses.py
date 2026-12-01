"""Training loss of PhenoStalkNet.

L = L_seg + 0.5 L_boundary + 1.0 L_node + 0.4 L_axial + 0.4 L_axial-node, where
    L_seg      : class-weighted cross-entropy (median frequency balancing, clipped to 0.5-50) + Dice loss;
    L_boundary : binary cross-entropy + binary Dice on the morphological gradient of the mask;
    L_node     : binary cross-entropy + binary Dice on the node class;
    L_axial    : cross-entropy of the axial three-class sequence (other / internode / node; weights 0.5, 1, 3);
    L_axial-node : binary cross-entropy of the node-position profile (positive-class weight 3).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import NODE_CLASS

INTERNODE_CLASS = 3


def boundary_target(mask: torch.Tensor) -> torch.Tensor:
    """[B, H, W] class mask -> [B, H, W] float boundary map (3 x 3 morphological gradient > 0)."""
    m = mask.cpu().numpy().astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    b = np.stack([(cv2.morphologyEx(m[i], cv2.MORPH_GRADIENT, k) > 0).astype(np.float32) for i in range(m.shape[0])])
    return torch.from_numpy(b).to(mask.device)


def dice_loss(logit: torch.Tensor, onehot: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logit, 1)
    inter = (p * onehot).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return (1 - (2 * inter + 1) / (den + 1)).mean()


def binary_dice_loss(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logit[:, 0])
    inter = (p * target).sum((1, 2))
    den = p.sum((1, 2)) + target.sum((1, 2))
    return (1 - (2 * inter + 1) / (den + 1)).mean()


def axial_target(mask: torch.Tensor, length: int) -> torch.Tensor:
    """Row-wise axial labels at feature resolution: 2 if the row contains a node, 1 if it contains
    an internode, otherwise 0 (max pooling keeps the priority node > internode > other)."""
    node_row = (mask == NODE_CLASS).any(dim=2).float()
    inte_row = (mask == INTERNODE_CLASS).any(dim=2).float()
    axl = torch.where(node_row > 0, torch.full_like(node_row, 2.0),
                      torch.where(inte_row > 0, torch.ones_like(inte_row), torch.zeros_like(inte_row)))
    return F.adaptive_max_pool1d(axl.unsqueeze(1), length).squeeze(1).long()


class PhenoStalkLoss(nn.Module):
    def __init__(self, num_classes: int, class_weights: np.ndarray, w_boundary: float = 0.5, w_node: float = 1.0,
                 w_axial: float = 0.4) -> None:
        super().__init__()
        self.register_buffer("w", torch.tensor(class_weights, dtype=torch.float32))
        self.nc, self.wb, self.wn, self.wa = num_classes, w_boundary, w_node, w_axial
        self.ce = nn.CrossEntropyLoss(weight=self.w)
        self.register_buffer("w_axial_cls", torch.tensor([0.5, 1.0, 3.0], dtype=torch.float32))

    def forward(self, out: dict[str, torch.Tensor], mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        onehot = F.one_hot(mask, self.nc).permute(0, 3, 1, 2).float()
        loss = self.ce(out["seg"], mask) + dice_loss(out["seg"], onehot)
        logs = {}
        if "boundary" in out:
            bt = boundary_target(mask)
            lb = F.binary_cross_entropy_with_logits(out["boundary"][:, 0], bt) + binary_dice_loss(out["boundary"], bt)
            loss = loss + self.wb * lb
            logs["boundary"] = lb.item()
        if "node" in out:
            nt = (mask == NODE_CLASS).float()
            ln = F.binary_cross_entropy_with_logits(out["node"][:, 0], nt) + binary_dice_loss(out["node"], nt)
            loss = loss + self.wn * ln
            logs["node"] = ln.item()
        if "axial" in out:
            la = F.cross_entropy(out["axial"], axial_target(mask, out["axial"].shape[2]), weight=self.w_axial_cls)
            loss = loss + self.wa * la
            logs["axial"] = la.item()
        if "axial_node" in out:
            node_t = (axial_target(mask, out["axial_node"].shape[2]) == 2).float()
            lp = F.binary_cross_entropy_with_logits(out["axial_node"][:, 0], node_t,
                                                    pos_weight=torch.tensor(3.0, device=mask.device))
            loss = loss + self.wa * lp
            logs["axial_node"] = lp.item()
        return loss, logs
