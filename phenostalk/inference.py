"""Sliding-window inference at the original image resolution.

Windows of 512 x 512 pixels are taken with a stride of 384 pixels (the last window in each
direction is aligned to the image border), and the softmax probabilities of overlapping windows
are averaged. Windows are processed in batches; the model is in eval mode, so the batch size
does not change the per-window output.
"""
from __future__ import annotations

import numpy as np
import torch

from .constants import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES


def _window_starts(size: int, crop: int, stride: int) -> list[int]:
    starts = list(range(0, max(1, size - crop + 1), stride))
    if starts[-1] != size - crop:
        starts.append(size - crop)
    return starts


@torch.no_grad()
def sliding_window_probs(model: torch.nn.Module, image_rgb: np.ndarray, crop: int = 512, stride: int = 384,
                         num_classes: int = NUM_CLASSES, batch_size: int = 16, amp: bool = True) -> torch.Tensor:
    """Return the averaged softmax probabilities ``[num_classes, H, W]`` for an ``H x W x 3`` uint8 RGB image."""
    device = next(model.parameters()).device
    h, w = image_rgb.shape[:2]
    pad_h, pad_w = max(0, crop - h), max(0, crop - w)
    img = np.pad(image_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if (pad_h or pad_w) else image_rgb
    hp, wp = img.shape[:2]
    acc = torch.zeros(num_classes, hp, wp, device=device)
    cnt = torch.zeros(1, hp, wp, device=device)
    coords = [(y, x) for y in _window_starts(hp, crop, stride) for x in _window_starts(wp, crop, stride)]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        tiles = [np.ascontiguousarray(((img[y:y + crop, x:x + crop].astype(np.float32) / 255.0 - IMAGENET_MEAN)
                                       / IMAGENET_STD).transpose(2, 0, 1)) for y, x in chunk]
        t = torch.from_numpy(np.stack(tiles)).to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            prob = torch.softmax(model(t)["seg"].float(), 1)
        for j, (y, x) in enumerate(chunk):
            acc[:, y:y + crop, x:x + crop] += prob[j]
            cnt[:, y:y + crop, x:x + crop] += 1
    return (acc / cnt.clamp_min(1))[:, :h, :w]


def predict_mask(model: torch.nn.Module, image_rgb: np.ndarray, **kwargs) -> np.ndarray:
    """Return the ``H x W`` uint8 class-index mask (0-7, see ``CLASS_NAMES``)."""
    return sliding_window_probs(model, image_rgb, **kwargs).argmax(0).cpu().numpy().astype(np.uint8)
