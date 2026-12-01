"""Pixel-level evaluation: all pixels of all images are accumulated into one confusion matrix.

IoU_c = TP_c / (TP_c + FP_c + FN_c) and Dice_c = 2 TP_c / (2 TP_c + FP_c + FN_c);
mIoU and mean Dice are averaged over the seven foreground classes (background excluded).
"""
from __future__ import annotations

import numpy as np

from .constants import FOREGROUND_CLASSES, NUM_CLASSES


class ConfusionMatrix:
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        self.n = num_classes
        self.mat = np.zeros((num_classes, num_classes), np.int64)  # rows: ground truth, columns: prediction

    def update(self, gt: np.ndarray, pred: np.ndarray) -> None:
        k = gt.astype(np.int64).ravel() * self.n + pred.astype(np.int64).ravel()
        self.mat += np.bincount(k, minlength=self.n * self.n).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        tp = np.diag(self.mat).astype(np.float64)
        union = self.mat.sum(1) + self.mat.sum(0) - tp
        return tp / np.maximum(union, 1)

    def dice(self) -> np.ndarray:
        tp = np.diag(self.mat).astype(np.float64)
        return 2 * tp / np.maximum(self.mat.sum(1) + self.mat.sum(0), 1)

    def summary(self) -> dict[str, float]:
        iou, dice = self.iou(), self.dice()
        return {"mIoU": float(iou[FOREGROUND_CLASSES].mean()), "mDice": float(dice[FOREGROUND_CLASSES].mean())}
