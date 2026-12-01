"""Training data: random 512 x 512 windows cropped at the original resolution.

Each window is centred near a foreground pixel; with probability 0.3 it is centred near a pixel of a
rare class (node or spike) instead (oversampling of rare classes). Augmentation: horizontal and
vertical flips, 90-degree rotation, small scale/rotation changes, and brightness/contrast changes
(Albumentations). Sampling points are precomputed from the masks (see ``build_sampling_cache``).
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import IMAGENET_MEAN, IMAGENET_STD, NODE_CLASS, NUM_CLASSES, SPIKE_CLASS

RARE_CLASSES = [NODE_CLASS, SPIKE_CLASS]
MAX_RARE_POINTS = 40   # anchor points kept per rare class and image
MAX_FG_POINTS = 300    # foreground points kept per image


def read_split(path: str | Path) -> list[str]:
    return [s.strip() for s in Path(path).read_text().splitlines() if s.strip()]


def load_image_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(path: str | Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return m


def sampling_points(mask: np.ndarray) -> dict | None:
    """Foreground bounding box, up to 300 foreground points, and up to 40 points per rare class."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    if len(ys) > MAX_FG_POINTS:
        idx = np.random.RandomState(0).choice(len(ys), MAX_FG_POINTS, replace=False)
        ys, xs = ys[idx], xs[idx]
    fg_pts = [[int(x), int(y)] for x, y in zip(xs, ys)]
    rare = {}
    for c in RARE_CLASSES:
        yy, xx = np.where(mask == c)
        if len(yy) == 0:
            continue
        if len(yy) > MAX_RARE_POINTS:
            idx = np.linspace(0, len(yy) - 1, MAX_RARE_POINTS).astype(int)
            yy, xx = yy[idx], xx[idx]
        rare[str(c)] = [[int(x), int(y)] for x, y in zip(xx, yy)]
    return {"bbox": bbox, "fg_pts": fg_pts, "rare": rare}


def build_sampling_cache(mask_dir: str | Path, ids: list[str], workers: int = 8) -> dict:
    def one(sid: str):
        return sid, sampling_points(load_mask(Path(mask_dir) / f"{sid}.png"))
    with ThreadPoolExecutor(workers) as ex:
        return {sid: info for sid, info in ex.map(one, ids) if info is not None}


def build_augmentation() -> A.Compose:
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0, scale_limit=0.1, rotate_limit=15,
                           border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
    ])


def to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    t = (image_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(t.transpose(2, 0, 1)).contiguous()


class CropDataset(Dataset):
    """Random training windows; ``len = number of images x crops_per_image``."""

    def __init__(self, ids: list[str], image_dir: str | Path, mask_dir: str | Path, sampling_cache: dict,
                 crop: int = 512, crops_per_image: int = 8, rare_ratio: float = 0.3, cache_in_ram: bool = True) -> None:
        self.ids, self.image_dir, self.mask_dir = ids, Path(image_dir), Path(mask_dir)
        self.cache, self.crop, self.cpi, self.rare_ratio = sampling_cache, crop, crops_per_image, rare_ratio
        self.aug = build_augmentation()
        self.ram = None
        if cache_in_ram:   # about 35 MB per image; loaded once in the parent process and shared by the workers
            with ThreadPoolExecutor(16) as ex:
                self.ram = dict(zip(ids, ex.map(self._read, ids)))

    def _read(self, sid: str) -> tuple[np.ndarray, np.ndarray]:
        return load_image_rgb(self.image_dir / f"{sid}.jpg"), load_mask(self.mask_dir / f"{sid}.png")

    def __len__(self) -> int:
        return len(self.ids) * self.cpi

    def _pick_center(self, sid: str, w: int, h: int) -> tuple[int, int]:
        half = self.crop // 2
        info = self.cache.get(sid)
        if info is None:
            return random.randint(half, w - half), random.randint(half, h - half)
        if random.random() < self.rare_ratio and info["rare"]:
            px, py = random.choice(info["rare"][random.choice(list(info["rare"].keys()))])
            jx, jy = px + random.randint(-half // 2, half // 2), py + random.randint(-half // 2, half // 2)
        elif info.get("fg_pts"):
            px, py = random.choice(info["fg_pts"])
            jx, jy = px + random.randint(-half // 2, half // 2), py + random.randint(-half // 2, half // 2)
        else:
            x0, y0, x1, y1 = info["bbox"]
            jx, jy = random.randint(min(x0, x1), max(x0, x1)), random.randint(min(y0, y1), max(y0, y1))
        return int(np.clip(jx, half, w - half)), int(np.clip(jy, half, h - half))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sid = self.ids[idx % len(self.ids)]
        img, msk = self.ram[sid] if self.ram is not None else self._read(sid)
        h, w = msk.shape
        c, half = self.crop, self.crop // 2
        cx, cy = self._pick_center(sid, w, h)
        x0, y0 = max(0, min(cx - half, w - c)), max(0, min(cy - half, h - c))
        a = self.aug(image=np.ascontiguousarray(img[y0:y0 + c, x0:x0 + c]), mask=np.ascontiguousarray(msk[y0:y0 + c, x0:x0 + c]))
        return to_tensor(a["image"]), torch.from_numpy(a["mask"].astype(np.int64))


def class_weights(ids: list[str], mask_dir: str | Path, sample: int = 200, seed: int = 0) -> np.ndarray:
    """Median frequency balancing over ``sample`` randomly drawn training masks, clipped to 0.5-50."""
    random.seed(seed)
    sub = random.sample(ids, min(sample, len(ids)))
    counts = np.zeros(NUM_CLASSES, np.float64)
    for sid in sub:
        m = load_mask(Path(mask_dir) / f"{sid}.png")
        counts += np.bincount(m.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    freq = counts / counts.sum()
    w = np.median(freq[freq > 0]) / (freq + 1e-12)
    return np.clip(w, 0.5, 50.0).astype(np.float32)
