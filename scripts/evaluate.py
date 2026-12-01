"""Evaluate PhenoStalkNet on the test set (pixel-level IoU and Dice of each class, mIoU, mean Dice).

    python scripts/evaluate.py --images <image_dir> --masks <mask_dir> [--split <ids.txt>]

Without --split, every image in --images that has a mask in --masks is evaluated.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phenostalk.constants import CLASS_NAMES, FOREGROUND_CLASSES  # noqa: E402
from phenostalk.data import load_image_rgb, load_mask, read_split  # noqa: E402
from phenostalk.inference import predict_mask  # noqa: E402
from phenostalk.metrics import ConfusionMatrix  # noqa: E402
from phenostalk.model import load_phenostalknet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="directory of images (<id>.jpg)")
    ap.add_argument("--masks", required=True, help="directory of class-index masks (<id>.png)")
    ap.add_argument("--split", default=None, help="optional file listing the image IDs to evaluate")
    ap.add_argument("--weights", default="weights/PhenoStalkNet.pth")
    ap.add_argument("--save-json", default=None, help="optional path for the results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model = load_phenostalknet(a.weights, device=a.device)
    cm = ConfusionMatrix()
    ids = read_split(a.split) if a.split else sorted(p.stem for p in Path(a.images).glob("*.jpg") if (Path(a.masks) / f"{p.stem}.png").exists())
    for k, sid in enumerate(ids, 1):
        pred = predict_mask(model, load_image_rgb(Path(a.images) / f"{sid}.jpg"))
        cm.update(load_mask(Path(a.masks) / f"{sid}.png"), pred)
        if k % 20 == 0 or k == len(ids):
            print(f"  {k}/{len(ids)} images", flush=True)
    iou, dice = cm.iou(), cm.dice()
    print(f"\n{'class':<12}{'IoU':>8}{'Dice':>8}")
    for c in FOREGROUND_CLASSES:
        print(f"{CLASS_NAMES[c]:<12}{iou[c]:>8.4f}{dice[c]:>8.4f}")
    s = cm.summary()
    print(f"{'mean':<12}{s['mIoU']:>8.4f}{s['mDice']:>8.4f}")
    if a.save_json:
        Path(a.save_json).write_text(json.dumps({"images": len(ids), "iou": iou.tolist(), "dice": dice.tolist(), **s,
                                                 "confusion_matrix": cm.mat.tolist()}, indent=1))


if __name__ == "__main__":
    main()
