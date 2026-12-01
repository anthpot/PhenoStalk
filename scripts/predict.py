"""Segment images with the trained PhenoStalkNet.

    python scripts/predict.py --input <image or directory> --output predictions [--overlay]

Writes one class-index mask per image (<id>.png; 0 background, 1 spike, 2 leaf, 3 internode,
4 node, 5 ID tag, 6 ruler, 7 color card) and, with --overlay, a color visualization.
Images are expected to be color-corrected photographs of excised main shoots on a black background,
taken at the original resolution.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phenostalk.constants import PALETTE  # noqa: E402
from phenostalk.data import load_image_rgb  # noqa: E402
from phenostalk.inference import predict_mask  # noqa: E402
from phenostalk.model import load_phenostalknet  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="an image file or a directory of images")
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", default="weights/PhenoStalkNet.pth")
    ap.add_argument("--overlay", action="store_true", help="also save color overlays")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    src = Path(a.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS) if src.is_dir() else [src]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    model = load_phenostalknet(a.weights, device=a.device)
    for k, f in enumerate(files, 1):
        t0 = time.time()
        img = load_image_rgb(f)
        mask = predict_mask(model, img)
        cv2.imwrite(str(out / f"{f.stem}.png"), mask)
        if a.overlay:
            vis = (0.5 * img + 0.5 * PALETTE[mask]).astype("uint8")
            cv2.imwrite(str(out / f"{f.stem}_overlay.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f"[{k}/{len(files)}] {f.name}  {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
