"""Train PhenoStalkNet (defaults = the settings used in the paper).

    python scripts/train.py --images <image_dir> --masks <mask_dir> --splits <split_dir> --out runs/phenostalknet

<split_dir> contains train.txt and val.txt (one image ID per line); scripts/make_splits.py creates them.

Settings: 512 x 512 windows at the original resolution (8 windows per training image per epoch, rare
classes oversampled), batch size 20, AdamW (learning rate 6e-4 for newly initialized modules and 6e-5
for the ImageNet-pretrained encoder, weight decay 0.01), 350 epochs with 10 linear warm-up epochs and
cosine annealing, mixed precision. Every 20 epochs the model is evaluated by sliding-window inference
on the first 60 validation images, and the weights with the highest mIoU + 0.5 x node Dice are kept
(best.pth). Training can be resumed from checkpoint.pth in the output directory.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phenostalk.constants import CLASS_NAMES, FOREGROUND_CLASSES, NODE_CLASS, NUM_CLASSES  # noqa: E402
from phenostalk.data import (CropDataset, build_sampling_cache, class_weights, load_image_rgb,  # noqa: E402
                             load_mask, read_split)
from phenostalk.inference import predict_mask  # noqa: E402
from phenostalk.losses import PhenoStalkLoss  # noqa: E402
from phenostalk.metrics import ConfusionMatrix  # noqa: E402
from phenostalk.model import PhenoStalkNet, count_parameters  # noqa: E402


@torch.no_grad()
def evaluate(model, ids, image_dir, mask_dir):
    cm = ConfusionMatrix()
    for sid in ids:
        cm.update(load_mask(Path(mask_dir) / f"{sid}.png"), predict_mask(model, load_image_rgb(Path(image_dir) / f"{sid}.jpg")))
    return cm.iou(), cm.dice()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="directory of color-corrected images (<id>.jpg)")
    ap.add_argument("--masks", required=True, help="directory of class-index masks (<id>.png)")
    ap.add_argument("--splits", required=True, help="directory with train.txt and val.txt")
    ap.add_argument("--out", default="runs/phenostalknet")
    ap.add_argument("--encoder", default="tu-edgenext_x_small")
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--crops-per-image", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--lr", type=float, default=6e-4, help="learning rate of newly initialized modules")
    ap.add_argument("--encoder-lr-mult", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-images", type=int, default=60, help="number of validation images used for weight selection")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-ram-cache", action="store_true", help="read images from disk instead of caching them in RAM")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)
        (out / "train_log.txt").write_text("\n".join(log_lines) + "\n")

    splits = Path(a.splits)
    train_ids, val_ids = read_split(splits / "train.txt"), read_split(splits / "val.txt")[:a.eval_images]
    cache_path = splits / "sampling_cache.json"
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
    else:
        cache = build_sampling_cache(a.masks, train_ids)
    weights = class_weights(train_ids, a.masks)
    log(f"train {len(train_ids)} images, validation {len(val_ids)} images; class weights: "
        + ", ".join(f"{CLASS_NAMES[c]}={weights[c]:.1f}" for c in range(NUM_CLASSES)))

    ds = CropDataset(train_ids, a.images, a.masks, cache, crop=a.crop, crops_per_image=a.crops_per_image,
                     cache_in_ram=not a.no_ram_cache)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0)
    model = PhenoStalkNet(encoder=a.encoder, embed=a.embed, encoder_weights="imagenet").to(a.device)
    crit = PhenoStalkLoss(NUM_CLASSES, weights).to(a.device)
    enc_ids = {id(p) for p in model.encoder.parameters()}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) in enc_ids], "lr": a.lr * a.encoder_lr_mult},
        {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": a.lr},
    ], lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler()
    log(f"parameters: {count_parameters(model) / 1e6:.2f} M (training), "
        f"{count_parameters(model, deployment=True) / 1e6:.2f} M (deployment)")

    best, start = -1.0, 1
    ckpt = out / "checkpoint.pth"
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=a.device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        best, start = ck["best_score"], ck["epoch"] + 1
        log(f"resumed from epoch {ck['epoch']} (best score {best:.4f})")

    config = {"encoder": a.encoder, "embed": a.embed, "num_classes": NUM_CLASSES, "detail_channels": 48}
    for ep in range(start, a.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        if a.warmup and ep <= a.warmup:          # linear warm-up from 0.1x to 1x of the base learning rates
            for g, bl in zip(opt.param_groups, base_lrs):
                g["lr"] = bl * (0.1 + 0.9 * ep / a.warmup)
        for img, msk in dl:
            img, msk = img.to(a.device, non_blocking=True), msk.to(a.device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss, _ = crit(model(img), msk)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
        if not (a.warmup and ep <= a.warmup):
            sched.step()
        log(f"epoch {ep}/{a.epochs} loss={running / len(dl):.4f} lr={opt.param_groups[1]['lr']:.2e} {time.time() - t0:.0f} s")

        if ep % a.eval_every == 0 or ep == a.epochs:
            model.eval()
            iou, dice = evaluate(model, val_ids, a.images, a.masks)
            miou = float(iou[FOREGROUND_CLASSES].mean())
            score = miou + 0.5 * float(dice[NODE_CLASS])
            log("  val " + " ".join(f"{CLASS_NAMES[c]}={iou[c]:.3f}" for c in FOREGROUND_CLASSES)
                + f" | mIoU={miou:.4f} node Dice={dice[NODE_CLASS]:.4f}")
            if score > best:
                best = score
                torch.save({"state_dict": model.state_dict(), "config": config, "epoch": ep,
                            "val_iou": iou.tolist(), "val_dice": dice.tolist()}, out / "best.pth")
                log(f"  -> saved best.pth (score {score:.4f})")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best_score": best}, ckpt)
    log(f"done; best score {best:.4f}")
    ckpt.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
