"""Random 8:1:1 split of the annotated images (seed 42) and the sampling cache used for training.

Running this script on the full set of 1,386 annotated masks reproduces the split used in the paper
(1,110 training, 138 validation, and 138 test images).

    python scripts/make_splits.py --masks <mask_dir> --out <split_dir>
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phenostalk.data import build_sampling_cache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True, help="directory of class-index masks (<id>.png)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in Path(a.masks).glob("*.png"))
    random.seed(a.seed)
    shuffled = ids[:]
    random.shuffle(shuffled)
    n_val = n_test = len(shuffled) // 10
    splits = {"test": sorted(shuffled[:n_test]), "val": sorted(shuffled[n_test:n_test + n_val]),
              "train": sorted(shuffled[n_test + n_val:])}
    for name, lst in splits.items():
        (out / f"{name}.txt").write_text("\n".join(lst) + "\n")
        print(f"{name}: {len(lst)} images")
    (out / "sampling_cache.json").write_text(json.dumps(build_sampling_cache(a.masks, ids)))
    print("sampling cache written to", out / "sampling_cache.json")


if __name__ == "__main__":
    main()
