#!/usr/bin/env python3
"""Split flat images/labels into YOLO train/val folders.

Before:
  root/images/*.jpg
  root/labels/*.txt

After:
  root/images/train, root/images/val
  root/labels/train, root/labels/val
"""

import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="~/hoop_dataset")
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    images = sorted((root / "images").glob("*.jpg")) + sorted(
        (root / "images").glob("*.png")
    )
    if not images:
        raise SystemExit(f"no images under {root/'images'}")

    rng = random.Random(args.seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * args.val_frac))) if len(images) > 1 else 1
    splits = {"val": images[:n_val], "train": images[n_val:]}

    for split, files in splits.items():
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in files:
            label = root / "labels" / (img.stem + ".txt")
            shutil.copy2(img, root / "images" / split / img.name)
            if label.exists():
                shutil.copy2(label, root / "labels" / split / label.name)
        print(f"{split}: {len(files)} images")


if __name__ == "__main__":
    main()
