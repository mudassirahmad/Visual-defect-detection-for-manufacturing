"""Create shifted test sets (L1 / L2) to measure domain generalization.

L1: mild lighting/contrast
L2: blur + small rotation + stronger photometric shift

"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import albumentations as A
import cv2

ROOT = Path(__file__).resolve().parents[1]


def build_transforms(level: str) -> A.Compose:
    if level == "L1":
        return A.Compose(
            [
                A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
                A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.8),
            ]
        )
    if level == "L2":
        return A.Compose(
            [
                A.MotionBlur(blur_limit=7, p=0.7),
                A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
                A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=1.0),
                A.GaussNoise(std_range=(0.02, 0.08), p=0.5),
            ]
        )
    raise ValueError(level)


def process_product(product: str, dataset_root: Path, out_root: Path, seed: int) -> dict:
    src_test = dataset_root / product / "test"
    stats = {"product": product, "L1": 0, "L2": 0, "clean": 0}

    for defect_dir in sorted(p for p in src_test.iterdir() if p.is_dir()):
        for img_path in sorted(defect_dir.glob("*.png")):
            image = cv2.imread(str(img_path))
            if image is None:
                continue

            # clean copy (symlink-like copy for a unified eval tree)
            clean_path = out_root / "test_clean" / product / defect_dir.name / img_path.name
            clean_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(clean_path), image)
            stats["clean"] += 1

            for level in ("L1", "L2"):
                random.seed(seed + (hash(img_path.name) % 10_000))
                tfm = build_transforms(level)
                out = tfm(image=image)["image"]
                dest = out_root / f"test_shift_{level}" / product / defect_dir.name / img_path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dest), out)
                stats[level] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "shifts")
    parser.add_argument("--products", nargs="+", default=["bottle", "cable", "metal_nut", "pill"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    all_stats = []
    for product in args.products:
        stats = process_product(product, args.dataset_root, args.out, args.seed)
        all_stats.append(stats)
        print(stats)

    meta = {"seed": args.seed, "products": args.products, "stats": all_stats}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote shifted sets under {args.out}")


if __name__ == "__main__":
    main()
