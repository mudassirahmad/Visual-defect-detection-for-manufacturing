"""Convert MVTec AD ground-truth masks to YOLO detection labels.

How it works:
1. For each product/defect image, load the corresponding mask in ground_truth/
2. Find connected components → axis-aligned bounding boxes
3. Write YOLO lines: class_id x_center y_center width height (normalized)
4. Copy images into data/yolo/{product}/{split}/images and labels/

"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml


def _copy_writable(src: Path, dst: Path) -> None:
    """Copy file and clear read-only flag (MVTec archives are often read-only)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        os.chmod(dst, stat.S_IWRITE)
        dst.unlink()
    shutil.copy2(src, dst)
    os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_defect_classes(product: str, dataset_root: Path) -> list[str]:
    test_dir = dataset_root / product / "test"
    classes = sorted([p.name for p in test_dir.iterdir() if p.is_dir() and p.name != "good"])
    return classes


def mask_to_boxes(mask: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Return YOLO-normalized boxes from a binary mask."""
    h, w = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < 16:
            continue
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        boxes.append((cx, cy, bw / w, bh / h))
    return boxes


def convert_product(product: str, dataset_root: Path, out_root: Path) -> None:
    classes = load_defect_classes(product, dataset_root)
    class_to_id = {c: i for i, c in enumerate(classes)}

    prod_out = out_root / product
    for split in ("train", "val"):
        (prod_out / split / "images").mkdir(parents=True, exist_ok=True)
        (prod_out / split / "labels").mkdir(parents=True, exist_ok=True)

    # class names file
    (prod_out / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    # Defect images from test/ (MVTec has no labeled train defects)
    test_dir = dataset_root / product / "test"
    gt_dir = dataset_root / product / "ground_truth"
    defect_rows: list[tuple[Path, Path, str]] = []
    for defect in classes:
        img_dir = test_dir / defect
        mask_dir = gt_dir / defect
        for img_path in sorted(img_dir.glob("*.png")):
            stem = img_path.stem
            mask_path = mask_dir / f"{stem}_mask.png"
            if not mask_path.exists():
                # some categories use same stem
                mask_path = mask_dir / f"{stem}.png"
            if mask_path.exists():
                defect_rows.append((img_path, mask_path, defect))

    # Simple split: 80% train labels / 20% val (for YOLO supervised training)
    n = len(defect_rows)
    split_idx = max(1, int(0.8 * n)) if n else 0

    for i, (img_path, mask_path, defect) in enumerate(defect_rows):
        split = "train" if i < split_idx else "val"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        boxes = mask_to_boxes(mask)
        if not boxes:
            continue
        cls_id = class_to_id[defect]
        label_lines = [f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in boxes]

        dest_img = prod_out / split / "images" / f"{defect}_{img_path.name}"
        dest_lbl = prod_out / split / "labels" / f"{defect}_{img_path.stem}.txt"
        _copy_writable(img_path, dest_img)
        if dest_lbl.exists():
            os.chmod(dest_lbl, stat.S_IWRITE)
        dest_lbl.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    # Keep a few good images for reference / negative checks
    good_out = prod_out / "good_reference"
    good_out.mkdir(parents=True, exist_ok=True)
    good_src = dataset_root / product / "test" / "good"
    for img_path in sorted(good_src.glob("*.png"))[:20]:
        _copy_writable(img_path, good_out / img_path.name)

    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "val/images",
        "names": {i: c for i, c in enumerate(classes)},
    }
    with open(prod_out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"[{product}] classes={classes} labeled_defects={n} -> {prod_out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "yolo")
    parser.add_argument("--products", nargs="+", default=["bottle", "cable", "metal_nut", "pill"])
    args = parser.parse_args()

    for product in args.products:
        convert_product(product, args.dataset_root, args.out)


if __name__ == "__main__":
    main()
