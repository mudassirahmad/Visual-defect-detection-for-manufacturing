"""Zip project files for Colab training (full MVTec AD by default).

Examples:
  # Labels + code for all 15 products (~large)
  python scripts/pack_colab_upload.py

  # Also pack raw dataset folders (very large — prefer Drive upload of dataset/)
  python scripts/pack_colab_upload.py --include-dataset
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from waves import resolve_products  # noqa: E402


def add_tree(zf: zipfile.ZipFile, src: Path, arc_prefix: str) -> int:
    n = 0
    if not src.exists():
        return 0
    if src.is_file():
        zf.write(src, arc_prefix)
        return 1
    for path in src.rglob("*"):
        if path.is_file():
            zf.write(path, f"{arc_prefix}/{path.relative_to(src).as_posix()}")
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", default="all", help="all | A | Rest (default: all)")
    parser.add_argument("--products", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--include-dataset",
        action="store_true",
        help="Include raw MVTec folders for selected products (large)",
    )
    args = parser.parse_args()

    products = resolve_products(args.wave, args.products)
    out = args.out or (ROOT / "dist" / "colab_all_upload.zip")
    out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if args.include_dataset:
            for product in products:
                count += add_tree(zf, ROOT / "dataset" / product, f"vdd/dataset/{product}")

        for product in products:
            count += add_tree(zf, ROOT / "data" / "yolo" / product, f"vdd/data/yolo/{product}")

        count += add_tree(zf, ROOT / "scripts", "vdd/scripts")
        count += add_tree(zf, ROOT / "configs", "vdd/configs")
        count += add_tree(zf, ROOT / "notebooks", "vdd/notebooks")
        count += add_tree(zf, ROOT / "docs", "vdd/docs")
        for name in ("README.md", "requirements.txt", "requirements-train.txt", "pyproject.toml"):
            p = ROOT / name
            if p.exists():
                zf.write(p, f"vdd/{name}")
                count += 1

    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"products ({len(products)}): {products}")
    print(f"wrote {out} ({count} files, {size_mb:.1f} MB)")
    if not args.include_dataset:
        print("Raw dataset NOT included — upload dataset/ to Drive separately.")
    print("Unzip to /content/vdd and open notebooks/train_all.ipynb")


if __name__ == "__main__":
    main()
