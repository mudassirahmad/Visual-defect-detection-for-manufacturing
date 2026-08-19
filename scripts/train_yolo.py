"""Train YOLO11n per product on converted MVTec YOLO labels.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from waves import resolve_products  # noqa: E402


def fix_data_yaml_path(data_yaml: Path) -> Path:
    """Ultralytics resolves path:. against cwd, not the yaml folder. Force absolute path."""
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    data["path"] = str(data_yaml.parent.resolve())
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return data_yaml


def train_one(product: str, data_yaml: Path, epochs: int, imgsz: int, batch: int, project: Path) -> Path:
    data_yaml = fix_data_yaml_path(data_yaml)
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(project),
        name=product,
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )
    best = project / product / "weights" / "best.pt"
    if not best.exists():
        # ultralytics sometimes nests runs
        candidates = list((project / product).rglob("best.pt"))
        if not candidates:
            raise FileNotFoundError(f"No best.pt for {product} under {project}")
        best = candidates[0]
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", default="all", help="all | A | Rest (ignored if --products set)")
    parser.add_argument("--products", nargs="+", default=None)
    parser.add_argument("--yolo-data-root", type=Path, default=ROOT / "data" / "yolo")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "yolo")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "yolo")
    args = parser.parse_args()

    products = resolve_products(args.wave, args.products)
    print(f"Training YOLO for {len(products)} products: {products}")

    for product in products:
        data_yaml = args.yolo_data_root / product / "data.yaml"
        if not data_yaml.exists():
            print(f"[skip] {product}: missing {data_yaml} (run scripts/mvtec_to_yolo.py first)")
            continue

        print(f"=== Training YOLO11n for {product} ===")
        best = train_one(product, data_yaml, args.epochs, args.imgsz, args.batch, args.runs_dir)
        dest_dir = args.models_dir / product
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "best.pt"
        shutil.copy2(best, dest)
        print(f"[{product}] saved {dest}")


if __name__ == "__main__":
    main()
