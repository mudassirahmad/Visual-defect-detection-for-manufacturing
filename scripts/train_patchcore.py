"""Train PatchCore per product with anomalib (good images only).


"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from waves import resolve_products  # noqa: E402


def _import_mvtec():
    try:
        from anomalib.data import MVTecAD as MVTecClass

        return MVTecClass, "MVTecAD"
    except ImportError:
        from anomalib.data import MVTec as MVTecClass

        return MVTecClass, "MVTec"


def train_one(product: str, dataset_root: Path, out_dir: Path, max_epochs: int) -> None:
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    MVTecClass, api_name = _import_mvtec()
    print(f"[{product}] using anomalib datamodule API: {api_name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    datamodule = MVTecClass(root=str(dataset_root), category=product)
    model = Patchcore(coreset_sampling_ratio=0.1)
    engine = Engine(
        max_epochs=max_epochs,
        default_root_dir=str(out_dir / "anomalib_runs"),
        enable_progress_bar=False,
        logger=False,
    )
    engine.fit(model=model, datamodule=datamodule)

    ckpts = list((out_dir / "anomalib_runs").rglob("*.ckpt"))
    if not ckpts:
        ckpts = list((out_dir / "anomalib_runs").rglob("*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No PatchCore checkpoint found for {product}")

    latest = max(ckpts, key=lambda p: p.stat().st_mtime)
    dest = out_dir / "model.ckpt"
    shutil.copy2(latest, dest)
    print(f"[{product}] saved {dest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", default="all", help="all | A | Rest (ignored if --products set)")
    parser.add_argument("--products", nargs="+", default=None)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "patchcore")
    parser.add_argument("--max-epochs", type=int, default=1)
    args = parser.parse_args()

    try:
        import anomalib  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "anomalib is not installed.\n"
            "Colab tip:\n"
            "  pip install 'numpy==1.26.4' 'opencv-python-headless==4.8.1.78' "
            "imgaug 'anomalib==1.2.0' lightning open-clip-torch\n"
            "Then Runtime → Restart session before training."
        ) from exc

    products = resolve_products(args.wave, args.products)
    print(f"Training PatchCore for {len(products)} products: {products}", flush=True)

    for product in products:
        print(f"=== Training PatchCore for {product} ===", flush=True)
        train_one(product, args.dataset_root, args.models_dir / product, args.max_epochs)


if __name__ == "__main__":
    main()
