"""Train a small product router (ResNet18) on MVTec product folders.


"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from waves import resolve_products  # noqa: E402


class ProductImageDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], image_size: int, train: bool):
        self.samples = samples
        if train:
            self.tfm = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.tfm = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.tfm(rgb), label


def collect_samples(dataset_root: Path, products: list[str]) -> tuple[list[tuple[Path, int]], list[str]]:
    classes = list(products) + ["unknown"]
    class_to_id = {c: i for i, c in enumerate(classes)}
    samples: list[tuple[Path, int]] = []

    for product in products:
        # Use both train/good and test images — product identity does not care about defect
        for split in ("train", "test"):
            split_dir = dataset_root / product / split
            if not split_dir.exists():
                continue
            for img_path in split_dir.rglob("*.png"):
                samples.append((img_path, class_to_id[product]))

    # Synthetic "unknown": random crops / noise labeled as unknown (helps reject unsupported)
    rng = np.random.default_rng(42)
    n_unknown = max(50, len(samples) // (10 * len(products)))
    for i in range(n_unknown):
        # Reuse a random real image but heavily distort so router learns caution;
        # for v1 we just sample from a held-out style: solid noise images written later if needed.
        noise = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
        tmp = dataset_root / "_router_unknown_cache"
        tmp.mkdir(exist_ok=True)
        path = tmp / f"unknown_{i:04d}.png"
        if not path.exists():
            cv2.imwrite(str(path), noise)
        samples.append((path, class_to_id["unknown"]))

    return samples, classes


def split_train_val(samples: list[tuple[Path, int]], val_ratio: float = 0.2, seed: int = 42):
    rng = random.Random(seed)
    samples = samples[:]
    rng.shuffle(samples)
    n_val = max(1, int(len(samples) * val_ratio))
    return samples[n_val:], samples[:n_val]


def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--wave", default="all", help="A | Rest | all (ignored if --products set)")
    parser.add_argument("--products", nargs="+", default=None, help="Default: all MVTec products")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "router" / "router.pt")
    parser.add_argument("--meta-out", type=Path, default=ROOT / "models" / "router" / "meta.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    products = resolve_products(args.wave, args.products)
    print(f"device={device}")
    print(f"router products ({len(products)}): {products}")

    samples, classes = collect_samples(args.dataset_root, products)
    train_s, val_s = split_train_val(samples)
    print(f"classes={classes} train={len(train_s)} val={len(val_s)}")

    train_loader = DataLoader(
        ProductImageDataset(train_s, args.image_size, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ProductImageDataset(val_s, args.image_size, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * y.size(0)
        train_loss = running / max(len(train_s), 1)
        val_acc = accuracy(model, val_loader, device)
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, args.image_size, args.image_size)
    traced = torch.jit.trace(model.cpu(), example)
    traced.save(str(args.out))

    meta = {
        "classes": classes,
        "image_size": args.image_size,
        "val_acc": best_acc,
        "weights": str(args.out),
    }
    args.meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved {args.out} (val_acc={best_acc:.4f})")


if __name__ == "__main__":
    main()
