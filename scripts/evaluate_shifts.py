"""Evaluate fusion pipeline on clean vs shifted test sets.

Writes reports/shift_eval.json and reports/shift_eval_summary.md

Usage:
  python scripts/evaluate_shifts.py --wave all --limit 30
  python scripts/evaluate_shifts.py --products bottle hazelnut --limit 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from waves import resolve_products  # noqa: E402
from vdd.inference.pipeline import DefectPipeline  # noqa: E402


def iter_images(root: Path):
    if not root.exists():
        return
    for path in sorted(root.rglob("*.png")):
        defect_name = path.parent.name
        y_true = "good" if defect_name == "good" else "defect"
        yield path, y_true, defect_name


def eval_split(pipeline: DefectPipeline, split_root: Path, product: str, limit: int | None) -> dict:
    images = list(iter_images(split_root / product))
    if limit:
        images = images[:limit]

    counts = {"ok": 0, "defect": 0, "unknown_anomaly": 0, "unsupported": 0, "review": 0, "total": 0}
    tp = fp = tn = fn = 0

    for path, y_true, _ in tqdm(images, desc=f"{split_root.name}/{product}"):
        image = cv2.imread(str(path))
        if image is None:
            continue
        result = pipeline.predict(
            image,
            product_override=product,
            with_confidence=True,
            return_heatmap=False,
            return_overlay=False,
        )
        counts["total"] += 1
        counts[result.decision] = counts.get(result.decision, 0) + 1
        if result.needs_review:
            counts["review"] += 1

        y_pred_bad = result.decision in {"defect", "unknown_anomaly"}
        y_true_bad = y_true == "defect"
        if y_pred_bad and y_true_bad:
            tp += 1
        elif y_pred_bad and not y_true_bad:
            fp += 1
        elif not y_pred_bad and not y_true_bad:
            tn += 1
        else:
            fn += 1

    total = max(counts["total"], 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {
        "counts": counts,
        "review_rate": counts["review"] / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / total,
    }


def build_summary(report: dict) -> str:
    lines = [
        "# Domain-shift evaluation",
        "",
        "Protocol: clean MVTec test vs L1 (lighting/contrast) vs L2 (blur+rotation+stronger photometric).",
        "",
        "| Product | Split | Accuracy | F1 | Review rate | N |",
        "|---|---|---:|---:|---:|---:|",
    ]
    macro = {"clean": [], "L1": [], "L2": []}
    for product, splits in report.get("products", {}).items():
        for split_name in ("clean", "L1", "L2"):
            row = splits.get(split_name, {})
            if "error" in row:
                lines.append(f"| {product} | {split_name} | ERR | ERR | ERR | 0 |")
                continue
            acc = row["accuracy"]
            f1 = row["f1"]
            rev = row["review_rate"]
            n = row["counts"]["total"]
            lines.append(f"| {product} | {split_name} | {acc:.3f} | {f1:.3f} | {rev:.3f} | {n} |")
            macro[split_name].append(acc)

    lines.extend(["", "## Macro average accuracy", ""])
    lines.append("| Split | Mean accuracy |", )
    lines.append("|---|---:|")
    for split_name, vals in macro.items():
        if vals:
            lines.append(f"| {split_name} | {sum(vals)/len(vals):.3f} |")
        else:
            lines.append(f"| {split_name} | n/a |")

    lines.extend(
        [
            "",
            "## How to read this",
            "",
            "- **Accuracy drop** from clean → L1 → L2 is the generalization gap.",
            "- **Review rate** rising under shift means the confidence layer is catching uncertain cases.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", default="all", help="A | Rest | all")
    parser.add_argument("--products", nargs="+", default=None)
    parser.add_argument("--shifts-root", type=Path, default=ROOT / "data" / "shifts")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "shift_eval.json")
    parser.add_argument("--summary-out", type=Path, default=ROOT / "reports" / "shift_eval_summary.md")
    parser.add_argument("--limit", type=int, default=30, help="Max images per product/split")
    args = parser.parse_args()

    products = resolve_products(args.wave, args.products)
    pipeline = DefectPipeline()
    report = {
        "limit_per_split": args.limit,
        "products_evaluated": products,
        "products": {},
    }

    splits = {
        "clean": args.shifts_root / "test_clean",
        "L1": args.shifts_root / "test_shift_L1",
        "L2": args.shifts_root / "test_shift_L2",
    }

    for product in products:
        report["products"][product] = {}
        for split_name, split_root in splits.items():
            if not (split_root / product).exists():
                report["products"][product][split_name] = {"error": f"missing {split_root / product}"}
                continue
            report["products"][product][split_name] = eval_split(
                pipeline, split_root, product, args.limit
            )
        # Free GPU/CPU memory between products (PatchCore banks are large)
        pipeline.registry._cache.clear()

        # Checkpoint partial results so a crash doesn't lose everything
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = build_summary(report)
    args.summary_out.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"wrote {args.out}")
    print(f"wrote {args.summary_out}")


if __name__ == "__main__":
    main()
