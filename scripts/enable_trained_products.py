"""Flip products.yaml enabled:true when YOLO + PatchCore weights exist locally
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "products.yaml"


def main() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    products = raw["products"]
    changed = []
    for pid, pdata in products.items():
        yolo = ROOT / pdata["yolo_weights"]
        pc_dir = ROOT / pdata["patchcore_dir"]
        pc_ready = pc_dir.is_dir() and (
            (pc_dir / "model.ckpt").exists()
            or any(pc_dir.glob("*.ckpt"))
            or any(pc_dir.glob("*.pt"))
        )
        should_enable = yolo.is_file() and pc_ready
        if should_enable and not pdata.get("enabled", False):
            pdata["enabled"] = True
            changed.append(pid)
        print(f"{pid:12} yolo={yolo.is_file()} patchcore={pc_ready} enabled={pdata.get('enabled')}")

    CONFIG.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"updated enabled for: {changed or '(none new)'}")


if __name__ == "__main__":
    main()
