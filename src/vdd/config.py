"""Load and resolve configs/products.yaml against the project root."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "products.yaml"


@dataclass
class Thresholds:
    yolo_conf: float = 0.35
    anomaly: float = 0.55
    review: float = 0.45
    router: float = 0.55


@dataclass
class ProductConfig:
    product_id: str
    enabled: bool
    wave: str
    display_name: str
    yolo_weights: Path
    patchcore_dir: Path
    defect_classes: list[str] = field(default_factory=list)
    thresholds: Thresholds = field(default_factory=Thresholds)

    @property
    def yolo_ready(self) -> bool:
        return self.yolo_weights.is_file()

    @property
    def patchcore_ready(self) -> bool:
        return self.patchcore_dir.is_dir() and any(self.patchcore_dir.iterdir())


@dataclass
class RouterConfig:
    weights: Path
    classes: list[str]
    confidence_threshold: float
    image_size: int

    @property
    def ready(self) -> bool:
        return self.weights.is_file()


@dataclass
class AppConfig:
    project_name: str
    dataset_root: Path
    models_root: Path
    demo_mode_if_missing_weights: bool
    router: RouterConfig
    products: dict[str, ProductConfig]
    defaults: Thresholds

    def enabled_products(self) -> dict[str, ProductConfig]:
        return {k: v for k, v in self.products.items() if v.enabled}


def _as_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _merge_thresholds(raw: dict[str, Any] | None, defaults: Thresholds) -> Thresholds:
    raw = raw or {}
    return Thresholds(
        yolo_conf=float(raw.get("yolo_conf", defaults.yolo_conf)),
        anomaly=float(raw.get("anomaly", defaults.anomaly)),
        review=float(raw.get("review", defaults.review)),
        router=float(raw.get("router", defaults.router)),
    )


def load_config(path: Path | None = None) -> AppConfig:
    config_path = path or DEFAULT_CONFIG
    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    project = raw["project"]
    defaults = _merge_thresholds(raw.get("defaults", {}).get("thresholds"), Thresholds())

    router_raw = raw["router"]
    router = RouterConfig(
        weights=_as_path(router_raw["weights"]),
        classes=list(router_raw["classes"]),
        confidence_threshold=float(router_raw.get("confidence_threshold", defaults.router)),
        image_size=int(router_raw.get("image_size", 224)),
    )

    products: dict[str, ProductConfig] = {}
    for product_id, pdata in raw["products"].items():
        products[product_id] = ProductConfig(
            product_id=product_id,
            enabled=bool(pdata.get("enabled", False)),
            wave=str(pdata.get("wave", "?")),
            display_name=str(pdata.get("display_name", product_id)),
            yolo_weights=_as_path(pdata["yolo_weights"]),
            patchcore_dir=_as_path(pdata["patchcore_dir"]),
            defect_classes=list(pdata.get("defect_classes") or []),
            thresholds=_merge_thresholds(pdata.get("thresholds"), defaults),
        )

    return AppConfig(
        project_name=project["name"],
        dataset_root=_as_path(project["dataset_root"]),
        models_root=_as_path(project["models_root"]),
        demo_mode_if_missing_weights=bool(project.get("demo_mode_if_missing_weights", True)),
        router=router,
        products=products,
        defaults=defaults,
    )
