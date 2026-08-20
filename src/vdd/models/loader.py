"""Lazy cache: product_id → loaded YOLO + PatchCore models."""

from __future__ import annotations

from dataclasses import dataclass

from vdd.config import AppConfig, ProductConfig, load_config
from vdd.models.patchcore import PatchCoreDetector
from vdd.models.router import ProductRouter
from vdd.models.yolo_detector import YoloDetector


@dataclass
class ProductModels:
    product: ProductConfig
    yolo: YoloDetector
    patchcore: PatchCoreDetector


class ModelRegistry:
    """
    This is the answer to 'which weights do we pass?':
    router/override → product_id → products.yaml paths → cached loaders.
    """

    def __init__(self, config: AppConfig | None = None):
        self.config = config or load_config()
        self.router = ProductRouter(
            self.config.router,
            demo_allowed=self.config.demo_mode_if_missing_weights,
        )
        self._cache: dict[str, ProductModels] = {}

    def get_product(self, product_id: str) -> ProductConfig:
        if product_id not in self.config.products:
            raise KeyError(f"Unknown product_id: {product_id}")
        product = self.config.products[product_id]
        if not product.enabled:
            raise KeyError(f"Product '{product_id}' is not enabled yet (wave {product.wave})")
        return product

    def get_models(self, product_id: str) -> ProductModels:
        if product_id in self._cache:
            return self._cache[product_id]

        product = self.get_product(product_id)
        demo = self.config.demo_mode_if_missing_weights
        bundle = ProductModels(
            product=product,
            yolo=YoloDetector(product, demo_allowed=demo),
            patchcore=PatchCoreDetector(product, demo_allowed=demo),
        )
        self._cache[product_id] = bundle
        return bundle

    def list_enabled(self) -> list[dict]:
        rows = []
        for pid, p in self.config.enabled_products().items():
            rows.append(
                {
                    "product_id": pid,
                    "display_name": p.display_name,
                    "wave": p.wave,
                    "defect_classes": p.defect_classes,
                    "yolo_ready": p.yolo_ready,
                    "patchcore_ready": p.patchcore_ready,
                }
            )
        return rows
