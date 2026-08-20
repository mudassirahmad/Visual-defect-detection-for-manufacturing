"""Per-product YOLO defect detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vdd.config import ProductConfig


@dataclass
class Detection:
    label: str
    confidence: float
    # xyxy normalized 0-1 for API stability across sizes
    box_xyxy: tuple[float, float, float, float]


class YoloDetector:
    def __init__(self, product: ProductConfig, demo_allowed: bool = True):
        self.product = product
        self.demo = True
        self.model = None

        if product.yolo_ready:
            try:
                from ultralytics import YOLO

                self.model = YOLO(str(product.yolo_weights))
                self.demo = False
            except Exception:
                if not demo_allowed:
                    raise
                self.demo = True
        elif not demo_allowed:
            raise FileNotFoundError(f"YOLO weights missing: {product.yolo_weights}")

    def predict(self, image_bgr: np.ndarray, conf_threshold: float | None = None) -> list[Detection]:
        thr = conf_threshold if conf_threshold is not None else self.product.thresholds.yolo_conf
        if self.demo or self.model is None:
            return self._demo_predict(image_bgr, thr)

        h, w = image_bgr.shape[:2]
        results = self.model.predict(image_bgr, conf=thr, verbose=False)
        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        names = result.names or {}
        if result.boxes is None:
            return detections

        for box in result.boxes:
            xyxy = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = names.get(cls_id, str(cls_id))
            detections.append(
                Detection(
                    label=label,
                    confidence=conf,
                    box_xyxy=(xyxy[0] / w, xyxy[1] / h, xyxy[2] / w, xyxy[3] / h),
                )
            )
        return detections

    def _demo_predict(self, image_bgr: np.ndarray, thr: float) -> list[Detection]:
        gray = image_bgr.mean(axis=2)
        variance = float(gray.var())
        if variance < 800:
            return []

        classes = self.product.defect_classes or ["defect"]
        label = classes[int(variance) % len(classes)]
        conf = min(0.4 + (variance % 50) / 100.0, 0.92)
        if conf < thr:
            return []
        return [
            Detection(
                label=label,
                confidence=conf,
                box_xyxy=(0.3, 0.3, 0.7, 0.7),
            )
        ]
