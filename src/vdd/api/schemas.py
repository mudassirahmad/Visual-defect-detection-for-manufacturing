from __future__ import annotations

from pydantic import BaseModel, Field


class DetectionOut(BaseModel):
    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]


class RouterOut(BaseModel):
    product_id: str
    confidence: float
    override: bool = False
    demo: bool = False


class PredictOut(BaseModel):
    product_id: str
    decision: str
    detections: list[DetectionOut]
    anomaly_score: float
    confidence: float | None = None
    needs_review: bool | None = None
    reasons: list[str] = Field(default_factory=list)
    router: RouterOut | None = None
    heatmap_png_base64: str | None = None
    overlay_png_base64: str | None = None
    latency_ms: float = 0.0
    demo_mode: bool = False
    log_id: int | None = None
    model_status: dict[str, str] | None = None
    anomaly_raw_score: float | None = None
    anomaly_threshold: float | None = None


class ProductOut(BaseModel):
    product_id: str
    display_name: str
    wave: str
    defect_classes: list[str]
    yolo_ready: bool
    patchcore_ready: bool


class HealthOut(BaseModel):
    status: str
    version: str
    demo_mode_default: bool
    enabled_products: list[str]
