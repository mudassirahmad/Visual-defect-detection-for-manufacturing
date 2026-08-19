"""End-to-end predict pipeline used by the API."""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from vdd.config import load_config
from vdd.inference.fusion import FusionResult, fuse
from vdd.models.loader import ModelRegistry
from vdd.models.router import RouterResult
from vdd.models.yolo_detector import Detection


@dataclass
class PredictResponse:
    product_id: str
    decision: str
    detections: list[dict]
    anomaly_score: float
    confidence: float | None = None
    needs_review: bool | None = None
    reasons: list[str] = field(default_factory=list)
    router: dict | None = None
    heatmap_png_base64: str | None = None
    overlay_png_base64: str | None = None
    latency_ms: float = 0.0
    demo_mode: bool = False
    model_status: dict | None = None
    anomaly_raw_score: float | None = None
    anomaly_threshold: float | None = None


class DefectPipeline:
    def __init__(self, registry: ModelRegistry | None = None):
        self.registry = registry or ModelRegistry(load_config())

    def predict(
        self,
        image_bgr: np.ndarray,
        product_override: str | None = None,
        with_confidence: bool = True,
        return_heatmap: bool = True,
        return_overlay: bool = True,
    ) -> PredictResponse:
        t0 = time.perf_counter()

        if product_override:
            router = RouterResult(product_id=product_override, confidence=1.0, demo=False)
            override = True
        else:
            router = self.registry.router.predict(image_bgr)
            override = False

        # Unsupported / disabled products
        try:
            models = self.registry.get_models(router.product_id)
        except KeyError:
            latency = (time.perf_counter() - t0) * 1000
            return PredictResponse(
                product_id=router.product_id,
                decision="unsupported",
                detections=[],
                anomaly_score=0.0,
                confidence=router.confidence,
                needs_review=True,
                reasons=["product_not_enabled_or_unknown"],
                router={"product_id": router.product_id, "confidence": router.confidence, "override": override},
                latency_ms=latency,
                demo_mode=router.demo,
            )

        detections = models.yolo.predict(image_bgr, conf_threshold=models.product.thresholds.yolo_conf)
        anomaly = models.patchcore.predict(image_bgr, return_heatmap=return_heatmap)

        fusion: FusionResult = fuse(
            router=router,
            detections=detections,
            anomaly=anomaly,
            thresholds=models.product.thresholds,
            router_threshold=self.registry.config.router.confidence_threshold,
        )

        # If override was used, don't mark unsupported for low router conf
        if override and fusion.decision == "unsupported":
            fusion.decision = "ok" if not detections and anomaly.score < models.product.thresholds.anomaly else fusion.decision
            fusion.needs_review = False if fusion.decision != "unsupported" else True

        heatmap_b64 = None
        if return_heatmap and anomaly.heatmap is not None:
            heatmap_b64 = _heatmap_to_png_b64(anomaly.heatmap)

        overlay_b64 = None
        if return_overlay:
            overlay_b64 = _overlay_to_png_b64(image_bgr, detections, anomaly.heatmap)

        latency = (time.perf_counter() - t0) * 1000
        demo = router.demo or models.yolo.demo or models.patchcore.demo

        resp = PredictResponse(
            product_id=models.product.product_id,
            decision=fusion.decision,
            detections=[asdict(d) for d in detections],
            anomaly_score=anomaly.score,
            router={
                "product_id": router.product_id,
                "confidence": router.confidence,
                "override": override,
                "demo": router.demo,
            },
            heatmap_png_base64=heatmap_b64,
            overlay_png_base64=overlay_b64,
            latency_ms=round(latency, 2),
            demo_mode=demo,
            model_status={
                "router": "demo" if router.demo else "real",
                "yolo": "demo" if models.yolo.demo else "real",
                "patchcore": "demo" if models.patchcore.demo else "real",
            },
            anomaly_raw_score=anomaly.raw_score,
            anomaly_threshold=anomaly.threshold,
        )

        if with_confidence:
            resp.confidence = fusion.confidence
            resp.needs_review = fusion.needs_review
            resp.reasons = fusion.reasons

        return resp


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes")
    return image


def _heatmap_to_png_b64(heatmap: np.ndarray) -> str:
    norm = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    ok, buf = cv2.imencode(".png", color)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _overlay_to_png_b64(
    image_bgr: np.ndarray,
    detections: list[Detection],
    heatmap: np.ndarray | None,
) -> str:
    out = image_bgr.copy()
    h, w = out.shape[:2]

    if heatmap is not None:
        heat = cv2.resize(heatmap, (w, h))
        heat_u8 = (np.clip(heat, 0, 1) * 255).astype(np.uint8)
        color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        out = cv2.addWeighted(out, 0.65, color, 0.35, 0)

    for det in detections:
        x1, y1, x2, y2 = det.box_xyxy
        p1 = (int(x1 * w), int(y1 * h))
        p2 = (int(x2 * w), int(y2 * h))
        cv2.rectangle(out, p1, p2, (0, 255, 0), 2)
        cv2.putText(
            out,
            f"{det.label} {det.confidence:.2f}",
            (p1[0], max(20, p1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".png", out)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")
