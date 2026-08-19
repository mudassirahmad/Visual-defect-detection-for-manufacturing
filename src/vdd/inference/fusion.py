"""Fuse YOLO + PatchCore + router into a final decision + confidence."""

from __future__ import annotations

from dataclasses import dataclass, field

from vdd.config import Thresholds
from vdd.models.patchcore import AnomalyResult
from vdd.models.router import RouterResult
from vdd.models.yolo_detector import Detection


@dataclass
class FusionResult:
    decision: str  # ok | defect | unknown_anomaly | unsupported
    confidence: float
    needs_review: bool
    reasons: list[str] = field(default_factory=list)
    max_yolo_conf: float = 0.0
    anomaly_score: float = 0.0


def fuse(
    router: RouterResult,
    detections: list[Detection],
    anomaly: AnomalyResult,
    thresholds: Thresholds,
    router_threshold: float,
) -> FusionResult:
    reasons: list[str] = []

    if router.product_id == "unknown" or router.confidence < router_threshold:
        reasons.append(f"router_low_conf_{router.confidence:.2f}")
        return FusionResult(
            decision="unsupported",
            confidence=router.confidence,
            needs_review=True,
            reasons=reasons,
            anomaly_score=anomaly.score,
        )

    max_yolo = max((d.confidence for d in detections), default=0.0)
    anomaly_score = anomaly.score
    yolo_thr = thresholds.yolo_conf
    anom_thr = thresholds.anomaly
    review_thr = thresholds.review

    # Strong known defect
    if max_yolo >= yolo_thr and max_yolo >= review_thr + 0.1:
        top = max(detections, key=lambda d: d.confidence)
        reasons.append(f"yolo_{top.label}_{top.confidence:.2f}")
        if anomaly_score >= anom_thr:
            reasons.append(f"anomaly_agree_{anomaly_score:.2f}")
        return FusionResult(
            decision="defect",
            confidence=max_yolo,
            needs_review=False,
            reasons=reasons,
            max_yolo_conf=max_yolo,
            anomaly_score=anomaly_score,
        )

    # Unknown anomaly: weak/no YOLO but high anomaly
    if max_yolo < yolo_thr and anomaly_score >= anom_thr:
        reasons.append(f"anomaly_high_{anomaly_score:.2f}")
        reasons.append("no_strong_yolo")
        conf = anomaly_score
        needs_review = anomaly_score < anom_thr + 0.15
        return FusionResult(
            decision="unknown_anomaly",
            confidence=conf,
            needs_review=needs_review,
            reasons=reasons,
            max_yolo_conf=max_yolo,
            anomaly_score=anomaly_score,
        )

    # Borderline band → human review
    borderline_yolo = yolo_thr * 0.7 <= max_yolo < yolo_thr + 0.15
    borderline_anom = anom_thr * 0.7 <= anomaly_score < anom_thr + 0.15
    if borderline_yolo or borderline_anom or (max_yolo > 0 and max_yolo < review_thr):
        if max_yolo > 0:
            reasons.append(f"yolo_borderline_{max_yolo:.2f}")
        if anomaly_score > 0:
            reasons.append(f"anomaly_borderline_{anomaly_score:.2f}")
        return FusionResult(
            decision="defect" if max_yolo >= yolo_thr else "unknown_anomaly" if anomaly_score >= anom_thr else "ok",
            confidence=max(max_yolo, anomaly_score, 0.35),
            needs_review=True,
            reasons=reasons or ["borderline_scores"],
            max_yolo_conf=max_yolo,
            anomaly_score=anomaly_score,
        )

    # Clean part
    conf = 1.0 - max(anomaly_score, max_yolo)
    reasons.append("low_yolo_low_anomaly")
    return FusionResult(
        decision="ok",
        confidence=max(conf, 0.5),
        needs_review=False,
        reasons=reasons,
        max_yolo_conf=max_yolo,
        anomaly_score=anomaly_score,
    )
