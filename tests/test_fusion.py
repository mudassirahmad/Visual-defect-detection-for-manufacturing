import numpy as np

from vdd.config import Thresholds
from vdd.inference.fusion import fuse
from vdd.models.patchcore import AnomalyResult
from vdd.models.router import RouterResult
from vdd.models.yolo_detector import Detection


def test_known_defect_decision():
    result = fuse(
        router=RouterResult("bottle", 0.9),
        detections=[Detection("contamination", 0.88, (0.1, 0.1, 0.4, 0.4))],
        anomaly=AnomalyResult(score=0.7, heatmap=None),
        thresholds=Thresholds(),
        router_threshold=0.55,
    )
    assert result.decision == "defect"
    assert result.needs_review is False


def test_unknown_anomaly_decision():
    result = fuse(
        router=RouterResult("cable", 0.8),
        detections=[],
        anomaly=AnomalyResult(score=0.8, heatmap=None),
        thresholds=Thresholds(),
        router_threshold=0.55,
    )
    assert result.decision == "unknown_anomaly"


def test_ok_decision():
    result = fuse(
        router=RouterResult("pill", 0.85),
        detections=[],
        anomaly=AnomalyResult(score=0.1, heatmap=None),
        thresholds=Thresholds(),
        router_threshold=0.55,
    )
    assert result.decision == "ok"


def test_low_router_needs_review():
    result = fuse(
        router=RouterResult("unknown", 0.2),
        detections=[],
        anomaly=AnomalyResult(score=0.1, heatmap=None),
        thresholds=Thresholds(),
        router_threshold=0.55,
    )
    assert result.decision == "unsupported"
    assert result.needs_review is True
