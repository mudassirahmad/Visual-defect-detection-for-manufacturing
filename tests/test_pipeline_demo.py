from pathlib import Path

import cv2
import numpy as np

from vdd.inference.pipeline import DefectPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_on_mvtec_image():
    sample = ROOT / "dataset" / "bottle" / "test" / "good" / "000.png"
    if not sample.exists():
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[:] = (40, 80, 120)
    else:
        image = cv2.imread(str(sample))
        assert image is not None

    pipe = DefectPipeline()
    result = pipe.predict(image, product_override="bottle", with_confidence=True)
    assert result.product_id == "bottle"
    assert result.decision in {"ok", "defect", "unknown_anomaly", "unsupported"}
    assert result.model_status is not None
    assert set(result.model_status) >= {"router", "yolo", "patchcore"}
    assert result.latency_ms >= 0
    # With Wave A weights present, models should be real (not demo)
    weights_present = (ROOT / "models" / "yolo" / "bottle" / "best.pt").exists()
    if weights_present:
        assert result.model_status["yolo"] == "real"
        assert result.demo_mode is False
