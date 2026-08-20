"""FastAPI entrypoint: /predict and /predict_with_confidence."""

from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse

from vdd import __version__
from vdd.api.schemas import HealthOut, PredictOut, ProductOut
from vdd.db.logging import PredictionStore
from vdd.inference.pipeline import DefectPipeline, decode_image_bytes
from vdd.models.loader import ModelRegistry

registry = ModelRegistry()
pipeline = DefectPipeline(registry)
store = PredictionStore()

app = FastAPI(
    title="Visual Defect Detection API",
    version=__version__,
    description="YOLO (known defects) + PatchCore (unknown anomalies) + confidence routing",
)


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    enabled = list(registry.config.enabled_products().keys())
    return HealthOut(
        status="ok",
        version=__version__,
        demo_mode_default=registry.config.demo_mode_if_missing_weights,
        enabled_products=enabled,
    )


@app.get("/products", response_model=list[ProductOut])
def products() -> list[ProductOut]:
    return [ProductOut(**row) for row in registry.list_enabled()]


@app.get("/metrics/summary")
def metrics_summary() -> dict:
    return store.summary()


async def _run_predict(
    file: UploadFile,
    product_id: str | None,
    with_confidence: bool,
    return_heatmap: bool,
) -> PredictOut:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        image = decode_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    override = product_id.strip() if product_id else None
    if override == "":
        override = None

    result = pipeline.predict(
        image_bgr=image,
        product_override=override,
        with_confidence=with_confidence,
        return_heatmap=return_heatmap,
        return_overlay=True,
    )

    log_id = store.log(
        image_bytes=data,
        product_id=result.product_id,
        decision=result.decision,
        confidence=result.confidence,
        anomaly_score=result.anomaly_score,
        needs_review=bool(result.needs_review),
        demo_mode=result.demo_mode,
        latency_ms=result.latency_ms,
        reasons=result.reasons,
    )

    payload = result.__dict__.copy()
    payload["log_id"] = log_id
    return PredictOut(**payload)


@app.post("/predict", response_model=PredictOut)
async def predict(
    file: UploadFile = File(...),
    product_id: str | None = Form(default=None),
    return_heatmap: bool = Form(default=True),
) -> PredictOut:
    """Normal inference (still returns confidence fields for convenience)."""
    return await _run_predict(file, product_id, with_confidence=True, return_heatmap=return_heatmap)


@app.post("/predict_with_confidence", response_model=PredictOut)
async def predict_with_confidence(
    file: UploadFile = File(...),
    product_id: str | None = Form(default=None),
    return_heatmap: bool = Form(default=True),
) -> PredictOut:
    """Explicit confidence mode: confidence + needs_review + reasons."""
    return await _run_predict(file, product_id, with_confidence=True, return_heatmap=return_heatmap)
