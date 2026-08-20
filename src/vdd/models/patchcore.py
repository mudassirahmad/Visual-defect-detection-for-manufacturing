"""Per-product PatchCore anomaly scorer (anomalib Lightning .ckpt or demo)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vdd.config import ProductConfig


def _shim_numpy_sctypes() -> None:
    """imgaug (pulled in by anomalib 1.2) still expects np.sctypes on NumPy 2."""
    if hasattr(np, "sctypes"):
        return
    np.sctypes = {  # type: ignore[attr-defined]
        "float": [np.float16, np.float32, np.float64],
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "complex": [np.complex64, np.complex128],
        "others": [bool, object, bytes, str, np.void],
    }


@dataclass
class AnomalyResult:
    score: float
    heatmap: np.ndarray | None
    demo: bool = False
    raw_score: float | None = None
    threshold: float | None = None


class PatchCoreDetector:
    def __init__(self, product: ProductConfig, demo_allowed: bool = True):
        self.product = product
        self.demo = True
        self.model = None
        self.transform = None
        self.score_min = 0.0
        self.score_max = 1.0
        self.map_min = 0.0
        self.map_max = 1.0
        self.image_threshold = 0.5
        self.ckpt_path = None

        if product.patchcore_ready:
            try:
                self._try_load_anomalib()
            except Exception as exc:
                print(f"[patchcore] failed to load for {product.product_id}: {exc}")
                if not demo_allowed:
                    raise
                self.demo = True
        elif not demo_allowed:
            raise FileNotFoundError(f"PatchCore dir missing/empty: {product.patchcore_dir}")

    def _find_checkpoint(self) -> Path:
        preferred = self.product.patchcore_dir / "model.ckpt"
        if preferred.is_file():
            return preferred
        candidates = sorted(self.product.patchcore_dir.glob("*.ckpt"))
        candidates += sorted(self.product.patchcore_dir.glob("*.pt"))
        candidates += sorted(self.product.patchcore_dir.rglob("*.ckpt"))
        if not candidates:
            raise FileNotFoundError(f"No PatchCore checkpoint under {self.product.patchcore_dir}")
        return max(candidates, key=lambda p: (0 if "anomalib_runs" in str(p) else 1, p.stat().st_mtime))

    def _try_load_anomalib(self) -> None:
        _shim_numpy_sctypes()
        import torch
        from anomalib.models import Patchcore

        ckpt_path = self._find_checkpoint()
        self.ckpt_path = ckpt_path

        if ckpt_path.suffix == ".pt":
            try:
                self.model = torch.jit.load(str(ckpt_path), map_location="cpu")
                self.model.eval()
                self.demo = False
                self.transform = None
                return
            except Exception:
                pass

        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.transform = raw.get("transform")

        model = Patchcore.load_from_checkpoint(
            str(ckpt_path), map_location="cpu", weights_only=False
        )
        model.eval()
        self.model = model

        if hasattr(model, "image_threshold") and hasattr(model.image_threshold, "value"):
            self.image_threshold = float(model.image_threshold.value)

        sd = model.state_dict()
        if "pred_scores_normalization_metrics.min" in sd:
            self.score_min = float(sd["pred_scores_normalization_metrics.min"])
            self.score_max = float(sd["pred_scores_normalization_metrics.max"])
        elif "normalization_metrics.pred_scores.min" in sd:
            self.score_min = float(sd["normalization_metrics.pred_scores.min"])
            self.score_max = float(sd["normalization_metrics.pred_scores.max"])

        if "anomaly_maps_normalization_metrics.min" in sd:
            self.map_min = float(sd["anomaly_maps_normalization_metrics.min"])
            self.map_max = float(sd["anomaly_maps_normalization_metrics.max"])
        elif "normalization_metrics.anomaly_maps.min" in sd:
            self.map_min = float(sd["normalization_metrics.anomaly_maps.min"])
            self.map_max = float(sd["normalization_metrics.anomaly_maps.max"])

        self.demo = False

    def _preprocess(self, image_bgr: np.ndarray):
        import torch

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        if self.transform is not None:
            tensor = self.transform(tensor)
        else:
            from torchvision.transforms import v2

            tensor = v2.Compose(
                [
                    v2.Resize((256, 256), antialias=True),
                    v2.CenterCrop(224),
                    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )(tensor)
        return tensor.unsqueeze(0)

    @staticmethod
    def _norm01(value: float, vmin: float, vmax: float) -> float:
        if vmax <= vmin:
            return float(np.clip(value, 0.0, 1.0))
        return float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))

    def predict(self, image_bgr: np.ndarray, return_heatmap: bool = True) -> AnomalyResult:
        if self.demo or self.model is None:
            return self._demo_predict(image_bgr, return_heatmap)

        import torch

        x = self._preprocess(image_bgr)
        with torch.no_grad():
            inner = getattr(self.model, "model", self.model)
            out = inner(x)

        if isinstance(out, dict):
            raw = float(out["pred_score"].reshape(-1)[0].cpu())
            amap = out.get("anomaly_map")
        else:
            raw = float(getattr(out, "pred_score").reshape(-1)[0].cpu())
            amap = getattr(out, "anomaly_map", None)

        score = self._norm01(raw, self.score_min, self.score_max)
        heatmap = None
        if return_heatmap and amap is not None:
            heat = amap.squeeze().detach().cpu().numpy().astype(np.float32)
            heatmap = np.clip(
                (heat - self.map_min) / (self.map_max - self.map_min + 1e-08),
                0.0,
                1.0,
            )

        return AnomalyResult(
            score=score,
            heatmap=heatmap,
            demo=False,
            raw_score=raw,
            threshold=self.image_threshold,
        )

    def _demo_predict(self, image_bgr: np.ndarray, return_heatmap: bool) -> AnomalyResult:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        residual = np.abs(gray - blur)
        residual = residual / (residual.max() + 1e-08)
        score = float(np.percentile(residual, 95))
        heatmap = residual if return_heatmap else None
        return AnomalyResult(score=min(score, 1.0), heatmap=heatmap, demo=True)
