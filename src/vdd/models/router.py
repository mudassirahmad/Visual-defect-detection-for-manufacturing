"""Product router: image → product_id (+ confidence)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vdd.config import RouterConfig


@dataclass
class RouterResult:
    product_id: str
    confidence: float
    demo: bool = False


class ProductRouter:
    """Loads a trained classifier when weights exist; otherwise uses a color-hash demo heuristic."""

    def __init__(self, config: RouterConfig, demo_allowed: bool = True):
        self.config = config
        self.demo_allowed = demo_allowed
        self.model = None
        self.demo = True

        if config.ready:
            try:
                import torch

                self.model = torch.jit.load(str(config.weights), map_location="cpu")
                self.model.eval()
                self.demo = False
            except Exception:
                if not demo_allowed:
                    raise
                self.demo = True
        elif not demo_allowed:
            raise FileNotFoundError(f"Router weights missing: {config.weights}")

    def predict(self, image_bgr: np.ndarray) -> RouterResult:
        if self.demo or self.model is None:
            return self._demo_predict(image_bgr)

        import torch
        from torchvision import transforms

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tfm = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((self.config.image_size, self.config.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        tensor = tfm(rgb).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        idx = int(probs.argmax())
        classes = self.config.classes
        product_id = classes[idx] if idx < len(classes) else "unknown"
        return RouterResult(product_id=product_id, confidence=float(probs[idx]), demo=False)

    def _demo_predict(self, image_bgr: np.ndarray) -> RouterResult:
        enabled = [c for c in self.config.classes if c != "unknown"]
        if not enabled:
            return RouterResult(product_id="unknown", confidence=0.0, demo=True)

        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        mean_h = float(hsv[:, :, 0].mean())
        idx = int(mean_h) % len(enabled)
        conf = 0.6 + (mean_h % 17) / 100.0
        return RouterResult(product_id=enabled[idx], confidence=min(conf, 0.95), demo=True)
