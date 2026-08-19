"""Shared product lists for training / packing / eval scripts.

Default is the full MVTec AD set (15 products).
Optional aliases --wave A / Rest remain for partial runs.
"""

from __future__ import annotations

# Historical aliases (optional subset runs)
WAVE_A = ["bottle", "cable", "metal_nut", "pill"]
WAVE_REST = [
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]

ALL_PRODUCTS = WAVE_A + WAVE_REST


def resolve_products(wave: str | None, products: list[str] | None) -> list[str]:
    """Return product ids. Default / 'all' → full MVTec AD set."""
    if products:
        return list(products)
    if wave is None or wave.lower() in {"all", "*", "full", "mvtec"}:
        return list(ALL_PRODUCTS)
    if wave.lower() in {"rest", "b", "remaining"}:
        return list(WAVE_REST)
    if wave.lower() in {"a", "wave_a"}:
        return list(WAVE_A)
    raise ValueError(f"Unknown wave={wave!r}. Use all | A | Rest, or pass --products.")
