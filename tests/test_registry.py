from vdd.config import load_config
from vdd.models.loader import ModelRegistry


def test_wave_a_enabled():
    cfg = load_config()
    enabled = cfg.enabled_products()
    assert set(enabled) == {"bottle", "cable", "metal_nut", "pill"}


def test_disabled_product_raises():
    reg = ModelRegistry()
    try:
        reg.get_product("transistor")
        assert False, "expected KeyError"
    except KeyError as exc:
        assert "not enabled" in str(exc)


def test_list_enabled_paths():
    reg = ModelRegistry()
    rows = reg.list_enabled()
    assert len(rows) == 4
    assert {r["product_id"] for r in rows} == {"bottle", "cable", "metal_nut", "pill"}
