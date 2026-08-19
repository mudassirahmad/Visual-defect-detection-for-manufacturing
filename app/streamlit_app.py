"""Streamlit UI: upload a part photo, see YOLO boxes + PatchCore heatmap."""

from __future__ import annotations

import base64
import os
from io import BytesIO

import requests
import streamlit as st
from PIL import Image

DEFAULT_API = os.getenv("API_URL", "http://localhost:8000")
API_URL = st.sidebar.text_input("API URL", DEFAULT_API)


def api_get(path: str):
    r = requests.get(f"{API_URL}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


def api_predict(file_bytes: bytes, filename: str, product_id: str | None, with_confidence: bool):
    endpoint = "/predict_with_confidence" if with_confidence else "/predict"
    files = {"file": (filename, file_bytes, "application/octet-stream")}
    data = {"return_heatmap": "true"}
    if product_id and product_id != "auto":
        data["product_id"] = product_id
    r = requests.post(f"{API_URL}{endpoint}", files=files, data=data, timeout=180)
    r.raise_for_status()
    return r.json()


def _b64_image(data: str | None):
    if not data:
        return None
    return Image.open(BytesIO(base64.b64decode(data)))


st.set_page_config(page_title="Visual Defect Detection", layout="wide")
st.title("Visual Defect Detection for Manufacturing")
st.caption("YOLO (known defects) + PatchCore (unknown anomalies) + confidence / human review")

tab_inspect, tab_monitor = st.tabs(["Inspect", "Monitoring"])

with tab_inspect:
    try:
        products = api_get("/products")
        health = api_get("/health")
    except Exception as exc:
        st.error(f"Cannot reach API at {API_URL}. Start it with uvicorn. ({exc})")
        st.stop()

    st.info(
        f"API v{health['version']} · enabled: {', '.join(health['enabled_products'])}"
    )

    product_options = ["auto"] + [p["product_id"] for p in products]
    col_l, col_r = st.columns([1, 1])

    with col_l:
        product_choice = st.selectbox(
            "Product (auto = router)",
            product_options,
            help="Auto uses the product router. Override if the router is wrong.",
        )
        with_confidence = st.checkbox("Use /predict_with_confidence", value=True)
        uploaded = st.file_uploader("Upload part image", type=["png", "jpg", "jpeg", "bmp"])

    if uploaded:
        raw = uploaded.getvalue()
        with col_l:
            st.image(raw, caption="Input", use_container_width=True)

        if st.button("Run inspection", type="primary"):
            with st.spinner("Running router → YOLO → PatchCore → fusion..."):
                try:
                    result = api_predict(raw, uploaded.name, product_choice, with_confidence)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    st.stop()

            with col_r:
                st.subheader(f"Decision: `{result['decision']}`")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Product", result["product_id"])
                m2.metric("Anomaly (norm)", f"{result['anomaly_score']:.3f}")
                m3.metric("Confidence", f"{(result.get('confidence') or 0):.3f}")
                m4.metric("Latency", f"{result['latency_ms']:.0f} ms")

                status = result.get("model_status") or {}
                st.write(
                    f"**Models:** router=`{status.get('router', '?')}` · "
                    f"YOLO=`{status.get('yolo', '?')}` · "
                    f"PatchCore=`{status.get('patchcore', '?')}`"
                )
                if status.get("patchcore") == "real":
                    st.success("PatchCore is live (real anomalib checkpoint)")
                else:
                    st.warning("PatchCore is in demo mode — checkpoint not loaded")

                if result.get("needs_review"):
                    st.warning("Flagged for human review")
                if result.get("demo_mode"):
                    st.caption("At least one model is still in demo mode.")

                if result.get("anomaly_raw_score") is not None:
                    st.caption(
                        f"PatchCore raw score={result['anomaly_raw_score']:.2f} · "
                        f"trained threshold={result.get('anomaly_threshold')}"
                    )

                overlay = _b64_image(result.get("overlay_png_base64"))
                heat = _b64_image(result.get("heatmap_png_base64"))
                if overlay is not None or heat is not None:
                    c_over, c_heat = st.columns(2)
                    if overlay is not None:
                        c_over.image(overlay, caption="Overlay (YOLO boxes + PatchCore heat)", use_container_width=True)
                    if heat is not None:
                        c_heat.image(heat, caption="PatchCore anomaly heatmap only", use_container_width=True)

                st.write("Router", result.get("router"))
                st.write("YOLO detections", result.get("detections"))
                st.write("Fusion reasons", result.get("reasons"))

with tab_monitor:
    st.subheader("Prediction monitoring")
    try:
        summary = api_get("/metrics/summary")
    except Exception as exc:
        st.error(f"Metrics unavailable: {exc}")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total predictions", summary["total"])
    c2.metric("Defect rate", f"{summary['defect_rate'] * 100:.1f}%")
    c3.metric("Review rate", f"{summary['review_rate'] * 100:.1f}%")
    c4.metric("Avg latency", f"{summary['avg_latency_ms']:.0f} ms")

    st.write("By product", summary.get("by_product", {}))
    st.write("By decision", summary.get("by_decision", {}))
    st.caption(
        "After you run domain-shift eval scripts, drop CSV/JSON into reports/ "
        "and extend this tab with known vs shifted accuracy charts."
    )
