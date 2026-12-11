"""Landing page for the YOLO real-time detection research app."""

import os
from pathlib import Path

import streamlit as st

from app.components.ui_utils import get_settings

st.set_page_config(page_title="YOLO Real-Time Detection", page_icon="🎯", layout="wide")

settings = get_settings()
st.title("🎯 YOLO Real-Time Detection")
st.markdown(
    "A real-time object detection demo and reproducible benchmarking workspace "
    "for computer-vision research."
)
st.caption(f"Default model: `{settings.default_model}` · Seed: `{settings.seed}`")
app_mode = os.getenv("MODE", "standalone").strip().lower()
st.caption(f"Runtime mode: **{app_mode}**")
if app_mode == "iot":
    st.success(
        "Fleet mode is active. Open Devices and Events to monitor simulated or physical edge nodes."
    )

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Choose a workflow")
    st.markdown(
        """
        - **Live Webcam** — browser-based WebRTC inference with an on-frame FPS and latency overlay.
        - **Video Upload** — annotate a clip and export detections as CSV/JSON.
        - **Image Upload** — inspect single images or batch galleries.
        - **Stream URL** — process supported RTSP or HTTP video sources.
        - **Benchmark** — compare model sizes and PyTorch/ONNX formats with repeatable timing.
        """
    )
with right:
    demo_media = Path("docs/images/demo.gif")
    if demo_media.is_file():
        st.image(str(demo_media), caption="YOLO detection demo", use_container_width=True)
    else:
        st.info("Add a project-owned demonstration GIF at `docs/images/demo.gif`.")
    st.info("Start with **Image Upload** to validate weights and tune confidence before streaming.")

st.subheader("Research-ready outputs")
st.write(
    "Benchmark runs capture latency percentiles, throughput, model metadata, "
    "configuration, package versions, accelerator details, and the source revision."
)
st.markdown("[Architecture and benchmark protocol](../docs/architecture.md)")
