"""Shared Streamlit inference controls."""

import streamlit as st

from app.components.ui_utils import (
    MODEL_CHOICES,
    get_detector,
    get_settings,
    persist_uploaded_weights,
)
from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detector


def inference_controls() -> InferenceConfig:
    """Render shared controls and return a validated inference configuration."""
    settings = get_settings()
    st.sidebar.header("Inference controls")
    default_model = settings.default_model
    default_index = MODEL_CHOICES.index(default_model) if default_model in MODEL_CHOICES else 0
    selected_model = st.sidebar.selectbox("Model", MODEL_CHOICES, index=default_index)
    custom_weights = st.sidebar.file_uploader("Custom .pt weights", type=["pt"])
    model_path = persist_uploaded_weights(custom_weights) if custom_weights else selected_model

    defaults = settings.inference
    confidence = st.sidebar.slider(
        "Confidence", min_value=0.0, max_value=1.0, value=defaults.confidence, step=0.01
    )
    iou = st.sidebar.slider(
        "IoU threshold", min_value=0.0, max_value=1.0, value=defaults.iou, step=0.01
    )
    image_sizes = [320, 416, 512, 640, 768, 960, 1280]
    imgsz = st.sidebar.select_slider(
        "Image size",
        options=image_sizes,
        value=defaults.imgsz if defaults.imgsz in image_sizes else 640,
    )
    device = st.sidebar.selectbox(
        "Device",
        ["auto", "cpu", "cuda", "mps"],
        index=["auto", "cpu", "cuda", "mps"].index(defaults.device),
    )
    max_det = st.sidebar.number_input(
        "Maximum detections", min_value=1, max_value=3000, value=defaults.max_det
    )
    half = st.sidebar.checkbox("Half precision (CUDA only)", value=defaults.half)
    tracking = st.sidebar.toggle("Object tracking", value=defaults.tracking)
    tracker = st.sidebar.selectbox(
        "Tracker",
        ["bytetrack", "botsort"],
        index=["bytetrack", "botsort"].index(defaults.tracker),
        disabled=not tracking,
    )

    try:
        detector = get_detector(model_path)
        class_labels = detector.names
        selected_names = st.sidebar.multiselect(
            "Classes (empty means all)",
            options=list(class_labels.values()),
            default=[],
        )
        class_ids = [
            class_id for class_id, label in class_labels.items() if label in selected_names
        ]
    except Exception as error:
        st.sidebar.error(f"Could not load model: {error}")
        class_ids = None

    return InferenceConfig(
        model_path=model_path,
        confidence=confidence,
        iou=iou,
        imgsz=imgsz,
        device=device,
        classes=class_ids or None,
        max_det=int(max_det),
        half=half,
        tracking=tracking,
        tracker=tracker,
    )


def selected_detector(config: InferenceConfig) -> Detector:
    """Return the cache-backed detector selected in the sidebar."""
    try:
        return get_detector(config.model_path)
    except Exception as error:
        st.error(f"Could not load `{config.model_path}`: {error}")
        st.stop()
