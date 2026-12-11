"""Browser webcam inference using WebRTC, not OpenCV camera capture."""

import streamlit as st
from app.components.charts import render_class_counts, render_fps_history
from app.components.sidebar import inference_controls, selected_detector
from app.components.ui_utils import display_detection_exports
from streamlit_webrtc import RTCConfiguration, webrtc_streamer

from yolo_rt.annotator import class_counts
from yolo_rt.tracking import unique_track_counts
from yolo_rt.video_processor import VideoProcessor

st.set_page_config(page_title="Live Webcam", page_icon="📷", layout="wide")
st.title("📷 Live Webcam")
config = inference_controls()
detector = selected_detector(config)
st.info("Allow camera access in your browser. The webcam stream is transported through WebRTC.")

try:
    context = webrtc_streamer(
        key="yolo-live-webcam",
        video_processor_factory=lambda: VideoProcessor(detector, config),
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if context.state.playing:
        st.success(
            f"Model: `{config.model_path}` · Tracker: `{config.tracker if config.tracking else 'off'}`"
        )
        processor = context.video_processor
        if processor is not None:

            @st.fragment(run_every="1s")
            def render_analytics() -> None:
                """Refresh stream metrics without restarting the WebRTC component."""
                detections, fps_history, latency_ms, history = processor.analytics_snapshot()
                st.metric("Latest inference latency", f"{latency_ms:.1f} ms")
                counts = (
                    unique_track_counts(
                        [
                            item
                            for _, _, frame_detections, _ in history
                            for item in frame_detections
                        ],
                        detector.names,
                    )
                    if config.tracking
                    else class_counts(detections, detector.names)
                )
                if config.tracking:
                    st.caption("Unique IDs observed in the recent 1,000-frame window.")
                chart_col, metrics_col = st.columns(2)
                with chart_col:
                    render_class_counts(counts)
                with metrics_col:
                    render_fps_history(fps_history)
                st.subheader("Latest detections")
                st.dataframe(
                    [
                        {
                            "class": detector.names.get(item.class_id, str(item.class_id)),
                            "confidence": item.confidence,
                            "bbox_xyxy": item.xyxy,
                            "track_id": item.track_id,
                        }
                        for item in detections
                    ],
                    use_container_width=True,
                )
                if history:
                    display_detection_exports(history, "webcam")

            render_analytics()
    else:
        st.caption("Start the stream to see annotated frames.")
except Exception as error:
    st.error(f"Webcam could not start: {error}")
