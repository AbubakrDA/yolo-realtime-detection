"""Process a bounded sample from a direct RTSP or HTTP video stream."""

from time import perf_counter

import cv2
import streamlit as st
from app.components.sidebar import inference_controls, selected_detector
from app.components.ui_utils import display_detection_exports

from yolo_rt.annotator import annotate_frame
from yolo_rt.tracking import tracker_config_path
from yolo_rt.utils import resolve_stream_source

st.set_page_config(page_title="Stream URL", page_icon="🌐", layout="wide")
st.title("🌐 Stream URL")
config = inference_controls()
url = st.text_input("RTSP / direct HTTP video URL", placeholder="rtsp://camera.example/live")
limit = st.number_input("Maximum frames to process", min_value=1, max_value=1000, value=100)
st.caption("YouTube URLs are resolved when the optional `youtube` dependency is installed.")

if st.button("Connect and process", type="primary", disabled=not bool(url)):
    try:
        stream_source = resolve_stream_source(url)
    except (ValueError, RuntimeError) as error:
        st.error(str(error))
        st.stop()
    capture = cv2.VideoCapture(stream_source)
    if not capture.isOpened():
        st.error(
            "Unable to open the stream. Check the URL, network access, and camera credentials."
        )
    else:
        detector = selected_detector(config)
        preview = st.empty()
        progress = st.progress(0.0)
        records = []
        frames_done = 0
        stream_started = perf_counter()
        try:
            while frames_done < int(limit):
                ok, frame = capture.read()
                if not ok:
                    st.warning("The stream ended or returned a corrupt frame.")
                    break
                if config.tracking:
                    detections = detector.track(
                        frame, config, tracker_path=tracker_config_path(config.tracker)
                    )
                else:
                    detections = detector.predict(frame, config)
                preview.image(
                    annotate_frame(frame, detections, detector.names),
                    channels="BGR",
                    caption=f"Frame {frames_done + 1}",
                    use_container_width=True,
                )
                records.append(
                    (frames_done, perf_counter() - stream_started, detections, detector.names)
                )
                frames_done += 1
                progress.progress(frames_done / int(limit))
        finally:
            capture.release()
        st.metric("Frames processed", frames_done)
        if records:
            display_detection_exports(records, "stream")
