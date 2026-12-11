"""Upload and process video clips with progress and exports."""

import tempfile
from pathlib import Path

import cv2
import streamlit as st
from app.components.charts import render_class_counts
from app.components.sidebar import inference_controls, selected_detector
from app.components.ui_utils import display_detection_exports

from yolo_rt.annotator import annotate_frame, class_counts
from yolo_rt.detector import Detection
from yolo_rt.tracking import tracker_config_path

st.set_page_config(page_title="Video Upload", page_icon="🎞️", layout="wide")
st.title("🎞️ Video Upload")
config = inference_controls()
uploaded = st.file_uploader("Choose an MP4 or AVI video", type=["mp4", "avi", "mov", "mkv"])
if uploaded is not None and st.button("Process video", type="primary"):
    safe_name = Path(uploaded.name).name
    temp_input = Path(tempfile.gettempdir()) / f"yolo-input-{safe_name}"
    temp_input.write_bytes(uploaded.getvalue())
    output_path = Path(tempfile.gettempdir()) / f"yolo-annotated-{Path(safe_name).stem}.mp4"
    capture = cv2.VideoCapture(str(temp_input))
    if not capture.isOpened():
        st.error("Could not open this video. It may be corrupt or use an unsupported codec.")
    else:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width < 1 or height < 1:
            capture.release()
            st.error("The video does not expose valid frame dimensions.")
            st.stop()
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            st.error("Could not create an MP4 output file.")
        else:
            detector = selected_detector(config)
            progress = st.progress(0.0)
            status = st.empty()
            records: list[tuple[int, float, list[Detection], dict[int, str]]] = []
            aggregate_counts: dict[str, int] = {}
            track_ids: dict[str, set[int]] = {}
            frame_index = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if config.tracking:
                        detections = detector.track(
                            frame, config, tracker_path=tracker_config_path(config.tracker)
                        )
                    else:
                        detections = detector.predict(frame, config)
                    annotated = annotate_frame(frame, detections, detector.names)
                    writer.write(annotated)
                    timestamp = frame_index / fps
                    records.append((frame_index, timestamp, detections, detector.names))
                    for label, amount in class_counts(detections, detector.names).items():
                        aggregate_counts[label] = aggregate_counts.get(label, 0) + amount
                    if config.tracking:
                        for detection in detections:
                            if detection.track_id is not None:
                                label = detector.names.get(
                                    detection.class_id, str(detection.class_id)
                                )
                                track_ids.setdefault(label, set()).add(detection.track_id)
                    frame_index += 1
                    if total_frames:
                        progress.progress(min(frame_index / total_frames, 1.0))
                    status.write(f"Processed {frame_index} frames")
            finally:
                capture.release()
                writer.release()
            if frame_index == 0:
                st.error("No readable frames were found in this video.")
            else:
                video_bytes = output_path.read_bytes()
                st.video(video_bytes)
                st.download_button(
                    "Download annotated video",
                    video_bytes,
                    file_name=output_path.name,
                    mime="video/mp4",
                )
                st.metric("Frames processed", frame_index)
                st.metric("Source video FPS", f"{fps:.1f}")
                if config.tracking:
                    aggregate_counts = {label: len(ids) for label, ids in sorted(track_ids.items())}
                    st.caption("Tracked counts are unique IDs observed in this video.")
                render_class_counts(aggregate_counts)
                display_detection_exports(records, "video")
