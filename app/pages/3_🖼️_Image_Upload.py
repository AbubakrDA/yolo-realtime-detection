"""Single-image and batch-image inference gallery."""

import streamlit as st
from app.components.charts import render_class_counts
from app.components.sidebar import inference_controls, selected_detector
from app.components.ui_utils import decode_image, display_detection_exports

from yolo_rt.annotator import annotate_frame, class_counts

st.set_page_config(page_title="Image Upload", page_icon="🖼️", layout="wide")
st.title("🖼️ Image Upload")
config = inference_controls()
uploads = st.file_uploader(
    "Choose one or more images",
    type=["bmp", "jpeg", "jpg", "png", "tif", "tiff", "webp"],
    accept_multiple_files=True,
)
if uploads:
    detector = selected_detector(config)
    export_frames = []
    combined_counts: dict[str, int] = {}
    batch_track_ids: dict[str, set[int]] = {}
    for index, uploaded in enumerate(uploads):
        try:
            image = decode_image(uploaded.getvalue())
            if config.tracking:
                detections = detector.track(image, config)
            else:
                detections = detector.predict(image, config)
            annotated = annotate_frame(image, detections, detector.names)
            original_col, annotated_col = st.columns(2)
            original_col.image(
                image,
                channels="BGR",
                caption=f"Original · {uploaded.name}",
                use_container_width=True,
            )
            annotated_col.image(
                annotated, channels="BGR", caption="YOLO detections", use_container_width=True
            )
            export_frames.append((index, 0.0, detections, detector.names))
            for label, amount in class_counts(detections, detector.names).items():
                combined_counts[label] = combined_counts.get(label, 0) + amount
            if config.tracking:
                for detection in detections:
                    if detection.track_id is not None:
                        label = detector.names.get(detection.class_id, str(detection.class_id))
                        batch_track_ids.setdefault(label, set()).add(detection.track_id)
        except Exception as error:
            st.error(f"Could not process {uploaded.name}: {error}")
    st.subheader("Batch analytics")
    if config.tracking:
        combined_counts = {
            label: len(track_ids) for label, track_ids in sorted(batch_track_ids.items())
        }
        st.caption("Tracked counts are unique IDs across the uploaded batch.")
    render_class_counts(combined_counts)
    if export_frames:
        st.dataframe(
            [
                {
                    "image": uploads[frame_index].name,
                    "class": detector.names.get(detection.class_id, str(detection.class_id)),
                    "confidence": detection.confidence,
                    "bbox_xyxy": detection.xyxy,
                    "track_id": detection.track_id,
                }
                for frame_index, _, detections, _ in export_frames
                for detection in detections
            ],
            use_container_width=True,
        )
        display_detection_exports(export_frames, "images")
