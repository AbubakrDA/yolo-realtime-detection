"""Filter, inspect, and export stored IoT alert events."""

import base64
import io

import pandas as pd
import streamlit as st
from app.components.iot_api import api_request, require_iot_mode
from PIL import Image

st.set_page_config(page_title="Events", page_icon="🚨", layout="wide")
st.title("🚨 IoT events")
if require_iot_mode():
    devices = api_request("GET", "/devices") or []
    device_options = ["All devices", *[item["device_id"] for item in devices]]
    device_id = st.selectbox("Device", device_options)
    event_type = st.text_input("Event type (optional)")
    limit = st.slider("Maximum results", 10, 1000, 200, step=10)
    params = {"limit": limit}
    if device_id != "All devices":
        params["device_id"] = device_id
    if event_type:
        params["event_type"] = event_type
    rows = api_request("GET", "/events", params=params)
    if rows is not None:
        normalized = []
        for row in rows:
            payload = row.get("payload", {})
            normalized.append(
                {
                    "timestamp": row.get("timestamp"),
                    "site": row.get("site"),
                    "device": row.get("device_id"),
                    "camera": row.get("camera_id"),
                    "event": row.get("event_type"),
                    "severity": payload.get("severity"),
                    "rule": payload.get("rule_id"),
                    "track_id": payload.get("track_id"),
                    "latency_ms": row.get("e2e_latency_ms"),
                }
            )
        frame = pd.DataFrame(normalized)
        st.dataframe(frame, use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered events CSV",
            frame.to_csv(index=False).encode("utf-8"),
            file_name="iot-events.csv",
            mime="text/csv",
        )
        selected = (
            st.selectbox(
                "Inspect event snapshot",
                rows,
                format_func=lambda row: (
                    f"{row.get('timestamp')} · {row.get('event_type')} · "
                    f"{row.get('device_id')}/{row.get('camera_id')}"
                ),
            )
            if rows
            else None
        )
        if selected:
            encoded = selected.get("payload", {}).get("snapshot_jpeg_base64")
            if encoded:
                try:
                    st.image(
                        Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))),
                        caption=f"Snapshot for {selected.get('event_type')}",
                    )
                except (ValueError, OSError):
                    st.warning("The event snapshot is corrupt.")
            else:
                st.caption("This event did not include a snapshot.")
