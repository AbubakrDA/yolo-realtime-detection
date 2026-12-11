"""Draw and publish per-camera polygon zones and crossing lines."""

import base64
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml
from app.components.iot_api import api_request, require_iot_mode
from PIL import Image


def _read_geometry(document: dict | None) -> list[list[float]]:
    """Convert Fabric polygon/line objects to image-space pixel coordinates."""
    if not document:
        return []
    objects = document.get("objects", [])
    for item in reversed(objects):
        scale_x = float(item.get("scaleX", 1))
        scale_y = float(item.get("scaleY", 1))
        left = float(item.get("left", 0))
        top = float(item.get("top", 0))
        if item.get("type") == "polygon" and item.get("points"):
            return [
                [
                    round(left + float(point["x"]) * scale_x, 1),
                    round(top + float(point["y"]) * scale_y, 1),
                ]
                for point in item["points"]
            ]
        if item.get("type") == "line":
            return [
                [
                    round(left + float(item.get("x1", 0)) * scale_x, 1),
                    round(top + float(item.get("y1", 0)) * scale_y, 1),
                ],
                [
                    round(left + float(item.get("x2", 0)) * scale_x, 1),
                    round(top + float(item.get("y2", 0)) * scale_y, 1),
                ],
            ]
    return []


st.set_page_config(page_title="Zones Editor", page_icon="🗺️", layout="wide")
st.title("🗺️ Zones and rules editor")
if require_iot_mode():
    devices = api_request("GET", "/devices")
    if devices is None:
        st.stop()
    if not devices:
        st.info("No edge devices have sent a heartbeat yet.")
        st.stop()
    selected_device = st.selectbox("Device", devices, format_func=lambda value: value["device_id"])
    device_id = selected_device["device_id"]
    site = selected_device["site"]
    cameras = selected_device.get("payload", {}).get("cameras", [])
    camera_id = st.selectbox("Camera", cameras or ["camera-0"])
    rules = api_request("GET", "/rules") or []

    snapshot_image = None
    events = (
        api_request(
            "GET",
            "/events",
            params={"device_id": device_id, "camera_id": camera_id, "limit": 50},
        )
        or []
    )
    for row in events:
        payload = row.get("payload", {})
        encoded = payload.get("snapshot_jpeg_base64")
        if encoded:
            try:
                snapshot_image = Image.open(
                    io.BytesIO(base64.b64decode(encoded, validate=True))
                ).convert("RGB")
                break
            except (ValueError, OSError):
                st.warning("An event snapshot could not be decoded.")
    if snapshot_image is None:
        snapshot_image = Image.new("RGB", (640, 480), "#18212c")
        st.caption("No recent alert snapshot; draw against the 640×480 coordinate canvas.")

    rule_type = st.selectbox(
        "Rule type",
        ["zone_intrusion", "line_crossing", "dwell_time", "class_count", "loitering"],
    )
    try:
        from streamlit_drawable_canvas import st_canvas
    except ImportError:
        st.error("Install the dashboard extra to use the drawing editor.")
    else:
        canvas = st_canvas(
            fill_color="rgba(50,205,120,0.2)",
            stroke_width=3,
            stroke_color="#32CD78",
            background_image=snapshot_image,
            update_streamlit=True,
            height=480,
            width=640,
            drawing_mode="line" if rule_type == "line_crossing" else "polygon",
            key="iot-zone-canvas",
        )
        rule_id = st.text_input("Rule ID", value=f"{device_id}-{camera_id}-{rule_type}")
        name = st.text_input("Rule name", value=rule_type.replace("_", " ").title())
        threshold = (
            st.number_input("Detection count threshold", min_value=1, value=5)
            if rule_type == "class_count"
            else 1
        )
        save_col, push_col = st.columns(2)
        save_clicked = save_col.button("Save rule", type="primary")
        push_clicked = push_col.button("Save and push rule set")
        if save_clicked or push_clicked:
            if not rule_id.strip():
                st.error("Rule ID is required.")
                st.stop()
            geometry = _read_geometry(canvas.json_data)
            rule = {
                "id": rule_id,
                "name": name,
                "type": rule_type,
                "enabled": True,
                "camera_ids": [camera_id],
                "classes": [],
                "threshold": int(threshold),
                "duration_seconds": 5,
                "cooldown_seconds": 10,
                "debounce_frames": 1,
                "severity": "warning",
            }
            if rule_type == "line_crossing":
                if len(geometry) < 2:
                    st.error("Draw a line before saving.")
                    st.stop()
                rule["line"] = geometry[:2]
            elif rule_type in {"zone_intrusion", "dwell_time", "loitering"}:
                if len(geometry) < 3:
                    st.error("Draw a polygon with at least three points.")
                    st.stop()
                rule["polygon"] = geometry
            saved = api_request("POST", "/rules", json_body=rule)
            if saved:
                rules = [item for item in rules if item.get("id") != rule_id] + [saved]
                local_path = Path(os.getenv("RULES_PATH", "configs/rules.local.yaml"))
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_text(
                    yaml.safe_dump({"rules": rules}, sort_keys=False), encoding="utf-8"
                )
                st.success(f"Saved rule to API and `{local_path}`.")
                if push_clicked:
                    result = api_request(
                        "POST",
                        f"/commands/{device_id}",
                        json_body={
                            "command": "reload_rules",
                            "parameters": {"rules": rules},
                        },
                    )
                    if result:
                        st.success(f"Rule update published to {site}/{device_id}.")
    if rules:
        st.subheader("Current rules")
        st.dataframe(pd.DataFrame(rules), use_container_width=True, hide_index=True)
