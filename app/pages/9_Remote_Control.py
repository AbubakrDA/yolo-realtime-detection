"""Send allow-listed configuration and OTA commands to edge devices."""

import json

import pandas as pd
import streamlit as st

from app.components.iot_api import api_request, require_iot_mode

st.set_page_config(page_title="Remote Control", page_icon="🎛️", layout="wide")
st.title("🎛️ Remote control")
if require_iot_mode():
    devices = api_request("GET", "/devices") or []
    if not devices:
        st.info("Devices appear here after their first heartbeat.")
        st.stop()
    device = st.selectbox("Target device", devices, format_func=lambda item: item["device_id"])
    command = st.selectbox(
        "Command",
        ["set_inference", "switch_model", "download_weights", "restart_pipeline", "reload_rules"],
    )
    parameters: dict = {}
    if command == "set_inference":
        parameters = {
            "confidence": st.slider("Confidence", 0.0, 1.0, 0.25, 0.01),
            "iou": st.slider("IoU", 0.0, 1.0, 0.45, 0.01),
            "imgsz": st.select_slider("Image size", [320, 416, 512, 640, 768, 960], value=640),
        }
    elif command == "switch_model":
        models = api_request("GET", "/models") or []
        registered = [item["name"] for item in models if item.get("format") == "pt"]
        allowed = registered or [
            "yolo26n.pt",
            "yolo26s.pt",
            "yolo26m.pt",
            "yolo26l.pt",
            "yolo26x.pt",
            "yolo11n.pt",
            "yolo11s.pt",
            "yolo11m.pt",
        ]
        parameters = {"model": st.selectbox("Model", allowed)}
    elif command == "download_weights":
        st.warning("The URL host must be listed in OTA_ALLOWED_HOSTS on the edge agent.")
        parameters = {
            "url": st.text_input("HTTPS weights URL"),
            "sha256": st.text_input("Expected SHA256"),
            "filename": st.text_input("Filename", value="custom.pt"),
        }
    elif command == "reload_rules":
        parameters = {"rules": api_request("GET", "/rules") or []}
    with st.form("send-ota-command"):
        st.caption("Commands are allow-listed, validated by the edge, and acknowledged over MQTT.")
        confirmed = st.checkbox(
            "I understand this command will change the selected device",
            value=False,
        )
        send = st.form_submit_button("Publish command", type="primary", disabled=not confirmed)
    if send:
        result = api_request(
            "POST",
            f"/commands/{device['device_id']}",
            json_body={"command": command, "parameters": parameters},
        )
        if result:
            st.success(f"Published command `{result['command_id']}` to {device['device_id']}.")

    acknowledgements = api_request("GET", "/commands", params={"limit": 100}) or []
    if acknowledgements:
        st.subheader("Recent command acknowledgements")
        st.dataframe(pd.DataFrame(acknowledgements), use_container_width=True, hide_index=True)
