"""Fleet device health and connectivity dashboard."""

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from app.components.iot_api import api_request, require_iot_mode

st.set_page_config(page_title="Devices", page_icon="📡", layout="wide")
st.title("📡 Device fleet")
if require_iot_mode():
    devices = api_request("GET", "/devices", params={"limit": 2000})
    if devices is not None:
        now = datetime.now(timezone.utc)
        rows = []
        for item in devices:
            payload = item.get("payload", {})
            try:
                age = (now - datetime.fromisoformat(item["last_seen"].replace("Z", "+00:00"))).total_seconds()
            except (KeyError, ValueError):
                age = float("inf")
            rows.append(
                {
                    "Site": item.get("site"),
                    "Device": item.get("device_id"),
                    "Status": (
                        "offline"
                        if item.get("status") == "offline" or age > 30
                        else "online"
                    ),
                    "Last seen": item.get("last_seen"),
                    "Age (s)": round(age, 1) if age != float("inf") else None,
                    "CPU %": payload.get("cpu_percent"),
                    "GPU %": payload.get("gpu_percent"),
                    "RAM (MB)": payload.get("ram_used_mb"),
                    "RAM %": payload.get("ram_percent"),
                    "Temperature °C": payload.get("temperature_c"),
                    "FPS": payload.get("fps"),
                    "Model": payload.get("model_version"),
                    "Cameras": ", ".join(payload.get("cameras", [])),
                }
            )
        online = sum(row["Status"] == "online" for row in rows)
        metric_cols = st.columns(3)
        metric_cols[0].metric("Devices", len(rows))
        metric_cols[1].metric("Online", online)
        metric_cols[2].metric("Offline", len(rows) - online)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
