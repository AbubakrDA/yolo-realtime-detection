"""Small authenticated HTTP client shared by the IoT dashboard pages."""

import os
from typing import Any

import requests
import streamlit as st


def api_request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> Any:
    """Call the protected backend API and show actionable errors in the UI."""
    base_url = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
    api_key = os.getenv("API_KEY")
    if not api_key:
        st.error("Set API_KEY in the app environment to enable IoT dashboard access.")
        return None
    try:
        response = requests.request(
            method,
            f"{base_url}{path}",
            headers={"X-API-Key": api_key},
            params=params,
            json=json_body,
            timeout=10,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        st.error(f"IoT API request failed: {error}")
        return None
    if not response.content:
        return None
    try:
        return response.json()
    except requests.JSONDecodeError as error:
        st.error(f"IoT API returned invalid JSON: {error}")
        return None


def require_iot_mode() -> bool:
    """Show a short explanation and disable fleet controls in standalone mode."""
    if os.getenv("MODE", "standalone").strip().lower() == "iot":
        return True
    st.info(
        "This page is available in IoT mode. Set `MODE=iot` and configure `API_URL` and `API_KEY`."
    )
    return False
