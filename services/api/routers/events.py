"""Event and detection query routes."""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from services.api.dependencies import get_store, require_api_key
from yolo_rt.iot.storage import SQLiteStore

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/events")
def list_events(
    store: Annotated[SQLiteStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    device_id: str | None = None,
    camera_id: str | None = None,
    event_type: str | None = None,
    since: datetime | None = None,
) -> list[dict]:
    """List alert events with optional device, camera, type, and time filters."""
    return store.list_events(
        limit=limit,
        device_id=device_id,
        camera_id=camera_id,
        event_type=event_type,
        since=since.isoformat() if since else None,
    )


@router.get("/detections")
def list_detections(
    store: Annotated[SQLiteStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    device_id: str | None = None,
) -> list[dict]:
    """List compact frame-level detection messages."""
    return store.list_detections(limit=limit, device_id=device_id)
