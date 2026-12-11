"""Fleet device query routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from services.api.dependencies import get_store, require_api_key
from yolo_rt.iot.storage import SQLiteStore

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/devices")
def list_devices(
    store: Annotated[SQLiteStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=2000)] = 500,
) -> list[dict]:
    """List devices ordered by latest heartbeat."""
    return store.list_devices(limit=limit)


@router.get("/devices/{device_id}")
def get_device(device_id: str, store: Annotated[SQLiteStore, Depends(get_store)]) -> dict:
    """Fetch one device and its latest telemetry."""
    result = store.get_device(device_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Device not found")
    return result
