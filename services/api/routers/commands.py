"""Remote command publish and acknowledgement query routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import ValidationError

from services.api.dependencies import (
    device_site,
    get_store,
    publish_command,
    require_api_key,
)
from yolo_rt.iot.schemas import ApiCommand, Command
from yolo_rt.iot.storage import SQLiteStore

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("/commands/{device_id}", status_code=status.HTTP_202_ACCEPTED)
def send_command(
    device_id: str,
    request: ApiCommand,
    site: str | None = None,
) -> dict:
    """Publish one allow-listed OTA/config command to an edge device."""
    try:
        command = Command(command=request.command, parameters=request.parameters)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=error.errors()) from error
    selected_site = site or device_site(device_id)
    try:
        message_id = publish_command(
            selected_site, device_id, command.model_dump(mode="json")
        )
    except (OSError, ConnectionError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail=f"MQTT publish failed: {error}") from error
    return {
        "command_id": command.command_id,
        "device_id": device_id,
        "site": selected_site,
        "mqtt_message_id": message_id,
        "status": "published",
    }


@router.get("/commands")
def list_command_acks(
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    device_id: str | None = None,
    store: SQLiteStore = Depends(get_store),
) -> list[dict]:
    """List the latest command acknowledgements."""
    return store.list_commands(device_id=device_id, limit=limit)
