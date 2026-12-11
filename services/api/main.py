"""FastAPI application for device fleet, events, rules, and cloud inference."""

import asyncio
import hmac
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from loguru import logger
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import JSONResponse

from services.api.dependencies import get_store, limiter, rate_limit, require_api_key
from services.api.routers import commands, devices, events, models, rules
from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detector
from yolo_rt.iot.schemas import DetectionItem, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create the local query index at service startup."""
    get_store()
    app.state.detector = None
    yield


app = FastAPI(
    title="YOLO IoT Vision API",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(devices.router)
app.include_router(events.router)
app.include_router(rules.router)
app.include_router(models.router)
app.include_router(commands.router)


@app.middleware("http")
async def enforce_rate_limit(request: Request, call_next: RequestResponseEndpoint) -> Response:
    """Apply a bounded per-client request rate to all HTTP routes."""
    try:
        rate_limit(request)
    except HTTPException as error:
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})
    return await call_next(request)


@app.get("/health")
def health() -> dict[str, str]:
    """Container health endpoint; does not expose protected fleet data."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
async def predict(
    request: Request,
    image: Annotated[UploadFile, File(...)],
) -> PredictResponse:
    """Run cloud inference on one bounded image upload."""
    max_bytes = int(os.getenv("PREDICT_MAX_BYTES", "10000000"))
    payload = await image.read(max_bytes + 1)
    if not payload or len(payload) > max_bytes:
        raise HTTPException(status_code=413, detail="Image is empty or exceeds upload limit")
    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=415, detail="Uploaded bytes are not a supported image")
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        detector = Detector(os.getenv("MODEL_PATH", "yolo26n.pt"))
        request.app.state.detector = detector
    started = time.perf_counter()
    try:
        detections = await asyncio.to_thread(
            detector.predict,
            decoded,
            InferenceConfig(
                model_path=detector.model_path,
                confidence=float(os.getenv("PREDICT_CONFIDENCE", "0.25")),
                imgsz=int(os.getenv("PREDICT_IMGSZ", "640")),
            ),
        )
        names = detector.names
    except (RuntimeError, ValueError) as error:
        logger.exception("Cloud inference failed")
        raise HTTPException(status_code=503, detail=f"Inference failed: {error}") from error
    return PredictResponse(
        model_version=detector.model_path,
        latency_ms=(time.perf_counter() - started) * 1000,
        detections=[
            DetectionItem(
                class_id=item.class_id,
                class_name=names.get(item.class_id, str(item.class_id)),
                confidence=item.confidence,
                bbox_xyxy=item.xyxy,
                track_id=item.track_id,
            )
            for item in detections
        ],
    )


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket) -> None:
    """Stream newly ingested events to authenticated clients."""
    configured = os.getenv("API_KEY")
    supplied = websocket.headers.get("x-api-key") or websocket.query_params.get("api_key")
    if not configured or supplied is None or not hmac.compare_digest(supplied, configured):
        await websocket.close(code=1008, reason="API key required")
        return
    client = websocket.client.host if websocket.client else "unknown"
    if not limiter.check(client):
        await websocket.close(code=1013, reason="Rate limit exceeded")
        return
    await websocket.accept()
    store = get_store()
    seen_ids: set[str] = set()
    sent_ids: list[str] = []
    try:
        while True:
            rows = store.list_events(limit=100)
            for row in reversed(rows):
                message_id = row["message_id"]
                if message_id not in seen_ids:
                    await websocket.send_json(row)
                    seen_ids.add(message_id)
                    sent_ids.append(message_id)
                    if len(sent_ids) > 5000:
                        seen_ids.remove(sent_ids.pop(0))
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        return
