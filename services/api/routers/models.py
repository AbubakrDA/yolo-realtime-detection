"""Local model registry routes."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from services.api.dependencies import get_store, require_api_key
from yolo_rt.iot.storage import SQLiteStore

router = APIRouter(dependencies=[Depends(require_api_key)])


class ModelRegistration(BaseModel):
    """A model available for edge deployment."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    format: Literal["pt", "onnx", "engine", "ncnn", "openvino"]
    path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@router.get("/models")
def list_models(store: Annotated[SQLiteStore, Depends(get_store)]) -> list[dict]:
    """List registered edge/cloud models."""
    return store.list_models()


@router.post("/models")
def register_model(
    model: ModelRegistration, store: Annotated[SQLiteStore, Depends(get_store)]
) -> dict:
    """Register or replace a model metadata entry."""
    store.upsert_model(model.name, model.format, model.path, model.metadata)
    return model.model_dump()
