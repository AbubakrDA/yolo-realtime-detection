"""Validated rule CRUD routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status

from services.api.dependencies import get_store, require_api_key
from yolo_rt.iot.schemas import RuleDefinition
from yolo_rt.iot.storage import SQLiteStore

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/rules")
def list_rules(store: Annotated[SQLiteStore, Depends(get_store)]) -> list[dict]:
    """List configured rules."""
    return store.list_rules()


@router.post("/rules", status_code=status.HTTP_201_CREATED)
def create_or_replace_rule(
    rule: RuleDefinition, store: Annotated[SQLiteStore, Depends(get_store)]
) -> dict:
    """Create or replace one validated rule."""
    payload = rule.model_dump(mode="json")
    store.upsert_rule(rule.id, payload)
    return payload


@router.delete("/rules/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_rule(rule_id: str, store: Annotated[SQLiteStore, Depends(get_store)]) -> Response:
    """Remove a rule or report a missing ID."""
    if not store.delete_rule(rule_id):
        raise HTTPException(status_code=404, detail="Rule not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
