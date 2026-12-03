"""Evaluation history endpoints."""

from __future__ import annotations

import aiosqlite
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.database.db import (
    delete_evaluation,
    get_db,
    get_evaluation_by_id,
    get_evaluations,
)
from app.schemas.pose_schemas import EvaluationDetail, EvaluationSummary

router = APIRouter(tags=["History"])


@router.get(
    "/evaluations",
    response_model=list[EvaluationSummary],
    summary="List past pose evaluations",
)
@router.get(
    "/history",
    response_model=list[EvaluationSummary],
    summary="Alias for listing past pose evaluations",
)
async def list_evaluations(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: aiosqlite.Connection = Depends(get_db),
) -> list[dict]:
    """Retrieve stored pose evaluations ordered from newest to oldest."""
    return await get_evaluations(limit=limit, offset=offset, db=db)


@router.get(
    "/evaluations/{evaluation_id}",
    response_model=EvaluationDetail,
    summary="Get full details of a specific pose evaluation",
)
async def get_evaluation_detail(
    evaluation_id: int,
    db: aiosqlite.Connection = Depends(get_db),
) -> dict:
    """Return a stored pose evaluation including its landmarks and recommended pose metadata."""
    record = await get_evaluation_by_id(evaluation_id, db=db)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation with id={evaluation_id} not found.",
        )
    return record


@router.delete(
    "/evaluations/{evaluation_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a stored pose evaluation",
)
async def remove_evaluation(
    evaluation_id: int,
    db: aiosqlite.Connection = Depends(get_db),
) -> dict[str, object]:
    """Delete an evaluation record by ID."""
    deleted = await delete_evaluation(evaluation_id, db=db)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation with id={evaluation_id} not found.",
        )
    return {"deleted": True, "id": evaluation_id}
