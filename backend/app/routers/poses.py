"""Reference pose library endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
import aiosqlite

from app.database.db import (
    get_db,
    get_reference_pose_by_id,
    get_reference_poses,
    get_reference_poses_by_category,
)
from app.schemas.pose_schemas import ReferencePoseItem

router = APIRouter(prefix="/poses", tags=["Reference Poses"])


@router.get(
    "",
    response_model=list[ReferencePoseItem],
    summary="List all reference poses or filter by category",
)
async def list_reference_poses(
    category: Optional[str] = Query(
        default=None,
        description="Optional category filter (e.g., portrait, standing, fashion, casual, fitness).",
    ),
    db: aiosqlite.Connection = Depends(get_db),
) -> list[dict]:
    """Return reference poses stored in the database."""
    if category:
        return await get_reference_poses_by_category(category, db=db)
    return await get_reference_poses(db=db)


@router.get(
    "/categories",
    summary="List available reference pose categories with counts",
)
async def list_pose_categories(
    db: aiosqlite.Connection = Depends(get_db),
) -> dict[str, object]:
    """Return distinct pose categories and the count of poses in each."""
    poses = await get_reference_poses(db=db)
    counts: dict[str, int] = {}
    for pose in poses:
        cat = str(pose["category"]).lower()
        counts[cat] = counts.get(cat, 0) + 1
    return {
        "categories": sorted(counts.keys()),
        "counts": counts,
        "total": len(poses),
    }


@router.get(
    "/detail/{pose_id}",
    response_model=ReferencePoseItem,
    summary="Get a reference pose by ID",
)
async def get_reference_pose_detail(
    pose_id: int,
    db: aiosqlite.Connection = Depends(get_db),
) -> dict:
    """Return a single reference pose by its numeric ID."""
    pose = await get_reference_pose_by_id(pose_id, db=db)
    if pose is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Reference pose with id={pose_id} not found.",
        )
    return pose


@router.get(
    "/{category}",
    response_model=list[ReferencePoseItem],
    summary="Get reference poses by category",
)
async def list_poses_by_category(
    category: str,
    db: aiosqlite.Connection = Depends(get_db),
) -> list[dict]:
    """Return all reference poses matching the specified category."""
    return await get_reference_poses_by_category(category, db=db)
