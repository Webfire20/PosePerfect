"""Typed Pydantic v2 response schemas for PosePerfect AI endpoints."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class LandmarkPoint(BaseModel):
    """Single MediaPipe pose landmark point."""

    index: int
    name: str
    x: float
    y: float
    z: float
    visibility: float


class RecommendedPoseInfo(BaseModel):
    """Metadata for a recommended reference pose."""

    id: int
    name: str
    category: str
    description: str = ""
    image_path: str = ""
    pose_score: float


class EvaluationResponse(BaseModel):
    """Response returned after evaluating an uploaded pose image."""

    evaluation_id: int
    pose_score: float = Field(..., ge=0.0, le=100.0)
    category: str
    suggestions: list[str]
    feature_scores: dict[str, float]
    alignment: dict[str, float]
    symmetry: dict[str, float]
    landmarks: list[dict[str, Any]]
    raw_landmarks: list[dict[str, Any]]
    normalized_landmarks: list[dict[str, Any]]
    recommended_pose: Optional[RecommendedPoseInfo] = None
    similarity_score: Optional[float] = None
    recommended_keypoints: list[dict[str, Any]] = Field(default_factory=list)
    image_url: str
    annotated_image_url: str
    outline_image_url: Optional[str] = None
    image_dimensions: dict[str, int]


class EvaluationSummary(BaseModel):
    """Stored evaluation record returned in history listings."""

    id: int
    image_path: str
    pose_score: float
    suggestions: list[str]
    recommended_pose_id: Optional[int] = None
    recommended_pose_name: Optional[str] = None
    recommended_pose_category: Optional[str] = None
    outline_image_path: Optional[str] = None
    created_at: str


class EvaluationDetail(EvaluationSummary):
    """Detailed stored evaluation record including full landmark coordinates."""

    landmarks: list[dict[str, Any]]
    recommended_pose_description: Optional[str] = None


class ReferencePoseItem(BaseModel):
    """Reference pose record from database/JSON library."""

    id: int
    name: str
    category: str
    description: str = ""
    image_path: str = ""
    keypoints: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Health check status payload."""

    status: str
    app_name: str
    version: str
    database: str
    models_loaded: bool
    reference_poses_count: int
