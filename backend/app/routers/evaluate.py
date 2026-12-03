"""Pose evaluation upload endpoint."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

from app.config import (
    ALLOWED_EXTENSIONS,
    ANNOTATED_DIR,
    MAX_FILE_SIZE,
    OUTLINE_DIR,
    UPLOAD_DIR,
    ensure_directories,
)
from app.database.db import save_evaluation
from app.models.pose_detector import PoseDetector
from app.models.pose_evaluator import PoseEvaluator
from app.models.pose_recommender import PoseRecommender
from app.schemas.pose_schemas import EvaluationResponse, RecommendedPoseInfo
from app.utils.outline_generator import generate_pose_outline

router = APIRouter(prefix="/evaluate", tags=["Evaluation"])


def _get_ml_pipeline(
    request: Request,
) -> Tuple[PoseDetector, PoseEvaluator, PoseRecommender]:
    """Retrieve initialized ML models from app state or lazily initialize them."""
    state = request.app.state
    detector = getattr(state, "pose_detector", None)
    evaluator = getattr(state, "pose_evaluator", None)
    recommender = getattr(state, "pose_recommender", None)

    if detector is None:
        detector = PoseDetector()
        state.pose_detector = detector
    if evaluator is None:
        evaluator = PoseEvaluator()
        evaluator.load_model()
        state.pose_evaluator = evaluator
    if recommender is None:
        recommender = PoseRecommender(evaluator=evaluator)
        recommender.load_references()
        state.pose_recommender = recommender

    return detector, evaluator, recommender


@router.post(
    "",
    response_model=EvaluationResponse,
    status_code=status.HTTP_200_OK,
    summary="Evaluate a photography pose from an uploaded image",
)
async def evaluate_pose(
    request: Request,
    file: UploadFile = File(..., description="Image file containing the subject pose."),
    category: str = Form(
        default="general",
        description="Photography pose category (e.g. general, portrait, standing, fashion, casual, fitness).",
    ),
) -> EvaluationResponse:
    """Detect landmarks, score pose quality, suggest improvements, and recommend a reference pose."""
    ensure_directories()

    original_name = file.filename or "upload.jpg"
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{extension}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(raw_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE // (1024 * 1024)} MB.",
        )

    np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr_image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode the uploaded file as a valid image.",
        )

    detector, evaluator, recommender = _get_ml_pipeline(request)
    detection = detector.detect(bgr_image)
    if not detection["detected"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "No human pose could be detected in the uploaded image. "
                "Ensure the subject is clearly visible and well-lit."
            ),
        )

    file_id = uuid.uuid4().hex
    upload_filename = f"{file_id}{extension}"
    upload_path = UPLOAD_DIR / upload_filename
    upload_path.write_bytes(raw_bytes)

    annotated_filename = f"annotated_{file_id}.jpg"
    annotated_path = ANNOTATED_DIR / annotated_filename
    if not cv2.imwrite(str(annotated_path), detection["annotated_image"]):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save annotated skeleton image.",
        )

    normalized_category = category.strip().lower() or "general"
    eval_result = evaluator.evaluate(
        detection["normalized_landmarks"],
        category=normalized_category,
    )

    recommended_info: RecommendedPoseInfo | None = None
    similarity_score: float | None = None
    recommended_keypoints: list[dict] = []
    recommended_pose_id: int | None = None
    outline_url: str | None = None

    if recommender.references or recommender.load_references():
        rec_result = recommender.recommend(
            detection["normalized_landmarks"],
            category=normalized_category,
            user_score=eval_result["score"],
        )
        rec_pose = rec_result["recommended_pose"]
        recommended_pose_id = int(rec_pose["id"]) if isinstance(rec_pose.get("id"), int) else None
        recommended_info = RecommendedPoseInfo(
            id=int(rec_pose["id"]),
            name=rec_pose["name"],
            category=rec_pose["category"],
            description=rec_pose.get("description", ""),
            image_path=rec_pose.get("image_path", ""),
            pose_score=float(rec_pose["pose_score"]),
        )
        similarity_score = float(rec_result["similarity_score"])
        recommended_keypoints = rec_result["keypoints"]

        outline_filename = f"outline_{file_id}.jpg"
        outline_path = OUTLINE_DIR / outline_filename
        generate_pose_outline(
            base_image=bgr_image,
            reference_keypoints=recommended_keypoints,
            output_path=outline_path,
            user_landmarks=detection["raw_landmarks"],
        )
        outline_url = f"/uploads/outlines/{outline_filename}"

    image_url = f"/uploads/{upload_filename}"
    annotated_url = f"/uploads/annotated/{annotated_filename}"

    evaluation_id = await save_evaluation(
        image_path=image_url,
        landmarks_json=detection["normalized_landmarks"],
        pose_score=eval_result["score"],
        suggestions_json=eval_result["suggestions"],
        recommended_pose_id=recommended_pose_id,
        outline_image_path=outline_url,
    )

    return EvaluationResponse(
        evaluation_id=evaluation_id,
        pose_score=eval_result["score"],
        category=eval_result["category"],
        suggestions=eval_result["suggestions"],
        feature_scores=eval_result["feature_scores"],
        alignment=eval_result["alignment"],
        symmetry=eval_result["symmetry"],
        landmarks=detection["normalized_landmarks"],
        raw_landmarks=detection["raw_landmarks"],
        normalized_landmarks=detection["normalized_landmarks"],
        recommended_pose=recommended_info,
        similarity_score=similarity_score,
        recommended_keypoints=recommended_keypoints,
        image_url=image_url,
        annotated_image_url=annotated_url,
        outline_image_url=outline_url,
        image_dimensions=detection["image_dimensions"],
    )
