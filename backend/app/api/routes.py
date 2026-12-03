"""Unified FastAPI router implementing all PosePerfect AI endpoints."""

from __future__ import annotations

import json
import logging
import math
import uuid
from pathlib import Path
from typing import Any, Optional

import aiosqlite
import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from app import config as app_config
from app.config import (
    ANNOTATED_DIR,
    MAX_FILE_SIZE,
    OUTLINE_BG_COLOR,
    OUTLINE_DIR,
    OUTLINE_HEIGHT,
    OUTLINE_LINE_COLOR,
    OUTLINE_LINE_THICKNESS,
    OUTLINE_WIDTH,
    OVERLAY_DIR,
    POSE_CATEGORIES,
    REFERENCE_POSES_DIR,
    THUMBNAIL_DIR,
    UPLOAD_DIR,
    ensure_directories,
)
from app.database.db import (
    delete_evaluation,
    get_db,
    get_evaluation_by_id,
    get_evaluations,
    get_reference_pose_by_id,
    get_reference_poses,
    get_reference_poses_by_category,
    save_evaluation,
    seed_reference_poses,
)
from app.models.feature_extractor import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    extract_features,
)
from app.models.outline_generator import OutlineGenerator
from app.models.pose_detector import LANDMARK_NAMES, PoseDetector
from app.models.pose_evaluator import PoseEvaluator
from app.models.pose_recommender import PoseRecommender
from app.utils.image_utils import (
    VALID_IMAGE_EXTENSIONS,
    create_thumbnail,
    save_upload,
    validate_image,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["PosePerfect API"])

_default_outline_generator = OutlineGenerator()


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


def _validate_landmark_sequence(points: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    """Validate that a landmark/keypoint list contains >= 29 points with finite x/y coordinates."""
    if len(points) < 29:
        raise ValueError(f"{label} must contain at least 29 pose points (33 MediaPipe landmarks expected).")

    normalized: list[dict[str, Any]] = []
    for idx, pt in enumerate(points):
        if "x" not in pt or "y" not in pt:
            raise ValueError(f"Point at index {idx} is missing required 'x' or 'y' coordinate.")
        try:
            x = float(pt["x"])
            y = float(pt["y"])
            z = float(pt.get("z", 0.0))
            vis = float(pt.get("visibility", 1.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Point at index {idx} contains non-numeric coordinates.") from exc

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(vis)):
            raise ValueError(f"Point at index {idx} contains NaN or infinite values.")

        default_name = LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"landmark_{idx}"
        lm_idx = int(pt.get("index", pt.get("id", idx)))
        normalized.append(
            {
                "index": lm_idx,
                "name": str(pt.get("name", default_name)),
                "x": x,
                "y": y,
                "z": z,
                "visibility": max(0.0, min(1.0, vis)),
            }
        )
    return normalized


class RecommendPoseRequest(BaseModel):
    """Request body for POST /api/recommend-pose."""

    landmarks: list[dict[str, Any]]
    category: Optional[str] = "general"

    @field_validator("landmarks")
    @classmethod
    def check_landmarks(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _validate_landmark_sequence(value, "landmarks")


class GenerateOutlineRequest(BaseModel):
    """Request body for POST /api/generate-outline."""

    keypoints: list[dict[str, Any]]
    width: int = Field(default=OUTLINE_WIDTH, ge=64, le=4096)
    height: int = Field(default=OUTLINE_HEIGHT, ge=64, le=4096)

    @field_validator("keypoints")
    @classmethod
    def check_keypoints(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _validate_landmark_sequence(value, "keypoints")


class GenerateOverlayRequest(BaseModel):
    """Request body for POST /api/generate-overlay."""

    evaluation_id: Any
    show_skeleton: bool = True
    outline_opacity: Optional[float] = Field(default=None, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _runtime_dirs() -> dict[str, Path]:
    """Resolve active runtime storage directories (respecting test monkeypatches)."""
    return {
        "upload": UPLOAD_DIR,
        "annotated": ANNOTATED_DIR,
        "outline": OUTLINE_DIR,
        "overlay": OVERLAY_DIR,
        "thumbnail": THUMBNAIL_DIR,
        "ref_poses": REFERENCE_POSES_DIR,
    }


def _ensure_runtime_dirs() -> dict[str, Path]:
    ensure_directories()
    dirs = _runtime_dirs()
    for key in ("upload", "annotated", "outline", "overlay", "thumbnail"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    return dirs


def _get_pipeline(
    request: Request,
) -> tuple[PoseDetector, PoseEvaluator, PoseRecommender, OutlineGenerator]:
    """Retrieve initialized ML models from app state or lazily load them."""
    state = request.app.state
    detector = getattr(state, "pose_detector", None)
    evaluator = getattr(state, "pose_evaluator", None)
    recommender = getattr(state, "pose_recommender", None)
    outline_gen = getattr(state, "outline_generator", None)

    if detector is None:
        detector = PoseDetector()
        state.pose_detector = detector

    if evaluator is None:
        evaluator = PoseEvaluator(model_path=app_config.EVALUATOR_MODEL_PATH)
        evaluator.load_model()
        state.pose_evaluator = evaluator
    elif evaluator.model is None:
        evaluator.load_model()

    if recommender is None:
        recommender = PoseRecommender(
            references_dir=REFERENCE_POSES_DIR,
            evaluator=evaluator,
        )
        recommender.load_references()
        state.pose_recommender = recommender
    elif not recommender.references:
        recommender.load_references()

    if outline_gen is None:
        outline_gen = _default_outline_generator
        state.outline_generator = outline_gen

    state.models_loaded = True
    return detector, evaluator, recommender, outline_gen


async def _ensure_db_ready(db: aiosqlite.Connection) -> None:
    """Ensure SQLite tables exist and reference poses are seeded on the active connection."""
    cursor = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='evaluations'"
    )
    has_eval = await cursor.fetchone()
    await cursor.close()

    cursor = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='reference_poses'"
    )
    has_refs = await cursor.fetchone()
    await cursor.close()

    if has_eval is None or has_refs is None:
        await db.executescript(
            """
            CREATE TABLE IF NOT EXISTS reference_poses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                keypoints_json TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                image_path TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                landmarks_json TEXT NOT NULL,
                pose_score REAL NOT NULL,
                suggestions_json TEXT NOT NULL,
                recommended_pose_id INTEGER,
                outline_image_path TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                FOREIGN KEY (recommended_pose_id) REFERENCES reference_poses(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_evaluations_created_at
                ON evaluations(created_at DESC, id DESC);

            CREATE INDEX IF NOT EXISTS idx_reference_poses_category
                ON reference_poses(category);
            """
        )
        await db.commit()

    count_cursor = await db.execute("SELECT COUNT(*) FROM reference_poses")
    row = await count_cursor.fetchone()
    await count_cursor.close()
    ref_count = int(row[0]) if row else 0
    if ref_count == 0:
        await seed_reference_poses(db=db, reference_poses_dir=REFERENCE_POSES_DIR)


def _save_bgr_image(image: np.ndarray, dest_path: Path) -> None:
    """Persist a BGR numpy image to disk using OpenCV with a PIL fallback."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dest_path), image)
    if ok and dest_path.exists():
        return

    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr, mode="L")
    else:
        pil_img = Image.fromarray(arr[:, :, ::-1], mode="RGB")
    pil_img.save(dest_path)


def _load_bgr_image(image_path: Path) -> Optional[np.ndarray]:
    """Load an image file from disk into a 3-channel BGR numpy array."""
    if not image_path.exists() or not image_path.is_file():
        return None
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        with Image.open(image_path) as pil_img:
            rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
            return rgb[:, :, ::-1].copy()
    except Exception:
        return None


def _resolve_upload_subpath(url_or_path: Optional[str]) -> Optional[Path]:
    """Resolve a stored '/uploads/...' URL or local path against active directories."""
    if not url_or_path:
        return None
    raw = str(url_or_path).strip()
    dirs = _runtime_dirs()

    normalized = raw.replace("\\", "/")
    if normalized.startswith("/uploads/annotated/"):
        return dirs["annotated"] / Path(normalized).name
    if normalized.startswith("/uploads/outlines/"):
        return dirs["outline"] / Path(normalized).name
    if normalized.startswith("/uploads/overlays/"):
        return dirs["overlay"] / Path(normalized).name
    if normalized.startswith("/uploads/thumbnails/"):
        return dirs["thumbnail"] / Path(normalized).name
    if normalized.startswith("/uploads/"):
        return dirs["upload"] / normalized[len("/uploads/"):]

    candidate = Path(raw)
    if candidate.exists():
        return candidate
    return dirs["upload"] / candidate.name


def _derive_sibling_urls(image_path: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Derive skeleton and thumbnail URLs from a saved upload path stem."""
    if not image_path:
        return None, None

    dirs = _runtime_dirs()
    stem = Path(image_path).stem

    skeleton_name = f"skeleton_{stem}.jpg"
    skeleton_path = dirs["annotated"] / skeleton_name
    skeleton_url = f"/uploads/annotated/{skeleton_name}" if skeleton_path.exists() else None

    thumb_name = f"thumb_{stem}.jpg"
    thumb_path = dirs["thumbnail"] / thumb_name
    if not thumb_path.exists():
        orig_disk = _resolve_upload_subpath(image_path)
        if orig_disk is not None and orig_disk.exists():
            try:
                created = Path(create_thumbnail(orig_disk, size=(200, 200)))
                if created != thumb_path and created.exists():
                    thumb_path = created
            except Exception:
                pass
    thumb_url = f"/uploads/thumbnails/{thumb_path.name}" if thumb_path.exists() else image_path
    return skeleton_url, thumb_url


def _check_full_body_visible(landmarks: list[dict[str, Any]]) -> bool:
    """Return True when hips and lower-body landmarks are reasonably visible in frame."""
    if len(landmarks) < 29:
        return False
    lower_indices = (LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)
    visible_lower = sum(
        1
        for idx in lower_indices
        if float(landmarks[idx].get("visibility", 0.0)) >= 0.3
        and -0.05 <= float(landmarks[idx].get("y", -1.0)) <= 1.05
    )
    return visible_lower >= 4


def _load_json_reference_poses(category: Optional[str] = None) -> list[dict[str, Any]]:
    """Load reference pose entries directly from REFERENCE_POSES_DIR JSON files."""
    poses_dir = Path(REFERENCE_POSES_DIR)
    if not poses_dir.exists():
        return []

    raw_entries: list[dict[str, Any]] = []
    for json_file in sorted(poses_dir.glob("*.json")):
        try:
            with json_file.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue

        if isinstance(payload, list):
            raw_entries.extend(item for item in payload if isinstance(item, dict))
        elif isinstance(payload, dict):
            if isinstance(payload.get("poses"), list):
                raw_entries.extend(item for item in payload["poses"] if isinstance(item, dict))
            else:
                raw_entries.append(payload)

    normalized_cat = category.strip().lower() if category else None
    results: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_entries, start=1):
        keypoints = entry.get("keypoints") or entry.get("landmarks") or []
        name = entry.get("name")
        if not name or not keypoints:
            continue
        cat = str(entry.get("category", "general")).strip().lower()
        if normalized_cat and normalized_cat != "all" and cat != normalized_cat:
            continue
        results.append(
            {
                "id": str(entry.get("id", idx)),
                "name": str(name),
                "category": cat,
                "description": str(entry.get("description", "")),
                "image_path": str(entry.get("image_path", "")),
                "keypoints": keypoints,
            }
        )
    return results


def _format_reference_pose(pose: dict[str, Any]) -> dict[str, Any]:
    """Normalize reference pose dictionary fields for JSON responses."""
    return {
        "id": str(pose["id"]),
        "name": str(pose["name"]),
        "category": str(pose["category"]).lower(),
        "description": str(pose.get("description", "")),
        "image_path": str(pose.get("image_path", "")),
        "keypoints": pose.get("keypoints", []),
    }


def _parse_int_id(raw_id: Any, label: str = "evaluation_id") -> int:
    """Parse an integer identifier strictly, rejecting booleans and non-positive values."""
    if isinstance(raw_id, bool):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} must be an integer or numeric string, not a boolean.",
        )
    try:
        parsed = int(str(raw_id).strip())
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}: '{raw_id}'.",
        ) from exc
    if parsed <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} must be a positive identifier.",
        )
    return parsed


async def _resolve_db_reference_pose_id(
    db: aiosqlite.Connection,
    rec_pose: dict[str, Any],
) -> Optional[int]:
    """Map recommended pose metadata (int or string ID / name) to its SQLite integer FK ID."""
    raw_id = rec_pose.get("id")
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        existing = await get_reference_pose_by_id(raw_id, db=db)
        if existing is not None:
            return int(existing["id"])

    name = str(rec_pose.get("name", "")).strip()
    if name:
        cursor = await db.execute(
            "SELECT id FROM reference_poses WHERE LOWER(name) = LOWER(?) LIMIT 1",
            (name,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is not None:
            return int(row["id"])
    return None


def _cleanup_paths(paths: list[Optional[Path]]) -> None:
    """Best-effort deletion of generated files on error or evaluation removal."""
    for p in paths:
        if p is not None:
            try:
                if p.exists() and p.is_file():
                    p.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@router.post("/evaluate-pose", status_code=status.HTTP_200_OK)
async def evaluate_pose(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    image: Optional[UploadFile] = File(default=None),
    category: str = Form(default="general"),
    db: aiosqlite.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Evaluate an uploaded photograph and return score, feedback, recommendation, and outline."""
    dirs = _ensure_runtime_dirs()
    await _ensure_db_ready(db)

    upload = file if file is not None else image
    if upload is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An image file ('file' or 'image') must be provided.",
        )

    filename = upload.filename or ""
    ext = Path(filename).suffix.lower() if filename else ""
    if ext not in VALID_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Only JPG, JPEG, and PNG images are allowed.",
        )

    if not validate_image(upload):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid, empty, or oversized image file (maximum size 10 MB, JPG/JPEG/PNG only).",
        )

    raw_bytes = await upload.read()
    await upload.seek(0)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(raw_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum allowed size of {MAX_FILE_SIZE // (1024 * 1024)} MB.",
        )

    saved_path = Path(save_upload(upload, dirs["upload"]))
    created_files: list[Optional[Path]] = [saved_path]

    try:
        bgr_image = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr_image is None:
            bgr_image = _load_bgr_image(saved_path)
        if bgr_image is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not decode uploaded file as a valid JPG or PNG image.",
            )

        detector, evaluator, recommender, outline_gen = _get_pipeline(request)
        detection = detector.detect(bgr_image)
        if not detection or not detection.get("detected") or not detection.get("landmarks"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "No human pose detected in the image. Please upload a clear, well-lit photo "
                    "where your body is unobstructed and visible in the frame."
                ),
            )

        landmarks = detection["landmarks"]
        extract_features(landmarks)  # Verify feature extraction succeeds cleanly

        normalized_category = (category or "general").strip().lower() or "general"
        eval_result = evaluator.evaluate(landmarks, category=normalized_category)
        rec_result = recommender.recommend(
            landmarks,
            category=normalized_category,
            user_score=eval_result["score"],
        )

        rec_pose = rec_result["recommended_pose"]
        rec_keypoints = rec_result["keypoints"]

        file_stem = saved_path.stem
        skeleton_filename = f"skeleton_{file_stem}.jpg"
        skeleton_path = dirs["annotated"] / skeleton_filename
        annotated_img = detection.get("annotated_image")
        if annotated_img is None:
            annotated_img = bgr_image.copy()
        _save_bgr_image(annotated_img, skeleton_path)
        created_files.append(skeleton_path)

        outline_img = outline_gen.generate_outline(
            rec_keypoints,
            image_width=OUTLINE_WIDTH,
            image_height=OUTLINE_HEIGHT,
            line_color=OUTLINE_LINE_COLOR,
            line_thickness=OUTLINE_LINE_THICKNESS,
            bg_color=OUTLINE_BG_COLOR,
        )
        outline_filename = f"outline_{file_stem}.png"
        outline_path = dirs["outline"] / outline_filename
        _save_bgr_image(outline_img, outline_path)
        created_files.append(outline_path)

        thumb_path = Path(create_thumbnail(saved_path, size=(200, 200)))
        created_files.append(thumb_path)

        orig_url = f"/uploads/{saved_path.name}"
        skeleton_url = f"/uploads/annotated/{skeleton_filename}"
        outline_url = f"/uploads/outlines/{outline_filename}"
        thumbnail_url = f"/uploads/thumbnails/{thumb_path.name}"

        db_rec_pose_id = await _resolve_db_reference_pose_id(db, rec_pose)
        evaluation_id = await save_evaluation(
            image_path=orig_url,
            landmarks_json=landmarks,
            pose_score=float(eval_result["score"]),
            suggestions_json=eval_result["suggestions"],
            recommended_pose_id=db_rec_pose_id,
            outline_image_path=outline_url,
            db=db,
        )

        return {
            "evaluation_id": str(evaluation_id),
            "landmarks": landmarks,
            "full_body_visible": _check_full_body_visible(landmarks),
            "pose_score": float(eval_result["score"]),
            "suggestions": list(eval_result["suggestions"]),
            "feature_scores": dict(eval_result["feature_scores"]),
            "recommended_pose": {
                "id": str(rec_pose["id"]),
                "name": str(rec_pose["name"]),
                "category": str(rec_pose["category"]),
                "description": str(rec_pose.get("description", "")),
                "similarity_score": float(rec_result["similarity_score"]),
                "keypoints": rec_keypoints,
            },
            "original_image_url": orig_url,
            "skeleton_image_url": skeleton_url,
            "outline_image_url": outline_url,
            "thumbnail_url": thumbnail_url,
            "category": normalized_category,
        }
    except HTTPException:
        _cleanup_paths(created_files)
        raise
    except Exception as exc:
        _cleanup_paths(created_files)
        logger.exception("Pose evaluation failed unexpectedly: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pose evaluation failed: {exc}",
        ) from exc


@router.post("/recommend-pose", status_code=status.HTTP_200_OK)
async def recommend_pose(
    request: Request,
    payload: RecommendPoseRequest,
) -> dict[str, Any]:
    """Recommend a higher-scoring reference pose closest to the supplied landmarks."""
    _, evaluator, recommender, _ = _get_pipeline(request)
    normalized_category = (payload.category or "general").strip().lower() or "general"

    try:
        eval_result = evaluator.evaluate(payload.landmarks, category=normalized_category)
        rec_result = recommender.recommend(
            payload.landmarks,
            category=normalized_category,
            user_score=eval_result["score"],
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    rec_pose = rec_result["recommended_pose"]
    similarity = float(rec_result["similarity_score"])

    return {
        "id": str(rec_pose["id"]),
        "name": str(rec_pose["name"]),
        "category": str(rec_pose["category"]),
        "description": str(rec_pose.get("description", "")),
        "similarity_score": similarity,
        "pose_score": float(rec_pose["pose_score"]),
        "keypoints": rec_result["keypoints"],
        "recommended_pose": {
            "id": str(rec_pose["id"]),
            "name": str(rec_pose["name"]),
            "category": str(rec_pose["category"]),
            "description": str(rec_pose.get("description", "")),
            "similarity_score": similarity,
            "pose_score": float(rec_pose["pose_score"]),
        },
        "user_score": float(rec_result["user_score"]),
    }


@router.post("/generate-outline", status_code=status.HTTP_200_OK)
async def generate_outline_endpoint(
    request: Request,
    payload: GenerateOutlineRequest,
) -> dict[str, Any]:
    """Generate a white contour outline image from pose keypoints and save to disk."""
    dirs = _ensure_runtime_dirs()
    outline_gen = getattr(request.app.state, "outline_generator", None) or _default_outline_generator

    try:
        outline_img = outline_gen.generate_outline(
            payload.keypoints,
            image_width=payload.width,
            image_height=payload.height,
            line_color=OUTLINE_LINE_COLOR,
            line_thickness=OUTLINE_LINE_THICKNESS,
            bg_color=OUTLINE_BG_COLOR,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    filename = f"outline_{uuid.uuid4().hex}.png"
    out_path = dirs["outline"] / filename
    _save_bgr_image(outline_img, out_path)
    outline_url = f"/uploads/outlines/{filename}"

    return {
        "outline_image_url": outline_url,
        "outline_url": outline_url,
        "width": payload.width,
        "height": payload.height,
    }


@router.post("/generate-overlay", status_code=status.HTTP_200_OK)
async def generate_overlay_endpoint(
    request: Request,
    payload: GenerateOverlayRequest,
    db: aiosqlite.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Generate an overlay image blending the recommended outline onto the original photo."""
    dirs = _ensure_runtime_dirs()
    await _ensure_db_ready(db)

    eval_int_id = _parse_int_id(payload.evaluation_id, label="evaluation_id")
    evaluation = await get_evaluation_by_id(eval_int_id, db=db)
    if evaluation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation '{eval_int_id}' not found.",
        )

    orig_path = _resolve_upload_subpath(evaluation.get("image_path"))
    orig_img = _load_bgr_image(orig_path) if orig_path is not None else None
    if orig_img is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original image file for this evaluation was not found on disk.",
        )

    landmarks = evaluation.get("landmarks") or []
    outline_keypoints: Optional[list[dict[str, Any]]] = None

    rec_pose_id = evaluation.get("recommended_pose_id")
    if rec_pose_id is not None:
        ref_pose = await get_reference_pose_by_id(int(rec_pose_id), db=db)
        if ref_pose and ref_pose.get("keypoints"):
            outline_keypoints = ref_pose["keypoints"]

    _, _, recommender, outline_gen = _get_pipeline(request)
    if not outline_keypoints:
        if landmarks:
            rec_cat = str(evaluation.get("recommended_pose_category") or "general")
            rec_result = recommender.recommend(landmarks, category=rec_cat)
            outline_keypoints = rec_result["keypoints"]
        elif recommender.references:
            outline_keypoints = recommender.references[0]["keypoints"]
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No reference outline keypoints available for this evaluation.",
            )

    overlay_img = outline_gen.generate_overlay(
        original_image=orig_img,
        outline_keypoints=outline_keypoints,
        original_landmarks=landmarks if landmarks else outline_keypoints,
        show_skeleton=payload.show_skeleton,
    )

    if payload.outline_opacity is not None and payload.outline_opacity < 0.99:
        base_for_blend = orig_img.copy()
        if payload.show_skeleton and landmarks:
            skel_url, _ = _derive_sibling_urls(evaluation.get("image_path"))
            skel_disk = _resolve_upload_subpath(skel_url)
            skel_loaded = _load_bgr_image(skel_disk) if skel_disk is not None else None
            if skel_loaded is not None and skel_loaded.shape == base_for_blend.shape:
                base_for_blend = skel_loaded

        alpha = float(np.clip(payload.outline_opacity, 0.0, 1.0))
        overlay_img = cv2.addWeighted(overlay_img, alpha, base_for_blend, 1.0 - alpha, 0.0)

    filename = f"overlay_{eval_int_id}_{uuid.uuid4().hex[:8]}.jpg"
    out_path = dirs["overlay"] / filename
    _save_bgr_image(overlay_img, out_path)
    overlay_url = f"/uploads/overlays/{filename}"

    return {
        "overlay_image_url": overlay_url,
        "overlay_url": overlay_url,
        "evaluation_id": str(eval_int_id),
        "show_skeleton": payload.show_skeleton,
    }


@router.get("/reference-poses", status_code=status.HTTP_200_OK)
async def list_reference_poses(
    category: Optional[str] = Query(default=None),
    db: aiosqlite.Connection = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return curated reference poses from SQLite (or JSON fallback), optionally filtered by category."""
    await _ensure_db_ready(db)
    if category and category.strip():
        db_poses = await get_reference_poses_by_category(category.strip(), db=db)
    else:
        db_poses = await get_reference_poses(db=db)

    if db_poses:
        return [_format_reference_pose(p) for p in db_poses]

    # Only fall back to JSON when the reference table itself is empty
    total_cursor = await db.execute("SELECT COUNT(*) FROM reference_poses")
    row = await total_cursor.fetchone()
    await total_cursor.close()
    if row and int(row[0]) > 0:
        return []

    return _load_json_reference_poses(category=category)


@router.get("/reference-poses/{pose_id}", status_code=status.HTTP_200_OK)
async def get_reference_pose(
    pose_id: str,
    db: aiosqlite.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Return a single reference pose with keypoints by numeric or string ID."""
    await _ensure_db_ready(db)
    cleaned = pose_id.strip()

    if cleaned.isdigit():
        pose = await get_reference_pose_by_id(int(cleaned), db=db)
        if pose is not None:
            return _format_reference_pose(pose)

    json_poses = _load_json_reference_poses()
    for jp in json_poses:
        if jp["id"] == cleaned:
            cursor = await db.execute(
                """
                SELECT id, name, category, keypoints_json, description, image_path
                FROM reference_poses
                WHERE LOWER(name) = LOWER(?)
                LIMIT 1
                """,
                (jp["name"],),
            )
            row = await cursor.fetchone()
            await cursor.close()
            if row is not None:
                return {
                    "id": cleaned,
                    "name": row["name"],
                    "category": str(row["category"]).lower(),
                    "description": row["description"] or "",
                    "image_path": row["image_path"] or "",
                    "keypoints": jp["keypoints"],
                }
            return jp

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Reference pose '{pose_id}' not found.",
    )


@router.get("/pose-categories", status_code=status.HTTP_200_OK)
async def get_pose_categories(
    db: aiosqlite.Connection = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return available pose categories with pose counts."""
    await _ensure_db_ready(db)
    poses = await get_reference_poses(db=db)
    if not poses:
        poses = _load_json_reference_poses()

    counts: dict[str, int] = {}
    for cat in POSE_CATEGORIES:
        counts[cat] = 0
    for pose in poses:
        cat = str(pose.get("category", "general")).strip().lower()
        counts[cat] = counts.get(cat, 0) + 1

    # Return categories in canonical order, keeping configured categories and any non-zero extras
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cat in list(POSE_CATEGORIES) + sorted(counts.keys()):
        if cat in seen:
            continue
        seen.add(cat)
        cnt = counts.get(cat, 0)
        if cnt > 0 or cat in POSE_CATEGORIES:
            ordered.append(
                {
                    "id": cat,
                    "category": cat,
                    "name": cat.replace("_", " ").title(),
                    "count": cnt,
                }
            )
    return ordered


@router.get("/evaluation-history", status_code=status.HTTP_200_OK)
async def list_evaluation_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: aiosqlite.Connection = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return past pose evaluations ordered newest first with thumbnails, scores, and dates."""
    await _ensure_db_ready(db)
    records = await get_evaluations(limit=limit, offset=offset, db=db)

    history: list[dict[str, Any]] = []
    for rec in records:
        skeleton_url, thumbnail_url = _derive_sibling_urls(rec.get("image_path"))
        eval_id_str = str(rec["id"])
        rec_pose_id = rec.get("recommended_pose_id")
        category = str(rec.get("recommended_pose_category") or "general").lower()

        history.append(
            {
                "id": eval_id_str,
                "evaluation_id": eval_id_str,
                "image_path": rec["image_path"],
                "original_image_url": rec["image_path"],
                "thumbnail_url": thumbnail_url,
                "skeleton_image_path": skeleton_url or rec["image_path"],
                "skeleton_image_url": skeleton_url or rec["image_path"],
                "outline_image_path": rec.get("outline_image_path"),
                "outline_image_url": rec.get("outline_image_path"),
                "pose_score": float(rec["pose_score"]),
                "suggestions": rec.get("suggestions", []),
                "recommended_pose_id": str(rec_pose_id) if rec_pose_id is not None else None,
                "recommended_pose_name": rec.get("recommended_pose_name"),
                "recommended_pose_category": rec.get("recommended_pose_category"),
                "category": category,
                "created_at": rec["created_at"],
            }
        )
    return history


@router.get("/evaluations/{evaluation_id}", status_code=status.HTTP_200_OK)
async def get_evaluation_detail(
    request: Request,
    evaluation_id: str,
    db: aiosqlite.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Return full details for a single saved evaluation."""
    await _ensure_db_ready(db)
    eval_int_id = _parse_int_id(evaluation_id, label="evaluation_id")

    record = await get_evaluation_by_id(eval_int_id, db=db)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation '{evaluation_id}' not found.",
        )

    skeleton_url, thumbnail_url = _derive_sibling_urls(record.get("image_path"))
    category = str(record.get("recommended_pose_category") or "general").lower()
    landmarks = record.get("landmarks") or []

    feature_scores: dict[str, float] = {}
    if landmarks:
        try:
            _, evaluator, _, _ = _get_pipeline(request)
            feats, _ = extract_features(landmarks)
            feature_scores = evaluator._calculate_feature_scores(feats, category=category)
        except Exception:
            feature_scores = {}

    rec_pose_id = record.get("recommended_pose_id")
    eval_id_str = str(record["id"])

    return {
        "id": eval_id_str,
        "evaluation_id": eval_id_str,
        "image_path": record["image_path"],
        "original_image_url": record["image_path"],
        "thumbnail_url": thumbnail_url,
        "skeleton_image_path": skeleton_url or record["image_path"],
        "skeleton_image_url": skeleton_url or record["image_path"],
        "outline_image_path": record.get("outline_image_path"),
        "outline_image_url": record.get("outline_image_path"),
        "landmarks": landmarks,
        "pose_score": float(record["pose_score"]),
        "suggestions": record.get("suggestions", []),
        "feature_scores": feature_scores,
        "recommended_pose_id": str(rec_pose_id) if rec_pose_id is not None else None,
        "recommended_pose_name": record.get("recommended_pose_name"),
        "recommended_pose_category": record.get("recommended_pose_category"),
        "recommended_pose_description": record.get("recommended_pose_description"),
        "category": category,
        "created_at": record["created_at"],
    }


@router.delete("/evaluations/{evaluation_id}", status_code=status.HTTP_200_OK)
async def remove_evaluation(
    evaluation_id: str,
    db: aiosqlite.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Delete an evaluation record and clean up its generated image files."""
    await _ensure_db_ready(db)
    eval_int_id = _parse_int_id(evaluation_id, label="evaluation_id")

    existing = await get_evaluation_by_id(eval_int_id, db=db)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation '{evaluation_id}' not found.",
        )

    deleted = await delete_evaluation(eval_int_id, db=db)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation '{evaluation_id}' not found.",
        )

    dirs = _runtime_dirs()
    orig_path = _resolve_upload_subpath(existing.get("image_path"))
    outline_path = _resolve_upload_subpath(existing.get("outline_image_path"))

    paths_to_remove: list[Optional[Path]] = [orig_path, outline_path]
    if existing.get("image_path"):
        stem = Path(str(existing["image_path"])).stem
        paths_to_remove.append(dirs["thumbnail"] / f"thumb_{stem}.jpg")
        paths_to_remove.append(dirs["annotated"] / f"skeleton_{stem}.jpg")
        paths_to_remove.append(dirs["annotated"] / f"annotated_{stem}.jpg")

    overlay_files = list(dirs["overlay"].glob(f"overlay_{eval_int_id}_*"))
    paths_to_remove.extend(overlay_files)
    _cleanup_paths(paths_to_remove)

    return {
        "status": "deleted",
        "deleted": True,
        "id": str(eval_int_id),
        "evaluation_id": str(eval_int_id),
    }
