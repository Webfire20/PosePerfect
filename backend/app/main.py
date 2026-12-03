"""FastAPI application entrypoint for PosePerfect AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import aiosqlite
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import config as app_config
from app.api.routes import router as api_router
from app.config import (
    API_PREFIX,
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    OUTLINE_DIR,
    OVERLAY_DIR,
    THUMBNAIL_DIR,
    UPLOAD_DIR,
    ensure_directories,
)
from app.database.db import init_db
from app.models.outline_generator import OutlineGenerator
from app.models.pose_detector import PoseDetector
from app.models.pose_evaluator import PoseEvaluator
from app.models.pose_recommender import PoseRecommender

logger = logging.getLogger(__name__)

ensure_directories()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize SQLite database and load ML models on application startup."""
    ensure_directories()
    await init_db(
        db_path=app_config.DATABASE_PATH,
        reference_poses_dir=app_config.REFERENCE_POSES_DIR,
    )

    detector = PoseDetector()
    evaluator = PoseEvaluator()
    evaluator.load_model()

    recommender = PoseRecommender(
        references_dir=app_config.REFERENCE_POSES_DIR,
        evaluator=evaluator,
    )
    recommender.load_references()

    application.state.pose_detector = detector
    application.state.pose_evaluator = evaluator
    application.state.pose_recommender = recommender
    application.state.outline_generator = OutlineGenerator()
    application.state.models_loaded = True

    logger.info(
        "%s v%s initialized with %d reference poses.",
        APP_NAME,
        APP_VERSION,
        len(recommender.references),
    )
    try:
        yield
    finally:
        detector.close()
        application.state.models_loaded = False


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve uploaded, annotated, outline, and overlay images
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/outlines", StaticFiles(directory=str(OUTLINE_DIR)), name="outlines")
app.mount("/overlays", StaticFiles(directory=str(OVERLAY_DIR)), name="overlays")
app.mount("/thumbnails", StaticFiles(directory=str(THUMBNAIL_DIR)), name="thumbnails")

_router_prefix = (
    ""
    if getattr(api_router, "prefix", "").rstrip("/") == API_PREFIX.rstrip("/")
    else API_PREFIX
)
app.include_router(api_router, prefix=_router_prefix)


@app.get("/", tags=["Root"])
async def root() -> dict[str, object]:
    """Return application metadata and available endpoint paths."""
    return {
        "name": APP_NAME,
        "version": APP_VERSION,
        "description": APP_DESCRIPTION,
        "status": "running",
        "docs_url": "/docs",
        "health_url": "/health",
        "api_prefix": API_PREFIX,
    }


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, object]:
    """Verify database connectivity and ML model readiness."""
    db_status = "disconnected"
    try:
        async with aiosqlite.connect(str(app_config.DATABASE_PATH)) as conn:
            await conn.execute("SELECT 1")
            db_status = "connected"
    except Exception as exc:
        logger.warning("Health check database query failed: %s", exc)

    models_loaded = bool(
        getattr(app.state, "models_loaded", False)
        and getattr(app.state, "pose_evaluator", None) is not None
        and getattr(app.state.pose_evaluator, "model", None) is not None
    )

    recommender = getattr(app.state, "pose_recommender", None)
    pose_count = len(recommender.references) if recommender else 0

    return {
        "status": "healthy" if db_status == "connected" and models_loaded else "degraded",
        "app_name": APP_NAME,
        "version": APP_VERSION,
        "database": db_status,
        "models_loaded": models_loaded,
        "reference_poses_count": pose_count,
    }
