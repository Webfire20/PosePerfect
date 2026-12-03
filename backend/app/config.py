"""Application configuration for PosePerfect AI."""

from pathlib import Path

APP_NAME = "PosePerfect AI"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = "ML-Based Photography Pose Evaluation and Outline-Based Pose Recommendation System"
API_PREFIX = "/api"

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
UPLOAD_DIR = BASE_DIR / "uploads"
ANNOTATED_DIR = UPLOAD_DIR / "annotated"
OUTLINE_DIR = UPLOAD_DIR / "outlines"
OVERLAY_DIR = UPLOAD_DIR / "overlays"
THUMBNAIL_DIR = UPLOAD_DIR / "thumbnails"
MODEL_DIR = BASE_DIR / "ml_models"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
_DEFAULT_SAVED_RF = SAVED_MODELS_DIR / "pose_evaluator_rf.joblib"
EVALUATOR_MODEL_PATH = (
    _DEFAULT_SAVED_RF if _DEFAULT_SAVED_RF.exists() else MODEL_DIR / "pose_evaluator.joblib"
)
REFERENCE_POSES_DIR = APP_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

# Database
DATABASE_PATH = BASE_DIR / "poseperfect.db"
DATABASE_URL = f"sqlite+aiosqlite:///{DATABASE_PATH}"

# File upload constraints
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# MediaPipe settings
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.5
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5
MEDIAPIPE_MODEL_COMPLEXITY = 2
MP_STATIC_IMAGE_MODE = True
MP_MODEL_COMPLEXITY = MEDIAPIPE_MODEL_COMPLEXITY
MP_ENABLE_SEGMENTATION = False
MP_MIN_DETECTION_CONFIDENCE = MEDIAPIPE_MIN_DETECTION_CONFIDENCE
MP_MIN_TRACKING_CONFIDENCE = MEDIAPIPE_MIN_TRACKING_CONFIDENCE

# Pose evaluation
POSE_CATEGORIES = ["casual", "portrait", "fashion", "professional", "full_body"]

# Outline generation
OUTLINE_WIDTH = 800
OUTLINE_HEIGHT = 1200
OUTLINE_LINE_COLOR = (255, 255, 255)
OUTLINE_LINE_THICKNESS = 2
OUTLINE_BG_COLOR = (20, 20, 30)


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for d in [
        UPLOAD_DIR,
        ANNOTATED_DIR,
        OUTLINE_DIR,
        OVERLAY_DIR,
        THUMBNAIL_DIR,
        MODEL_DIR,
        STATIC_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


ensure_directories()
