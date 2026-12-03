"""Machine learning pose quality evaluator and coaching suggestion generator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from app.config import EVALUATOR_MODEL_PATH, MODEL_DIR
from app.models.feature_extractor import (
    FEATURE_NAMES,
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    _parse_landmarks,
    calculate_angle,
    calculate_body_alignment,
    calculate_symmetry_score,
    extract_features,
)

logger = logging.getLogger(__name__)

# Category-specific adjustments for symmetry tolerance and posture emphasis
_CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "general": {"symmetry_tolerance": 0.0, "pose_bonus": 0.0},
    "portrait": {"symmetry_tolerance": 4.0, "pose_bonus": 1.5},
    "standing": {"symmetry_tolerance": 0.0, "pose_bonus": 0.0},
    "fashion": {"symmetry_tolerance": 12.0, "pose_bonus": 2.0},
    "editorial": {"symmetry_tolerance": 14.0, "pose_bonus": 2.0},
    "casual": {"symmetry_tolerance": 8.0, "pose_bonus": 1.0},
    "fitness": {"symmetry_tolerance": 2.0, "pose_bonus": 0.5},
    "action": {"symmetry_tolerance": 15.0, "pose_bonus": 2.0},
}


def _trapezoid_score(
    value: float,
    ideal_low: float,
    ideal_high: float,
    min_bound: float,
    max_bound: float,
) -> float:
    """Map a normalized [0, 1] feature to [0, 100] with a flat optimal plateau."""
    if ideal_low <= value <= ideal_high:
        return 100.0
    if value < ideal_low:
        denom = max(ideal_low - min_bound, 1e-6)
        return float(np.clip(((value - min_bound) / denom) * 100.0, 0.0, 100.0))
    denom = max(max_bound - ideal_high, 1e-6)
    return float(np.clip(((max_bound - value) / denom) * 100.0, 0.0, 100.0))


def _compute_domain_pose_score(features: np.ndarray) -> float:
    """Compute a domain-grounded photography pose quality target in [0, 100]."""
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}

    spine_align = float(features[idx["spine_alignment"]]) * 100.0
    shoulder_align = float(features[idx["shoulder_alignment"]]) * 100.0
    hip_align = float(features[idx["hip_alignment"]]) * 100.0
    head_align = float(features[idx["head_alignment"]]) * 100.0
    spine_curv_score = (1.0 - float(features[idx["spine_curvature"]])) * 100.0
    spine_angle_score = _trapezoid_score(
        float(features[idx["spine_angle"]]), 0.88, 1.0, 0.55, 1.0
    )

    arm_sym = float(features[idx["arm_symmetry"]]) * 100.0
    leg_sym = float(features[idx["leg_symmetry"]]) * 100.0
    parallelism = float(features[idx["shoulder_hip_parallelism"]]) * 100.0

    # Natural relaxed elbow bend (~115-168 deg) scores highest; rigid 180 or cramped <50 drops
    l_elbow_score = _trapezoid_score(
        float(features[idx["left_elbow_angle"]]), 0.62, 0.93, 0.20, 1.0
    )
    r_elbow_score = _trapezoid_score(
        float(features[idx["right_elbow_angle"]]), 0.62, 0.93, 0.20, 1.0
    )
    # Shoulder abduction (~10-55 deg)
    l_shoulder_score = _trapezoid_score(
        float(features[idx["left_shoulder_angle"]]), 0.08, 0.36, 0.0, 0.85
    )
    r_shoulder_score = _trapezoid_score(
        float(features[idx["right_shoulder_angle"]]), 0.08, 0.36, 0.0, 0.85
    )

    l_knee_score = _trapezoid_score(
        float(features[idx["left_knee_angle"]]), 0.82, 0.99, 0.45, 1.0
    )
    r_knee_score = _trapezoid_score(
        float(features[idx["right_knee_angle"]]), 0.82, 0.99, 0.45, 1.0
    )

    arm_span_score = _trapezoid_score(
        float(features[idx["arm_span_ratio"]]), 0.26, 0.68, 0.04, 0.98
    )
    torso_leg_score = _trapezoid_score(
        float(features[idx["torso_to_leg_ratio"]]), 0.33, 0.50, 0.15, 0.72
    )
    shoulder_hip_score = _trapezoid_score(
        float(features[idx["shoulder_to_hip_ratio"]]), 0.33, 0.58, 0.12, 0.90
    )
    stance_score = _trapezoid_score(
        float(features[idx["stance_width_ratio"]]), 0.24, 0.56, 0.04, 0.92
    )
    visibility_score = float(features[idx["average_visibility"]]) * 100.0

    # Intentional editorial asymmetry is rewarded when posture and head alignment are poised
    poise = 0.5 * spine_align + 0.5 * head_align
    effective_arm_sym = arm_sym + (0.20 * (100.0 - arm_sym) if poise > 78.0 else 0.0)

    weighted = (
        0.16 * spine_align
        + 0.06 * spine_curv_score
        + 0.05 * spine_angle_score
        + 0.12 * shoulder_align
        + 0.08 * hip_align
        + 0.08 * head_align
        + 0.07 * effective_arm_sym
        + 0.06 * leg_sym
        + 0.05 * parallelism
        + 0.04 * l_elbow_score
        + 0.04 * r_elbow_score
        + 0.03 * l_shoulder_score
        + 0.03 * r_shoulder_score
        + 0.025 * l_knee_score
        + 0.025 * r_knee_score
        + 0.04 * arm_span_score
        + 0.02 * stance_score
        + 0.01 * torso_leg_score
        + 0.005 * shoulder_hip_score
        + 0.005 * visibility_score
    )
    return float(np.clip(weighted, 0.0, 100.0))


class PoseEvaluator:
    """Evaluates human pose quality (0-100) using a trained scikit-learn regressor."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path: Path = Path(model_path) if model_path else EVALUATOR_MODEL_PATH
        self.model: Optional[RandomForestRegressor] = None

    @staticmethod
    def _generate_synthetic_dataset(
        n_samples: int = 3000,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create a diverse synthetic pose feature dataset spanning ideal to poor poses."""
        rng = np.random.default_rng(seed)
        n_features = len(FEATURE_NAMES)
        idx = {name: i for i, name in enumerate(FEATURE_NAMES)}

        X = np.zeros((n_samples, n_features), dtype=np.float32)
        y = np.zeros(n_samples, dtype=np.float32)

        for i in range(n_samples):
            archetype = rng.choice(["ideal", "editorial", "casual", "poor"], p=[0.30, 0.25, 0.25, 0.20])

            if archetype == "ideal":
                sample = {
                    "left_elbow_angle": rng.uniform(0.68, 0.90),
                    "right_elbow_angle": rng.uniform(0.68, 0.90),
                    "left_shoulder_angle": rng.uniform(0.10, 0.30),
                    "right_shoulder_angle": rng.uniform(0.10, 0.30),
                    "left_hip_angle": rng.uniform(0.88, 0.99),
                    "right_hip_angle": rng.uniform(0.88, 0.99),
                    "left_knee_angle": rng.uniform(0.88, 0.98),
                    "right_knee_angle": rng.uniform(0.88, 0.98),
                    "spine_angle": rng.uniform(0.92, 0.99),
                    "shoulder_alignment": rng.uniform(0.84, 0.99),
                    "hip_alignment": rng.uniform(0.82, 0.98),
                    "spine_alignment": rng.uniform(0.85, 0.99),
                    "spine_curvature": rng.uniform(0.01, 0.15),
                    "head_alignment": rng.uniform(0.84, 0.99),
                    "arm_symmetry": rng.uniform(0.78, 0.98),
                    "leg_symmetry": rng.uniform(0.80, 0.98),
                    "shoulder_hip_parallelism": rng.uniform(0.82, 0.99),
                    "arm_span_ratio": rng.uniform(0.32, 0.60),
                    "torso_to_leg_ratio": rng.uniform(0.36, 0.46),
                    "shoulder_to_hip_ratio": rng.uniform(0.38, 0.54),
                    "stance_width_ratio": rng.uniform(0.28, 0.50),
                    "average_visibility": rng.uniform(0.82, 1.00),
                }
            elif archetype == "editorial":
                sample = {
                    "left_elbow_angle": rng.uniform(0.45, 0.85),
                    "right_elbow_angle": rng.uniform(0.65, 0.94),
                    "left_shoulder_angle": rng.uniform(0.14, 0.42),
                    "right_shoulder_angle": rng.uniform(0.08, 0.30),
                    "left_hip_angle": rng.uniform(0.80, 0.97),
                    "right_hip_angle": rng.uniform(0.85, 0.99),
                    "left_knee_angle": rng.uniform(0.76, 0.97),
                    "right_knee_angle": rng.uniform(0.86, 0.99),
                    "spine_angle": rng.uniform(0.88, 0.98),
                    "shoulder_alignment": rng.uniform(0.70, 0.94),
                    "hip_alignment": rng.uniform(0.66, 0.90),
                    "spine_alignment": rng.uniform(0.80, 0.97),
                    "spine_curvature": rng.uniform(0.03, 0.20),
                    "head_alignment": rng.uniform(0.78, 0.97),
                    "arm_symmetry": rng.uniform(0.48, 0.80),
                    "leg_symmetry": rng.uniform(0.55, 0.85),
                    "shoulder_hip_parallelism": rng.uniform(0.65, 0.92),
                    "arm_span_ratio": rng.uniform(0.36, 0.72),
                    "torso_to_leg_ratio": rng.uniform(0.34, 0.48),
                    "shoulder_to_hip_ratio": rng.uniform(0.34, 0.56),
                    "stance_width_ratio": rng.uniform(0.22, 0.55),
                    "average_visibility": rng.uniform(0.75, 0.99),
                }
            elif archetype == "casual":
                sample = {
                    "left_elbow_angle": rng.uniform(0.40, 0.98),
                    "right_elbow_angle": rng.uniform(0.40, 0.98),
                    "left_shoulder_angle": rng.uniform(0.05, 0.45),
                    "right_shoulder_angle": rng.uniform(0.05, 0.45),
                    "left_hip_angle": rng.uniform(0.72, 0.96),
                    "right_hip_angle": rng.uniform(0.72, 0.96),
                    "left_knee_angle": rng.uniform(0.75, 0.99),
                    "right_knee_angle": rng.uniform(0.75, 0.99),
                    "spine_angle": rng.uniform(0.78, 0.94),
                    "shoulder_alignment": rng.uniform(0.55, 0.82),
                    "hip_alignment": rng.uniform(0.55, 0.82),
                    "spine_alignment": rng.uniform(0.55, 0.80),
                    "spine_curvature": rng.uniform(0.20, 0.45),
                    "head_alignment": rng.uniform(0.58, 0.84),
                    "arm_symmetry": rng.uniform(0.42, 0.82),
                    "leg_symmetry": rng.uniform(0.50, 0.84),
                    "shoulder_hip_parallelism": rng.uniform(0.52, 0.82),
                    "arm_span_ratio": rng.uniform(0.15, 0.65),
                    "torso_to_leg_ratio": rng.uniform(0.30, 0.52),
                    "shoulder_to_hip_ratio": rng.uniform(0.28, 0.60),
                    "stance_width_ratio": rng.uniform(0.14, 0.62),
                    "average_visibility": rng.uniform(0.60, 0.95),
                }
            else:
                sample = {
                    "left_elbow_angle": rng.uniform(0.15, 1.00),
                    "right_elbow_angle": rng.uniform(0.15, 1.00),
                    "left_shoulder_angle": rng.uniform(0.01, 0.70),
                    "right_shoulder_angle": rng.uniform(0.01, 0.70),
                    "left_hip_angle": rng.uniform(0.50, 0.90),
                    "right_hip_angle": rng.uniform(0.50, 0.90),
                    "left_knee_angle": rng.uniform(0.50, 1.00),
                    "right_knee_angle": rng.uniform(0.50, 1.00),
                    "spine_angle": rng.uniform(0.55, 0.84),
                    "shoulder_alignment": rng.uniform(0.15, 0.58),
                    "hip_alignment": rng.uniform(0.18, 0.60),
                    "spine_alignment": rng.uniform(0.15, 0.56),
                    "spine_curvature": rng.uniform(0.44, 0.85),
                    "head_alignment": rng.uniform(0.20, 0.62),
                    "arm_symmetry": rng.uniform(0.15, 0.58),
                    "leg_symmetry": rng.uniform(0.20, 0.62),
                    "shoulder_hip_parallelism": rng.uniform(0.15, 0.58),
                    "arm_span_ratio": rng.uniform(0.04, 0.88),
                    "torso_to_leg_ratio": rng.uniform(0.20, 0.65),
                    "shoulder_to_hip_ratio": rng.uniform(0.15, 0.75),
                    "stance_width_ratio": rng.uniform(0.04, 0.85),
                    "average_visibility": rng.uniform(0.30, 0.85),
                }

            vec = np.zeros(n_features, dtype=np.float32)
            for name, val in sample.items():
                vec[idx[name]] = float(np.clip(val, 0.0, 1.0))

            X[i] = vec
            base_score = _compute_domain_pose_score(vec)
            noisy_score = base_score + float(rng.normal(0.0, 1.8))
            y[i] = float(np.clip(noisy_score, 5.0, 98.5))

        return X, y

    def _train_default_model(self) -> RandomForestRegressor:
        """Train a RandomForestRegressor on synthetic pose features and persist to disk."""
        X_train, y_train = self._generate_synthetic_dataset(n_samples=3000, seed=42)
        regressor = RandomForestRegressor(
            n_estimators=160,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )
        regressor.fit(X_train, y_train)

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model": regressor,
            "feature_names": list(FEATURE_NAMES),
            "version": "1.0.0",
        }
        joblib.dump(artifact, self.model_path)
        logger.info("Trained and saved default PoseEvaluator model to %s", self.model_path)
        return regressor

    def load_model(self) -> RandomForestRegressor:
        """Load trained sklearn model from disk, or train and save a default model."""
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if (
                    isinstance(loaded, dict)
                    and loaded.get("feature_names") == list(FEATURE_NAMES)
                    and hasattr(loaded.get("model"), "predict")
                ):
                    self.model = loaded["model"]
                    return self.model
                if hasattr(loaded, "predict") and getattr(loaded, "n_features_in_", None) == len(FEATURE_NAMES):
                    self.model = loaded
                    return self.model
            except Exception as exc:
                logger.warning(
                    "Failed to load model from %s (%s); retraining default model.",
                    self.model_path,
                    exc,
                )

        self.model = self._train_default_model()
        return self.model

    def _calculate_feature_scores(
        self,
        features: Sequence[float] | np.ndarray,
        category: str = "general",
    ) -> dict[str, float]:
        """Map extracted [0, 1] features to individual 0-100 quality scores."""
        arr = np.asarray(features, dtype=np.float32).ravel()
        if arr.size != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(FEATURE_NAMES)} features, received {arr.size}."
            )

        cat = category.strip().lower()
        cat_cfg = _CATEGORY_WEIGHTS.get(cat, _CATEGORY_WEIGHTS["general"])
        sym_tol = cat_cfg["symmetry_tolerance"]

        idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
        is_dynamic = cat in {"fashion", "editorial", "action", "fitness"}

        elbow_low = 0.45 if is_dynamic else 0.62
        elbow_high = 0.94 if is_dynamic else 0.93
        knee_low = 0.68 if is_dynamic else 0.82

        scores: dict[str, float] = {
            "left_elbow_angle": round(_trapezoid_score(float(arr[idx["left_elbow_angle"]]), elbow_low, elbow_high, 0.20, 1.0), 1),
            "right_elbow_angle": round(_trapezoid_score(float(arr[idx["right_elbow_angle"]]), elbow_low, elbow_high, 0.20, 1.0), 1),
            "left_shoulder_angle": round(_trapezoid_score(float(arr[idx["left_shoulder_angle"]]), 0.08, 0.40 if is_dynamic else 0.34, 0.0, 0.85), 1),
            "right_shoulder_angle": round(_trapezoid_score(float(arr[idx["right_shoulder_angle"]]), 0.08, 0.40 if is_dynamic else 0.34, 0.0, 0.85), 1),
            "left_hip_angle": round(_trapezoid_score(float(arr[idx["left_hip_angle"]]), 0.78 if is_dynamic else 0.85, 1.0, 0.45, 1.0), 1),
            "right_hip_angle": round(_trapezoid_score(float(arr[idx["right_hip_angle"]]), 0.78 if is_dynamic else 0.85, 1.0, 0.45, 1.0), 1),
            "left_knee_angle": round(_trapezoid_score(float(arr[idx["left_knee_angle"]]), knee_low, 0.99, 0.45, 1.0), 1),
            "right_knee_angle": round(_trapezoid_score(float(arr[idx["right_knee_angle"]]), knee_low, 0.99, 0.45, 1.0), 1),
            "spine_angle": round(_trapezoid_score(float(arr[idx["spine_angle"]]), 0.88, 1.0, 0.55, 1.0), 1),
            "shoulder_alignment": round(float(arr[idx["shoulder_alignment"]]) * 100.0, 1),
            "hip_alignment": round(float(arr[idx["hip_alignment"]]) * 100.0, 1),
            "spine_alignment": round(float(arr[idx["spine_alignment"]]) * 100.0, 1),
            "spine_curvature": round((1.0 - float(arr[idx["spine_curvature"]])) * 100.0, 1),
            "head_alignment": round(float(arr[idx["head_alignment"]]) * 100.0, 1),
            "arm_symmetry": round(float(np.clip(float(arr[idx["arm_symmetry"]]) * 100.0 + sym_tol, 0.0, 100.0)), 1),
            "leg_symmetry": round(float(np.clip(float(arr[idx["leg_symmetry"]]) * 100.0 + sym_tol * 0.6, 0.0, 100.0)), 1),
            "shoulder_hip_parallelism": round(float(arr[idx["shoulder_hip_parallelism"]]) * 100.0, 1),
            "arm_span_ratio": round(_trapezoid_score(float(arr[idx["arm_span_ratio"]]), 0.25, 0.70, 0.04, 0.98), 1),
            "torso_to_leg_ratio": round(_trapezoid_score(float(arr[idx["torso_to_leg_ratio"]]), 0.33, 0.50, 0.15, 0.72), 1),
            "shoulder_to_hip_ratio": round(_trapezoid_score(float(arr[idx["shoulder_to_hip_ratio"]]), 0.33, 0.58, 0.12, 0.90), 1),
            "stance_width_ratio": round(_trapezoid_score(float(arr[idx["stance_width_ratio"]]), 0.24, 0.56, 0.04, 0.92), 1),
            "average_visibility": round(float(arr[idx["average_visibility"]]) * 100.0, 1),
        }
        return scores

    def _generate_suggestions(
        self,
        feature_scores: dict[str, float],
        landmarks: Any,
        category: str = "general",
    ) -> list[str]:
        """Generate 3 to 5 specific, actionable pose coaching suggestions from weakest features."""
        pts = _parse_landmarks(landmarks)
        alignment = calculate_body_alignment(pts)

        # Compute directional cues from landmark geometry
        l_shoulder = pts[LEFT_SHOULDER]
        r_shoulder = pts[RIGHT_SHOULDER]
        l_hip = pts[LEFT_HIP]
        r_hip = pts[RIGHT_HIP]
        l_ear = pts[LEFT_EAR]
        r_ear = pts[RIGHT_EAR]

        l_elbow_deg = calculate_angle(l_shoulder, pts[LEFT_ELBOW], pts[LEFT_WRIST])
        r_elbow_deg = calculate_angle(r_shoulder, pts[RIGHT_ELBOW], pts[RIGHT_WRIST])
        l_knee_deg = calculate_angle(l_hip, pts[LEFT_KNEE], pts[LEFT_ANKLE])
        r_knee_deg = calculate_angle(r_hip, pts[RIGHT_KNEE], pts[RIGHT_ANKLE])

        candidates: list[tuple[float, str, str]] = []

        # 1. Spine / posture
        spine_score = min(
            feature_scores.get("spine_alignment", 100.0),
            feature_scores.get("spine_curvature", 100.0),
            feature_scores.get("spine_angle", 100.0),
        )
        if spine_score < 82.0:
            msg = (
                f"Lengthen your spine and lift your chest slightly—your torso alignment shows "
                f"a {alignment['spine_vertical_tilt_deg']:.1f}° lean, which compresses your posture on camera."
            )
        else:
            msg = (
                "Keep your core lightly engaged and lengthen through the crown of your head "
                "to preserve clean vertical posture."
            )
        candidates.append((spine_score, "spine", msg))

        # 2. Shoulder alignment
        shoulder_score = feature_scores.get("shoulder_alignment", 100.0)
        higher_side = "left" if l_shoulder["y"] < r_shoulder["y"] else "right"
        if shoulder_score < 85.0:
            msg = (
                f"Drop and relax your {higher_side} shoulder ({alignment['shoulder_tilt_deg']:.1f}° tilt) "
                f"so your shoulder line appears balanced and tension-free."
            )
        else:
            msg = (
                "Roll both shoulders slightly back and down to open your collarbone toward the camera."
            )
        candidates.append((shoulder_score, "shoulders", msg))

        # 3. Head tilt & jawline
        head_score = feature_scores.get("head_alignment", 100.0)
        head_dir = "left" if l_ear["y"] > r_ear["y"] else "right"
        if head_score < 85.0:
            msg = (
                f"Level your head slightly toward your {head_dir} side ({alignment['head_tilt_deg']:.1f}° tilt) "
                f"and extend your chin gently forward for a sharper jawline."
            )
        else:
            msg = (
                "Push your forehead subtly forward and slightly down toward the lens to accentuate jawline definition."
            )
        candidates.append((head_score, "head", msg))

        # 4. Arm & elbow positioning
        elbow_score = min(
            feature_scores.get("left_elbow_angle", 100.0),
            feature_scores.get("right_elbow_angle", 100.0),
        )
        if min(l_elbow_deg, r_elbow_deg) < 85.0:
            tight_side = "left" if l_elbow_deg < r_elbow_deg else "right"
            msg = (
                f"Open up your {tight_side} elbow (currently bent to {min(l_elbow_deg, r_elbow_deg):.0f}°) "
                f"so your arm creates a natural triangular gap instead of looking tucked in."
            )
        elif max(l_elbow_deg, r_elbow_deg) > 170.0:
            stiff_side = "left" if l_elbow_deg > r_elbow_deg else "right"
            msg = (
                f"Add a soft 15–30° bend to your {stiff_side} elbow or rest a hand near your pocket/hip "
                f"to avoid stiff, straight-arm tension."
            )
        else:
            msg = (
                "Keep a gentle bend in your elbows and angle your wrists softly so your arms frame your torso cleanly."
            )
        candidates.append((elbow_score, "elbows", msg))

        # 5. Arm openness / silhouette separation
        arm_span_score = feature_scores.get("arm_span_ratio", 100.0)
        if arm_span_score < 82.0:
            msg = (
                "Create a bit more breathing space between your elbows and waist to sculpt a clearer, "
                "more flattering silhouette."
            )
        else:
            msg = (
                "Maintain subtle separation between your upper arms and torso so your outline reads cleanly."
            )
        candidates.append((arm_span_score, "arm_span", msg))

        # 6. Hip & weight distribution
        hip_score = min(
            feature_scores.get("hip_alignment", 100.0),
            feature_scores.get("shoulder_hip_parallelism", 100.0),
        )
        if hip_score < 82.0:
            msg = (
                f"Balance your hip angle ({alignment['hip_tilt_deg']:.1f}° tilt) or angle your hips 20–30° "
                f"away from the lens for a slimmer, intentional three-quarter stance."
            )
        else:
            msg = (
                "Rotate your hips slightly off-axis from the camera while keeping shoulders angled toward the lens for depth."
            )
        candidates.append((hip_score, "hips", msg))

        # 7. Stance & knee posture (only prioritize if knees/ankles are visible)
        leg_vis = min(
            pts[LEFT_KNEE]["visibility"],
            pts[RIGHT_KNEE]["visibility"],
            pts[LEFT_ANKLE]["visibility"],
            pts[RIGHT_ANKLE]["visibility"],
        )
        if leg_vis >= 0.25:
            stance_score = min(
                feature_scores.get("stance_width_ratio", 100.0),
                feature_scores.get("left_knee_angle", 100.0),
                feature_scores.get("right_knee_angle", 100.0),
            )
            if min(l_knee_deg, r_knee_deg) > 176.0:
                msg = (
                    "Unlock your knees and shift your weight onto your back foot while bending the front knee slightly "
                    "for a dynamic, relaxed contrapposto stance."
                )
            elif feature_scores.get("stance_width_ratio", 100.0) < 78.0:
                msg = (
                    "Adjust your foot spacing to roughly shoulder-width apart to ground your stance and stabilize proportions."
                )
            else:
                msg = (
                    "Keep most of your weight on one leg with the opposite knee relaxed to add natural movement to your stance."
                )
            candidates.append((stance_score, "stance", msg))

        # 8. Symmetry balance (weighted gently for fashion/editorial)
        sym_score = min(
            feature_scores.get("arm_symmetry", 100.0),
            feature_scores.get("leg_symmetry", 100.0),
        )
        if sym_score < 78.0 and category.lower() not in {"fashion", "editorial", "action"}:
            msg = (
                "Even out your left and right arm positioning unless you are deliberately creating an asymmetric editorial shape."
            )
            candidates.append((sym_score, "symmetry", msg))

        # 9. Visibility / framing check
        vis_score = feature_scores.get("average_visibility", 100.0)
        if vis_score < 70.0:
            candidates.append(
                (
                    vis_score,
                    "visibility",
                    "Keep both hands and key joints unobstructed and well-lit within the frame for cleaner composition.",
                )
            )

        # Sort weakest scores first and return 4-5 distinct actionable suggestions (always at least 3)
        candidates.sort(key=lambda item: item[0])
        suggestions: list[str] = []
        seen_topics: set[str] = set()
        for _, topic, text in candidates:
            if topic not in seen_topics:
                seen_topics.add(topic)
                suggestions.append(text)
            if len(suggestions) >= 5:
                break

        return suggestions

    def evaluate(
        self,
        landmarks: Any,
        category: str = "general",
    ) -> dict[str, Any]:
        """Predict pose quality score (0-100), per-feature scores, and suggestions."""
        if self.model is None:
            self.load_model()

        features, feature_names = extract_features(landmarks)
        predicted = float(self.model.predict(features.reshape(1, -1))[0])

        cat = category.strip().lower()
        cat_cfg = _CATEGORY_WEIGHTS.get(cat, _CATEGORY_WEIGHTS["general"])
        calibrated_score = float(np.clip(predicted + cat_cfg["pose_bonus"], 0.0, 100.0))

        feature_scores = self._calculate_feature_scores(features, category=cat)
        suggestions = self._generate_suggestions(
            feature_scores=feature_scores,
            landmarks=landmarks,
            category=cat,
        )

        return {
            "score": round(calibrated_score, 1),
            "category": cat,
            "suggestions": suggestions,
            "feature_scores": feature_scores,
            "alignment": calculate_body_alignment(landmarks),
            "symmetry": calculate_symmetry_score(landmarks),
            "feature_names": feature_names,
        }
