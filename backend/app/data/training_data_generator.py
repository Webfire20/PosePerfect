"""Synthetic pose training data generator and anatomical feature extractor for PosePerfect AI."""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

# Ensure `app.*` imports resolve whether invoked from repo root, `backend/`, or directly.
_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

DEFAULT_REFERENCE_POSES_PATH = Path(__file__).resolve().parent / "reference_poses.json"

# MediaPipe Pose landmark indices (33 landmarks)
NOSE = 0
LEFT_EYE_INNER = 1
LEFT_EYE = 2
LEFT_EYE_OUTER = 3
RIGHT_EYE_INNER = 4
RIGHT_EYE = 5
RIGHT_EYE_OUTER = 6
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

KEY_JOINT_INDICES = (
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)

# Primary 2D alignment landmarks evaluated by app.models.feature_extractor
_ALIGNMENT_JOINT_INDICES = (
    NOSE,
    LEFT_EYE,
    RIGHT_EYE,
    LEFT_EAR,
    RIGHT_EAR,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)


def keypoints_to_array(keypoints: Any) -> np.ndarray:
    """Convert 33 MediaPipe keypoints (dicts, objects, or ndarray) into shape (33, 3)."""
    if isinstance(keypoints, np.ndarray):
        arr = np.asarray(keypoints, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 33 or arr.shape[1] < 3:
            raise ValueError(f"Expected keypoints array of shape (33, >=3), got {arr.shape}")
        return arr[:, :3].copy()

    if not isinstance(keypoints, Sequence) or len(keypoints) != 33:
        length = len(keypoints) if isinstance(keypoints, Sequence) else type(keypoints).__name__
        raise ValueError(f"Expected 33 keypoints, got {length}")

    arr = np.zeros((33, 3), dtype=np.float64)
    for idx, kp in enumerate(keypoints):
        if isinstance(kp, dict):
            arr[idx, 0] = float(kp["x"])
            arr[idx, 1] = float(kp["y"])
            arr[idx, 2] = float(kp.get("z", 0.5))
        elif isinstance(kp, (list, tuple, np.ndarray)):
            arr[idx, 0] = float(kp[0])
            arr[idx, 1] = float(kp[1])
            arr[idx, 2] = float(kp[2]) if len(kp) > 2 else 0.5
        else:
            arr[idx, 0] = float(getattr(kp, "x"))
            arr[idx, 1] = float(getattr(kp, "y"))
            arr[idx, 2] = float(getattr(kp, "z", 0.5))
    return arr


def array_to_keypoints(
    arr: np.ndarray,
    visibility: float | Sequence[float] = 1.0,
) -> list[dict[str, float]]:
    """Convert shape (33, 3) array into MediaPipe-compatible landmark dict list."""
    pts = np.clip(np.asarray(arr, dtype=np.float64), 0.0, 1.0)
    if isinstance(visibility, (int, float)):
        vis_vals = [float(np.clip(visibility, 0.0, 1.0))] * 33
    else:
        vis_vals = [float(np.clip(v, 0.0, 1.0)) for v in visibility]
        if len(vis_vals) != 33:
            raise ValueError(f"Expected 33 visibility values, got {len(vis_vals)}")

    return [
        {
            "x": float(pts[i, 0]),
            "y": float(pts[i, 1]),
            "z": float(pts[i, 2]),
            "visibility": vis_vals[i],
        }
        for i in range(33)
    ]


def _safe_norm(vec: np.ndarray, eps: float = 1e-6) -> float:
    return max(float(np.linalg.norm(vec)), eps)


def _joint_angle_norm(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute angle ABC in [0, 1] (radians divided by pi)."""
    ba = a - b
    bc = c - b
    denom = _safe_norm(ba) * _safe_norm(bc)
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(math.acos(cos_val) / math.pi)


def _angle_from_vertical(vec: np.ndarray) -> float:
    """Compute angle of vector relative to upward vertical (0, -1, ...), normalized to [0, 1]."""
    up = np.zeros_like(vec, dtype=np.float64)
    up[1] = -1.0
    cos_val = float(np.clip(np.dot(vec, up) / _safe_norm(vec), -1.0, 1.0))
    return float(math.acos(cos_val) / math.pi)


def _length_symmetry(len_a: float, len_b: float) -> float:
    """Return symmetric ratio min(a, b) / max(a, b) in [0, 1]."""
    hi = max(len_a, len_b, 1e-6)
    lo = min(len_a, len_b)
    return float(np.clip(lo / hi, 0.0, 1.0))


class PoseFeatureExtractor:
    """Fallback 77-feature geometric/anatomical extractor if external module is unavailable."""

    FEATURE_NAMES: tuple[str, ...] = (
        # Joint angles (12)
        "left_elbow_angle",
        "right_elbow_angle",
        "left_shoulder_angle",
        "right_shoulder_angle",
        "left_hip_angle",
        "right_hip_angle",
        "left_knee_angle",
        "right_knee_angle",
        "left_ankle_angle",
        "right_ankle_angle",
        "spine_tilt_angle",
        "neck_tilt_angle",
        # Alignment & symmetry (14)
        "shoulder_level_diff",
        "hip_level_diff",
        "eye_level_diff",
        "ear_level_diff",
        "knee_level_diff",
        "ankle_level_diff",
        "head_shoulder_x_offset",
        "spine_x_offset",
        "com_ankle_x_offset",
        "upper_arm_symmetry",
        "forearm_symmetry",
        "thigh_symmetry",
        "shin_symmetry",
        "elbow_angle_symmetry",
        # Proportions & spatial cues (12)
        "shoulder_to_torso_ratio",
        "hip_to_torso_ratio",
        "shoulder_to_hip_ratio",
        "stance_width_ratio",
        "knee_width_ratio",
        "left_arm_openness",
        "right_arm_openness",
        "left_wrist_rel_y",
        "right_wrist_rel_y",
        "bbox_aspect_ratio",
        "shoulder_depth_diff",
        "hip_depth_diff",
        # Normalized key joint coordinates: 13 * 3 = 39 -> total 77
        *(
            f"kp_{idx}_{axis}"
            for idx in KEY_JOINT_INDICES
            for axis in ("x", "y", "z")
        ),
    )

    def extract_features(self, keypoints: Any) -> np.ndarray:
        """Extract a 1D float64 feature vector from 33 MediaPipe keypoints."""
        pts = keypoints_to_array(keypoints)

        hip_mid = 0.5 * (pts[LEFT_HIP] + pts[RIGHT_HIP])
        shoulder_mid = 0.5 * (pts[LEFT_SHOULDER] + pts[RIGHT_SHOULDER])
        ankle_mid = 0.5 * (pts[LEFT_ANKLE] + pts[RIGHT_ANKLE])

        torso_len = max(_safe_norm(shoulder_mid - hip_mid), 0.05)
        shoulder_width = max(_safe_norm(pts[LEFT_SHOULDER] - pts[RIGHT_SHOULDER]), 0.04)
        hip_width = max(_safe_norm(pts[LEFT_HIP] - pts[RIGHT_HIP]), 0.03)

        # 1. Joint angles (12)
        l_elbow_ang = _joint_angle_norm(pts[LEFT_SHOULDER], pts[LEFT_ELBOW], pts[LEFT_WRIST])
        r_elbow_ang = _joint_angle_norm(pts[RIGHT_SHOULDER], pts[RIGHT_ELBOW], pts[RIGHT_WRIST])
        l_shoulder_ang = _joint_angle_norm(pts[LEFT_HIP], pts[LEFT_SHOULDER], pts[LEFT_ELBOW])
        r_shoulder_ang = _joint_angle_norm(pts[RIGHT_HIP], pts[RIGHT_SHOULDER], pts[RIGHT_ELBOW])
        l_hip_ang = _joint_angle_norm(pts[LEFT_SHOULDER], pts[LEFT_HIP], pts[LEFT_KNEE])
        r_hip_ang = _joint_angle_norm(pts[RIGHT_SHOULDER], pts[RIGHT_HIP], pts[RIGHT_KNEE])
        l_knee_ang = _joint_angle_norm(pts[LEFT_HIP], pts[LEFT_KNEE], pts[LEFT_ANKLE])
        r_knee_ang = _joint_angle_norm(pts[RIGHT_HIP], pts[RIGHT_KNEE], pts[RIGHT_ANKLE])
        l_ankle_ang = _joint_angle_norm(pts[LEFT_KNEE], pts[LEFT_ANKLE], pts[LEFT_FOOT_INDEX])
        r_ankle_ang = _joint_angle_norm(pts[RIGHT_KNEE], pts[RIGHT_ANKLE], pts[RIGHT_FOOT_INDEX])
        spine_tilt_ang = _angle_from_vertical(shoulder_mid - hip_mid)
        neck_tilt_ang = _angle_from_vertical(pts[NOSE] - shoulder_mid)

        # 2. Alignment & symmetry (14)
        shoulder_level_diff = abs(pts[LEFT_SHOULDER, 1] - pts[RIGHT_SHOULDER, 1]) / torso_len
        hip_level_diff = abs(pts[LEFT_HIP, 1] - pts[RIGHT_HIP, 1]) / torso_len
        eye_level_diff = abs(pts[LEFT_EYE, 1] - pts[RIGHT_EYE, 1]) / torso_len
        ear_level_diff = abs(pts[LEFT_EAR, 1] - pts[RIGHT_EAR, 1]) / torso_len
        knee_level_diff = abs(pts[LEFT_KNEE, 1] - pts[RIGHT_KNEE, 1]) / torso_len
        ankle_level_diff = abs(pts[LEFT_ANKLE, 1] - pts[RIGHT_ANKLE, 1]) / torso_len

        head_shoulder_x_offset = abs(pts[NOSE, 0] - shoulder_mid[0]) / shoulder_width
        spine_x_offset = abs(shoulder_mid[0] - hip_mid[0]) / torso_len
        com_ankle_x_offset = abs(hip_mid[0] - ankle_mid[0]) / torso_len

        l_upper_arm = _safe_norm(pts[LEFT_ELBOW] - pts[LEFT_SHOULDER])
        r_upper_arm = _safe_norm(pts[RIGHT_ELBOW] - pts[RIGHT_SHOULDER])
        l_forearm = _safe_norm(pts[LEFT_WRIST] - pts[LEFT_ELBOW])
        r_forearm = _safe_norm(pts[RIGHT_WRIST] - pts[RIGHT_ELBOW])
        l_thigh = _safe_norm(pts[LEFT_KNEE] - pts[LEFT_HIP])
        r_thigh = _safe_norm(pts[RIGHT_KNEE] - pts[RIGHT_HIP])
        l_shin = _safe_norm(pts[LEFT_ANKLE] - pts[LEFT_KNEE])
        r_shin = _safe_norm(pts[RIGHT_ANKLE] - pts[RIGHT_KNEE])

        upper_arm_sym = _length_symmetry(l_upper_arm, r_upper_arm)
        forearm_sym = _length_symmetry(l_forearm, r_forearm)
        thigh_sym = _length_symmetry(l_thigh, r_thigh)
        shin_sym = _length_symmetry(l_shin, r_shin)
        elbow_ang_sym = 1.0 - abs(l_elbow_ang - r_elbow_ang)

        # 3. Proportions & spatial cues (12)
        shoulder_to_torso = shoulder_width / torso_len
        hip_to_torso = hip_width / torso_len
        shoulder_to_hip = shoulder_width / hip_width
        stance_width = _safe_norm(pts[LEFT_ANKLE] - pts[RIGHT_ANKLE]) / shoulder_width
        knee_width = _safe_norm(pts[LEFT_KNEE] - pts[RIGHT_KNEE]) / shoulder_width
        l_arm_openness = _safe_norm(pts[LEFT_WRIST] - hip_mid) / torso_len
        r_arm_openness = _safe_norm(pts[RIGHT_WRIST] - hip_mid) / torso_len
        l_wrist_rel_y = (pts[LEFT_WRIST, 1] - hip_mid[1]) / torso_len
        r_wrist_rel_y = (pts[RIGHT_WRIST, 1] - hip_mid[1]) / torso_len

        bbox_w = max(float(np.max(pts[:, 0]) - np.min(pts[:, 0])), 1e-4)
        bbox_h = max(float(np.max(pts[:, 1]) - np.min(pts[:, 1])), 1e-4)
        bbox_aspect = bbox_w / bbox_h

        shoulder_depth_diff = (pts[LEFT_SHOULDER, 2] - pts[RIGHT_SHOULDER, 2]) / shoulder_width
        hip_depth_diff = (pts[LEFT_HIP, 2] - pts[RIGHT_HIP, 2]) / hip_width

        # 4. Normalized key joint coordinates (13 * 3 = 39)
        norm_pts = ((pts[list(KEY_JOINT_INDICES)] - hip_mid) / torso_len).reshape(-1)

        geom_features = np.array(
            [
                l_elbow_ang,
                r_elbow_ang,
                l_shoulder_ang,
                r_shoulder_ang,
                l_hip_ang,
                r_hip_ang,
                l_knee_ang,
                r_knee_ang,
                l_ankle_ang,
                r_ankle_ang,
                spine_tilt_ang,
                neck_tilt_ang,
                shoulder_level_diff,
                hip_level_diff,
                eye_level_diff,
                ear_level_diff,
                knee_level_diff,
                ankle_level_diff,
                head_shoulder_x_offset,
                spine_x_offset,
                com_ankle_x_offset,
                upper_arm_sym,
                forearm_sym,
                thigh_sym,
                shin_sym,
                elbow_ang_sym,
                shoulder_to_torso,
                hip_to_torso,
                shoulder_to_hip,
                stance_width,
                knee_width,
                l_arm_openness,
                r_arm_openness,
                l_wrist_rel_y,
                r_wrist_rel_y,
                bbox_aspect,
                shoulder_depth_diff,
                hip_depth_diff,
            ],
            dtype=np.float64,
        )
        features = np.concatenate([geom_features, norm_pts])
        return np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)

    def __call__(self, keypoints: Any) -> np.ndarray:
        return self.extract_features(keypoints)


default_feature_extractor = PoseFeatureExtractor()


def extract_features(keypoints: Any) -> np.ndarray:
    """Module-level convenience function matching standard feature_extractor API."""
    return default_feature_extractor.extract_features(keypoints)


def _coerce_feature_vector(output: Any) -> np.ndarray:
    """Normalize extractor outputs (array, dict, or `(values, names)` tuple) to 1D float64."""
    if isinstance(output, dict):
        if "features" in output:
            output = output["features"]
        elif "values" in output:
            output = output["values"]
        else:
            output = list(output.values())
    elif isinstance(output, (tuple, list)) and len(output) == 2:
        first, second = output
        # Handle `(feature_values, feature_names)` return tuple from `app.models.feature_extractor`
        if (
            isinstance(first, (np.ndarray, Sequence))
            and not isinstance(first, (str, bytes))
            and isinstance(second, (list, tuple))
            and (len(second) == 0 or isinstance(second[0], str))
        ):
            output = first
    return np.asarray(output, dtype=np.float64).ravel()


def _adapt_extractor(candidate: Any) -> Callable[[Any], np.ndarray]:
    """Wrap a function, module, or class instance into a callable returning a 1D ndarray."""
    if hasattr(candidate, "extract_features") and callable(candidate.extract_features):
        return lambda kp: _coerce_feature_vector(candidate.extract_features(kp))
    if hasattr(candidate, "extract") and callable(candidate.extract):
        return lambda kp: _coerce_feature_vector(candidate.extract(kp))
    if hasattr(candidate, "FeatureExtractor"):
        inst = candidate.FeatureExtractor()
        return _adapt_extractor(inst)
    if hasattr(candidate, "PoseFeatureExtractor"):
        inst = candidate.PoseFeatureExtractor()
        return _adapt_extractor(inst)
    if callable(candidate):
        return lambda kp: _coerce_feature_vector(candidate(kp))
    raise TypeError(f"Unsupported feature_extractor object: {type(candidate)!r}")


def resolve_feature_extractor(feature_extractor: Any = None) -> Callable[[Any], np.ndarray]:
    """Resolve explicit, project-level (`app.models.feature_extractor`), or built-in extractor."""
    if feature_extractor is not None:
        return _adapt_extractor(feature_extractor)

    candidate_modules = (
        "app.models.feature_extractor",
        "backend.app.models.feature_extractor",
        "app.services.feature_extractor",
        "app.ml.feature_extractor",
        "app.core.feature_extractor",
        "app.utils.feature_extractor",
        "backend.app.services.feature_extractor",
        "backend.app.ml.feature_extractor",
        "backend.app.core.feature_extractor",
        "backend.app.utils.feature_extractor",
    )
    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr in ("extract_features", "feature_extractor", "FeatureExtractor", "PoseFeatureExtractor"):
            if hasattr(mod, attr):
                return _adapt_extractor(getattr(mod, attr))

    return default_feature_extractor.extract_features


def load_reference_poses(data_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load reference poses JSON from default or provided path."""
    path = Path(data_path) if data_path is not None else DEFAULT_REFERENCE_POSES_PATH
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and "poses" in payload:
        poses = payload["poses"]
    elif isinstance(payload, list):
        poses = payload
    else:
        raise ValueError(f"Unexpected reference_poses JSON format in {path}")

    if not poses:
        raise ValueError(f"Reference poses dataset at {path} is empty")
    return poses


def _coerce_reference_poses(reference_poses: Any) -> list[dict[str, Any]]:
    if isinstance(reference_poses, (str, Path)):
        return load_reference_poses(reference_poses)
    if isinstance(reference_poses, dict) and "poses" in reference_poses:
        return list(reference_poses["poses"])
    if isinstance(reference_poses, Iterable):
        poses = list(reference_poses)
        if not poses:
            raise ValueError("reference_poses cannot be empty")
        return poses
    raise TypeError(f"Unsupported reference_poses type: {type(reference_poses)!r}")


def compute_category_quality_modifier(
    pts: np.ndarray,
    category: str,
    ref_pts: np.ndarray | None = None,
) -> float:
    """Compute a domain-specific quality score modifier in [-10.0, +8.0] based on pose category."""
    pts2d = pts[:, :2]
    hip_mid = 0.5 * (pts2d[LEFT_HIP] + pts2d[RIGHT_HIP])
    shoulder_mid = 0.5 * (pts2d[LEFT_SHOULDER] + pts2d[RIGHT_SHOULDER])
    ankle_mid = 0.5 * (pts2d[LEFT_ANKLE] + pts2d[RIGHT_ANKLE])
    torso_len = max(_safe_norm(shoulder_mid - hip_mid), 0.05)

    shoulder_tilt = abs(pts2d[LEFT_SHOULDER, 1] - pts2d[RIGHT_SHOULDER, 1]) / torso_len
    hip_tilt = abs(pts2d[LEFT_HIP, 1] - pts2d[RIGHT_HIP, 1]) / torso_len
    eye_tilt = abs(pts2d[LEFT_EYE, 1] - pts2d[RIGHT_EYE, 1]) / torso_len
    spine_lean = abs(shoulder_mid[0] - hip_mid[0]) / torso_len
    head_drop = max(0.0, (pts2d[NOSE, 1] - shoulder_mid[1]) / torso_len + 0.45)  # slouch penalty
    com_offset = abs(hip_mid[0] - ankle_mid[0]) / torso_len

    # 2D bilateral limb symmetry (aligned with 2D feature_extractor)
    arm_sym = _length_symmetry(
        _safe_norm(pts2d[LEFT_ELBOW] - pts2d[LEFT_SHOULDER]),
        _safe_norm(pts2d[RIGHT_ELBOW] - pts2d[RIGHT_SHOULDER]),
    )
    leg_sym = _length_symmetry(
        _safe_norm(pts2d[LEFT_KNEE] - pts2d[LEFT_HIP]),
        _safe_norm(pts2d[RIGHT_KNEE] - pts2d[RIGHT_HIP]),
    )
    bilateral_sym = 0.5 * (arm_sym + leg_sym)

    # Compare counter-balance when hip_tilt exists (used in fashion/contrapposto)
    shoulder_signed_tilt = (pts2d[LEFT_SHOULDER, 1] - pts2d[RIGHT_SHOULDER, 1]) / torso_len
    hip_signed_tilt = (pts2d[LEFT_HIP, 1] - pts2d[RIGHT_HIP, 1]) / torso_len
    counter_balanced = (shoulder_signed_tilt * hip_signed_tilt) <= 0.0

    cat = (category or "").lower().strip()
    if cat == "portrait":
        # Portraits prioritize level eyes, clean neck extension, relaxed even shoulders
        modifier = 5.0 * bilateral_sym - 22.0 * eye_tilt - 14.0 * shoulder_tilt - 18.0 * head_drop
    elif cat == "professional":
        # Professional poses prioritize upright spine, level shoulders, centered alignment
        modifier = (
            4.5 * bilateral_sym
            - 20.0 * spine_lean
            - 18.0 * shoulder_tilt
            - 12.0 * hip_tilt
            - 12.0 * com_offset
        )
    elif cat == "fashion":
        # Fashion rewards intentional S-curve counterbalance & poise, penalizes slouch
        balance_bonus = 3.5 if counter_balanced else -4.0
        modifier = 4.0 * bilateral_sym + balance_bonus - 14.0 * head_drop - 10.0 * com_offset
    elif cat == "casual":
        # Casual allows natural weight shifts; penalizes severe slouching or broken proportions
        modifier = 5.5 * bilateral_sym - 14.0 * head_drop - 10.0 * max(0.0, spine_lean - 0.12)
    elif cat == "full_body":
        # Full body prioritizes grounded balance over ankles, leg symmetry, and overall posture
        modifier = (
            5.0 * leg_sym
            + 3.0 * arm_sym
            - 18.0 * com_offset
            - 14.0 * spine_lean
            - 10.0 * head_drop
        )
    else:
        modifier = 4.0 * bilateral_sym - 12.0 * spine_lean - 12.0 * shoulder_tilt

    if ref_pts is not None:
        # Alignment fidelity bonus relative to reference pose in 2D
        ref_disp = float(np.mean(np.linalg.norm(pts2d - ref_pts[:, :2], axis=1)))
        modifier += max(-3.0, 2.5 - 35.0 * ref_disp)

    return float(np.clip(modifier, -10.0, 8.0))


def _apply_structured_perturbation(
    base_pts: np.ndarray,
    tier: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Perturb reference keypoints for 'good', 'medium', or 'poor' tier and return (pts, severity)."""
    pts = base_pts.copy()

    # Global translation/scale jitter so models learn geometry rather than canvas coordinates
    hip_mid = 0.5 * (pts[LEFT_HIP] + pts[RIGHT_HIP])
    scale_jitter = float(rng.uniform(0.95, 1.04))
    shift_xy = rng.uniform(-0.018, 0.018, size=2)
    pts[:, :2] = hip_mid[:2] + (pts[:, :2] - hip_mid[:2]) * scale_jitter + shift_xy

    if tier == "good":
        sigma = float(rng.uniform(0.0005, 0.010))
        noise = rng.normal(0.0, sigma, size=pts.shape)
        noise[:, 2] *= 0.5
        pts += noise
        severity = float(np.clip(sigma / 0.011, 0.0, 1.0))

    elif tier == "medium":
        sigma = float(rng.uniform(0.014, 0.032))
        noise = rng.normal(0.0, sigma, size=pts.shape)
        noise[:, 2] *= 0.5
        pts += noise

        # Slight structured misalignments clearly reflected in alignment/symmetry/angles
        defect_type = int(rng.integers(0, 4))
        mag = float(rng.uniform(0.018, 0.042))
        if defect_type in (0, 3):  # Uneven shoulders & slight hip tilt
            side = LEFT_SHOULDER if rng.random() < 0.5 else RIGHT_SHOULDER
            pts[side, 1] -= mag
            pts[LEFT_EAR if side == LEFT_SHOULDER else RIGHT_EAR, 1] -= mag * 0.35
        if defect_type in (1, 3):  # Forward/down head slouch + eye tilt
            pts[:11, 1] += mag * 0.9
            pts[:11, 0] += (1.0 if rng.random() < 0.5 else -1.0) * mag * 0.4
            pts[:11, 2] -= mag * 0.6
        if defect_type == 2:  # Moderate torso lean & asymmetric arm/knee drift
            lean_sign = 1.0 if rng.random() < 0.5 else -1.0
            pts[:17, 0] += lean_sign * mag * 0.85
            pts[LEFT_ELBOW:RIGHT_THUMB + 1, :2] += rng.normal(0.0, mag * 0.55, size=(10, 2))
            pts[LEFT_KNEE, 0] += lean_sign * mag * 0.45

        severity = float(np.clip(0.5 * (sigma / 0.032) + 0.5 * (mag / 0.042), 0.0, 1.0))

    elif tier == "poor":
        sigma = float(rng.uniform(0.040, 0.085))
        noise = rng.normal(0.0, sigma, size=pts.shape)
        noise[:, 2] *= 0.5
        pts += noise

        # Strong asymmetric distortions, bad alignment, broken symmetry across core body joints
        mag = float(rng.uniform(0.050, 0.115))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        pts[LEFT_SHOULDER, 1] -= sign * mag * 0.90
        pts[RIGHT_SHOULDER, 1] += sign * mag * 0.70
        pts[LEFT_HIP, 1] += sign * mag * 0.65
        pts[RIGHT_HIP, 1] -= sign * mag * 0.55

        # Severe slouch / tilted head
        pts[:11, 1] += mag * 0.95
        pts[:11, 0] += sign * mag * 0.70
        pts[LEFT_EYE, 1] -= sign * mag * 0.25
        pts[RIGHT_EYE, 1] += sign * mag * 0.25
        pts[LEFT_EAR, 1] -= sign * mag * 0.30
        pts[RIGHT_EAR, 1] += sign * mag * 0.30

        # Asymmetric limb collapse/stretch
        asym_side = (
            (LEFT_ELBOW, LEFT_WRIST, LEFT_KNEE, LEFT_ANKLE)
            if sign > 0
            else (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_KNEE, RIGHT_ANKLE)
        )
        for j in asym_side:
            pts[j, :2] += rng.normal(0.0, mag * 0.85, size=2)

        severity = float(np.clip(0.5 * (sigma / 0.085) + 0.5 * (mag / 0.115), 0.0, 1.0))
    else:
        raise ValueError(f"Unknown quality tier: {tier!r}")

    pts = np.clip(pts, 0.0, 1.0)
    return pts, severity


def _geometric_distortion_metrics(pts: np.ndarray, ref_pts: np.ndarray) -> tuple[float, float]:
    """Measure 2D hip-centered, torso-normalized skeletal deviation and structural alignment loss."""
    idx = list(_ALIGNMENT_JOINT_INDICES)
    p2 = pts[:, :2]
    r2 = ref_pts[:, :2]

    p_hip = 0.5 * (p2[LEFT_HIP] + p2[RIGHT_HIP])
    r_hip = 0.5 * (r2[LEFT_HIP] + r2[RIGHT_HIP])
    p_sh = 0.5 * (p2[LEFT_SHOULDER] + p2[RIGHT_SHOULDER])
    r_sh = 0.5 * (r2[LEFT_SHOULDER] + r2[RIGHT_SHOULDER])

    p_torso = max(_safe_norm(p_sh - p_hip), 0.05)
    r_torso = max(_safe_norm(r_sh - r_hip), 0.05)

    aligned_p = (p2[idx] - p_hip) / p_torso
    aligned_r = (r2[idx] - r_hip) / r_torso
    mean_joint_err = float(np.mean(np.linalg.norm(aligned_p - aligned_r, axis=1)))

    # Additional 2D alignment deltas directly captured by feature_extractor
    sh_tilt_delta = abs(
        abs(p2[LEFT_SHOULDER, 1] - p2[RIGHT_SHOULDER, 1]) / p_torso
        - abs(r2[LEFT_SHOULDER, 1] - r2[RIGHT_SHOULDER, 1]) / r_torso
    )
    hip_tilt_delta = abs(
        abs(p2[LEFT_HIP, 1] - p2[RIGHT_HIP, 1]) / p_torso
        - abs(r2[LEFT_HIP, 1] - r2[RIGHT_HIP, 1]) / r_torso
    )
    spine_lean_delta = abs(
        abs(p_sh[0] - p_hip[0]) / p_torso - abs(r_sh[0] - r_hip[0]) / r_torso
    )
    alignment_delta = float(min(1.0, (sh_tilt_delta + hip_tilt_delta + spine_lean_delta) / 0.55))
    return mean_joint_err, alignment_delta


def _score_from_tier_and_pose(
    pts: np.ndarray,
    ref_pts: np.ndarray,
    category: str,
    tier: str,
    severity: float,
    rng: np.random.Generator,
) -> float:
    """Compute realistic quality score inside tier range incorporating category-specific modifiers."""
    mean_joint_err, alignment_delta = _geometric_distortion_metrics(pts, ref_pts)
    cat_mod = compute_category_quality_modifier(pts, category, ref_pts=ref_pts)
    jitter = float(rng.normal(0.0, 0.9))

    if tier == "good":
        # Range [70, 100]
        err_term = float(np.clip(0.45 * severity + 0.35 * min(mean_joint_err / 0.22, 1.0) + 0.20 * alignment_delta, 0.0, 1.0))
        base = 98.5 - 24.0 * err_term
        score = base + 0.35 * cat_mod + jitter
        return float(np.clip(score, 70.0, 100.0))

    if tier == "medium":
        # Range [40, 70)
        err_term = float(np.clip(0.40 * severity + 0.35 * min(mean_joint_err / 0.48, 1.0) + 0.25 * alignment_delta, 0.0, 1.0))
        base = 67.5 - 24.0 * err_term
        score = base + 0.45 * cat_mod + jitter
        return float(np.clip(score, 40.0, 69.95))

    # Poor: Range [0, 40)
    err_term = float(np.clip(0.35 * severity + 0.40 * min(mean_joint_err / 0.95, 1.0) + 0.25 * alignment_delta, 0.0, 1.0))
    base = 36.5 - 32.0 * err_term
    score = base + 0.50 * cat_mod + jitter
    return float(np.clip(score, 0.0, 39.95))


def generate_training_data(
    reference_poses: Any,
    n_samples: int = 2000,
    feature_extractor: Any = None,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic pose quality dataset (X, y) from reference poses.

    Args:
        reference_poses: List of reference pose dicts, {"poses": [...]}, or JSON path.
        n_samples: Total number of synthetic pose samples to generate.
        feature_extractor: Optional external feature extractor callable or object.
        random_state: Seed for reproducible dataset generation.

    Returns:
        Tuple (X, y) where X has shape (n_samples, n_features) and y has shape (n_samples,)
        containing quality scores in [0, 100].
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")

    poses = _coerce_reference_poses(reference_poses)
    extract_fn = resolve_feature_extractor(feature_extractor)
    rng = np.random.default_rng(random_state)

    tiers = ("good", "medium", "poor")
    tier_weights = (0.34, 0.33, 0.33)

    features_list: list[np.ndarray] = []
    scores_list: list[float] = []

    n_poses = len(poses)
    for sample_idx in range(n_samples):
        pose = poses[sample_idx % n_poses]
        ref_pts = keypoints_to_array(pose["keypoints"])
        category = str(pose.get("category", "casual"))

        if sample_idx < n_poses:
            # Clean baseline sample for every reference pose
            perturbed_pts = ref_pts.copy()
            score = float(
                np.clip(
                    97.5 + 0.25 * compute_category_quality_modifier(perturbed_pts, category, ref_pts),
                    92.0,
                    100.0,
                )
            )
            vis = 1.0
        else:
            tier = str(rng.choice(tiers, p=tier_weights))
            perturbed_pts, severity = _apply_structured_perturbation(ref_pts, tier, rng)
            score = _score_from_tier_and_pose(perturbed_pts, ref_pts, category, tier, severity, rng)
            # Mild tier-independent visibility variance so scaler std > 0 without leaking tier labels
            vis = float(rng.uniform(0.84, 1.0))

        kp_dicts = array_to_keypoints(perturbed_pts, visibility=vis)
        feat_vec = _coerce_feature_vector(extract_fn(kp_dicts))
        features_list.append(feat_vec)
        scores_list.append(score)

    X = np.vstack(features_list)
    y = np.asarray(scores_list, dtype=np.float64)

    perm = rng.permutation(len(y))
    return X[perm], y[perm]


if __name__ == "__main__":
    poses = load_reference_poses()
    X_sample, y_sample = generate_training_data(poses, n_samples=300)
    print(
        f"Generated synthetic pose dataset: X={X_sample.shape}, y={y_sample.shape}, "
        f"score range=[{y_sample.min():.2f}, {y_sample.max():.2f}], mean={y_sample.mean():.2f}"
    )
