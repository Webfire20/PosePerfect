"""Biomechanical and compositional pose feature extraction from MediaPipe landmarks."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple, Union

import numpy as np

PointLike = Union[
    Mapping[str, Any],
    Sequence[float],
    np.ndarray,
    Any,
]

# MediaPipe 33-landmark indices
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

FEATURE_NAMES: list[str] = [
    "left_elbow_angle",
    "right_elbow_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "left_hip_angle",
    "right_hip_angle",
    "left_knee_angle",
    "right_knee_angle",
    "spine_angle",
    "shoulder_alignment",
    "hip_alignment",
    "spine_alignment",
    "spine_curvature",
    "head_alignment",
    "arm_symmetry",
    "leg_symmetry",
    "shoulder_hip_parallelism",
    "arm_span_ratio",
    "torso_to_leg_ratio",
    "shoulder_to_hip_ratio",
    "stance_width_ratio",
    "average_visibility",
]

_KEY_BODY_INDICES: tuple[int, ...] = (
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


def _to_xy(point: PointLike) -> np.ndarray:
    """Convert a landmark dict, sequence, array, or object into a 2D numpy vector."""
    if isinstance(point, Mapping):
        return np.array([float(point["x"]), float(point["y"])], dtype=np.float64)
    if isinstance(point, np.ndarray):
        flat = point.astype(np.float64).ravel()
        if flat.size < 2:
            raise ValueError("Point array must contain at least 2 coordinates.")
        return flat[:2]
    if isinstance(point, (list, tuple)):
        if len(point) < 2:
            raise ValueError("Point sequence must contain at least 2 coordinates.")
        return np.array([float(point[0]), float(point[1])], dtype=np.float64)
    if hasattr(point, "x") and hasattr(point, "y"):
        return np.array([float(point.x), float(point.y)], dtype=np.float64)
    raise TypeError(f"Unsupported point type: {type(point).__name__}")


def _parse_landmarks(landmarks: Any) -> list[dict[str, float]]:
    """Normalize diverse landmark container formats into a list of dicts."""
    if isinstance(landmarks, Mapping) and "landmarks" in landmarks:
        landmarks = landmarks["landmarks"]

    if isinstance(landmarks, np.ndarray):
        arr = landmarks.astype(np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Invalid landmark array shape: {arr.shape}")
        parsed: list[dict[str, float]] = []
        for row in arr:
            parsed.append(
                {
                    "x": float(row[0]),
                    "y": float(row[1]),
                    "z": float(row[2]) if arr.shape[1] > 2 else 0.0,
                    "visibility": float(row[3]) if arr.shape[1] > 3 else 1.0,
                }
            )
        return parsed

    if isinstance(landmarks, Sequence) and not isinstance(landmarks, (str, bytes)):
        parsed = []
        for item in landmarks:
            if isinstance(item, Mapping):
                parsed.append(
                    {
                        "x": float(item["x"]),
                        "y": float(item["y"]),
                        "z": float(item.get("z", 0.0)),
                        "visibility": float(item.get("visibility", 1.0)),
                    }
                )
            elif isinstance(item, (Sequence, np.ndarray)):
                arr = np.asarray(item, dtype=np.float64).ravel()
                parsed.append(
                    {
                        "x": float(arr[0]),
                        "y": float(arr[1]),
                        "z": float(arr[2]) if arr.size > 2 else 0.0,
                        "visibility": float(arr[3]) if arr.size > 3 else 1.0,
                    }
                )
            elif hasattr(item, "x") and hasattr(item, "y"):
                parsed.append(
                    {
                        "x": float(item.x),
                        "y": float(item.y),
                        "z": float(getattr(item, "z", 0.0)),
                        "visibility": float(getattr(item, "visibility", 1.0)),
                    }
                )
            else:
                raise TypeError(f"Unsupported landmark element type: {type(item).__name__}")
        if len(parsed) < 29:
            raise ValueError(
                f"Expected at least 29 pose landmarks (standard MediaPipe has 33), got {len(parsed)}."
            )
        return parsed

    raise TypeError(f"Unsupported landmarks container: {type(landmarks).__name__}")


def _midpoint(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    """Compute the midpoint between two landmarks."""
    return {
        "x": 0.5 * (a["x"] + b["x"]),
        "y": 0.5 * (a["y"] + b["y"]),
        "z": 0.5 * (a.get("z", 0.0) + b.get("z", 0.0)),
        "visibility": min(a.get("visibility", 1.0), b.get("visibility", 1.0)),
    }


def _line_tilt_degrees(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Return absolute horizontal tilt angle in degrees [0, 90] between two points."""
    dx = abs(a["x"] - b["x"])
    dy = abs(a["y"] - b["y"])
    if dx < 1e-8 and dy < 1e-8:
        return 0.0
    return float(np.degrees(np.arctan2(dy, max(dx, 1e-8))))


def _signed_line_slope_degrees(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Return signed slope in degrees [-90, 90] from point a to point b."""
    dx = b["x"] - a["x"]
    dy = b["y"] - a["y"]
    if abs(dx) < 1e-8 and abs(dy) < 1e-8:
        return 0.0
    if abs(dx) < 1e-8:
        return 90.0 if dy > 0 else -90.0
    return float(np.degrees(np.arctan(dy / dx)))


def calculate_angle(a: PointLike, b: PointLike, c: PointLike) -> float:
    """Calculate the interior angle at vertex b (in degrees, [0, 180]) formed by a-b-c."""
    pt_a = _to_xy(a)
    pt_b = _to_xy(b)
    pt_c = _to_xy(c)

    vec_ba = pt_a - pt_b
    vec_bc = pt_c - pt_b

    norm_ba = float(np.linalg.norm(vec_ba))
    norm_bc = float(np.linalg.norm(vec_bc))
    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0

    cosine_angle = float(np.dot(vec_ba, vec_bc) / (norm_ba * norm_bc))
    cosine_angle = float(np.clip(cosine_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine_angle)))


def calculate_distance(a: PointLike, b: PointLike) -> float:
    """Calculate Euclidean distance between two 2D landmarks."""
    pt_a = _to_xy(a)
    pt_b = _to_xy(b)
    return float(np.linalg.norm(pt_a - pt_b))


def calculate_body_alignment(landmarks: Any) -> dict[str, float]:
    """Compute shoulder tilt, hip tilt, spine curvature, and head alignment metrics."""
    pts = _parse_landmarks(landmarks)

    left_shoulder = pts[LEFT_SHOULDER]
    right_shoulder = pts[RIGHT_SHOULDER]
    left_hip = pts[LEFT_HIP]
    right_hip = pts[RIGHT_HIP]
    nose = pts[NOSE]
    left_ear = pts[LEFT_EAR]
    right_ear = pts[RIGHT_EAR]
    left_eye = pts[LEFT_EYE]
    right_eye = pts[RIGHT_EYE]

    shoulder_mid = _midpoint(left_shoulder, right_shoulder)
    hip_mid = _midpoint(left_hip, right_hip)
    torso_len = max(calculate_distance(shoulder_mid, hip_mid), 1e-5)

    shoulder_tilt_deg = _line_tilt_degrees(left_shoulder, right_shoulder)
    hip_tilt_deg = _line_tilt_degrees(left_hip, right_hip)

    if left_ear["visibility"] >= 0.4 and right_ear["visibility"] >= 0.4:
        head_tilt_deg = _line_tilt_degrees(left_ear, right_ear)
    else:
        head_tilt_deg = _line_tilt_degrees(left_eye, right_eye)

    # Vertical lean of the torso axis relative to vertical straight up (0, -1)
    torso_dx = shoulder_mid["x"] - hip_mid["x"]
    torso_dy = hip_mid["y"] - shoulder_mid["y"]  # positive when upright (y increases downward)
    spine_vertical_tilt_deg = float(
        np.degrees(np.arctan2(abs(torso_dx), max(torso_dy, 1e-6)))
    )

    # Spine curvature combines lateral torso shift and neck-to-torso bend
    neck_spine_angle_deg = calculate_angle(nose, shoulder_mid, hip_mid)
    neck_deviation_norm = float(np.clip((180.0 - neck_spine_angle_deg) / 55.0, 0.0, 1.0))
    lateral_shift_norm = float(np.clip(abs(torso_dx) / (torso_len * 0.45), 0.0, 1.0))
    spine_curvature = float(
        np.clip(0.6 * neck_deviation_norm + 0.4 * lateral_shift_norm, 0.0, 1.0)
    )

    shoulder_alignment = float(np.clip(1.0 - (shoulder_tilt_deg / 35.0), 0.0, 1.0))
    hip_alignment = float(np.clip(1.0 - (hip_tilt_deg / 35.0), 0.0, 1.0))
    head_alignment = float(np.clip(1.0 - (head_tilt_deg / 35.0), 0.0, 1.0))
    spine_alignment = float(np.clip(1.0 - spine_curvature, 0.0, 1.0))

    overall_alignment = float(
        np.clip(
            0.30 * shoulder_alignment
            + 0.25 * hip_alignment
            + 0.30 * spine_alignment
            + 0.15 * head_alignment,
            0.0,
            1.0,
        )
    )

    return {
        "shoulder_tilt_deg": round(shoulder_tilt_deg, 3),
        "hip_tilt_deg": round(hip_tilt_deg, 3),
        "head_tilt_deg": round(head_tilt_deg, 3),
        "spine_vertical_tilt_deg": round(spine_vertical_tilt_deg, 3),
        "neck_spine_angle_deg": round(neck_spine_angle_deg, 3),
        "shoulder_alignment": shoulder_alignment,
        "hip_alignment": hip_alignment,
        "head_alignment": head_alignment,
        "spine_curvature": spine_curvature,
        "spine_alignment": spine_alignment,
        "overall_alignment": overall_alignment,
    }


def calculate_symmetry_score(landmarks: Any) -> dict[str, float]:
    """Compute left-right arm symmetry, leg symmetry, and shoulder-hip parallelism."""
    pts = _parse_landmarks(landmarks)

    # Arm joint angles and wrist elevations
    l_elbow_angle = calculate_angle(pts[LEFT_SHOULDER], pts[LEFT_ELBOW], pts[LEFT_WRIST])
    r_elbow_angle = calculate_angle(pts[RIGHT_SHOULDER], pts[RIGHT_ELBOW], pts[RIGHT_WRIST])
    l_shoulder_angle = calculate_angle(pts[LEFT_HIP], pts[LEFT_SHOULDER], pts[LEFT_ELBOW])
    r_shoulder_angle = calculate_angle(pts[RIGHT_HIP], pts[RIGHT_SHOULDER], pts[RIGHT_ELBOW])

    elbow_diff_score = float(np.clip(1.0 - abs(l_elbow_angle - r_elbow_angle) / 90.0, 0.0, 1.0))
    shoulder_diff_score = float(
        np.clip(1.0 - abs(l_shoulder_angle - r_shoulder_angle) / 90.0, 0.0, 1.0)
    )

    shoulder_mid = _midpoint(pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER])
    hip_mid = _midpoint(pts[LEFT_HIP], pts[RIGHT_HIP])
    torso_len = max(calculate_distance(shoulder_mid, hip_mid), 1e-5)

    wrist_height_diff = abs(pts[LEFT_WRIST]["y"] - pts[RIGHT_WRIST]["y"]) / torso_len
    wrist_height_score = float(np.clip(1.0 - wrist_height_diff / 0.8, 0.0, 1.0))

    arm_symmetry = float(
        np.clip(
            0.40 * elbow_diff_score + 0.35 * shoulder_diff_score + 0.25 * wrist_height_score,
            0.0,
            1.0,
        )
    )

    # Leg symmetry (with graceful fallback when knees/ankles are occluded in portraits)
    leg_vis = min(
        pts[LEFT_KNEE]["visibility"],
        pts[RIGHT_KNEE]["visibility"],
        pts[LEFT_ANKLE]["visibility"],
        pts[RIGHT_ANKLE]["visibility"],
    )
    if leg_vis < 0.25:
        leg_symmetry = 0.78
    else:
        l_knee_angle = calculate_angle(pts[LEFT_HIP], pts[LEFT_KNEE], pts[LEFT_ANKLE])
        r_knee_angle = calculate_angle(pts[RIGHT_HIP], pts[RIGHT_KNEE], pts[RIGHT_ANKLE])
        l_hip_angle = calculate_angle(pts[LEFT_SHOULDER], pts[LEFT_HIP], pts[LEFT_KNEE])
        r_hip_angle = calculate_angle(pts[RIGHT_SHOULDER], pts[RIGHT_HIP], pts[RIGHT_KNEE])

        knee_diff_score = float(np.clip(1.0 - abs(l_knee_angle - r_knee_angle) / 70.0, 0.0, 1.0))
        hip_diff_score = float(np.clip(1.0 - abs(l_hip_angle - r_hip_angle) / 60.0, 0.0, 1.0))
        ankle_height_diff = abs(pts[LEFT_ANKLE]["y"] - pts[RIGHT_ANKLE]["y"]) / torso_len
        ankle_height_score = float(np.clip(1.0 - ankle_height_diff / 0.5, 0.0, 1.0))

        leg_symmetry = float(
            np.clip(
                0.40 * knee_diff_score + 0.35 * hip_diff_score + 0.25 * ankle_height_score,
                0.0,
                1.0,
            )
        )

    shoulder_slope = _signed_line_slope_degrees(pts[RIGHT_SHOULDER], pts[LEFT_SHOULDER])
    hip_slope = _signed_line_slope_degrees(pts[RIGHT_HIP], pts[LEFT_HIP])
    shoulder_hip_parallelism = float(
        np.clip(1.0 - abs(shoulder_slope - hip_slope) / 30.0, 0.0, 1.0)
    )

    overall_symmetry = float(
        np.clip(
            0.40 * arm_symmetry + 0.40 * leg_symmetry + 0.20 * shoulder_hip_parallelism,
            0.0,
            1.0,
        )
    )

    return {
        "arm_symmetry": arm_symmetry,
        "leg_symmetry": leg_symmetry,
        "shoulder_hip_parallelism": shoulder_hip_parallelism,
        "overall_symmetry": overall_symmetry,
    }


def extract_features(landmarks: Any) -> Tuple[np.ndarray, list[str]]:
    """Extract a normalized [0, 1] feature vector and feature names from 33 pose landmarks."""
    pts = _parse_landmarks(landmarks)

    # Joint angles normalized to [0, 1] via division by 180 degrees
    l_elbow_angle = calculate_angle(pts[LEFT_SHOULDER], pts[LEFT_ELBOW], pts[LEFT_WRIST]) / 180.0
    r_elbow_angle = calculate_angle(pts[RIGHT_SHOULDER], pts[RIGHT_ELBOW], pts[RIGHT_WRIST]) / 180.0
    l_shoulder_angle = calculate_angle(pts[LEFT_HIP], pts[LEFT_SHOULDER], pts[LEFT_ELBOW]) / 180.0
    r_shoulder_angle = calculate_angle(pts[RIGHT_HIP], pts[RIGHT_SHOULDER], pts[RIGHT_ELBOW]) / 180.0

    # Lower-body visibility awareness for cropped/upper-body portraits
    knee_vis = min(pts[LEFT_KNEE]["visibility"], pts[RIGHT_KNEE]["visibility"])
    ankle_vis = min(pts[LEFT_ANKLE]["visibility"], pts[RIGHT_ANKLE]["visibility"])

    if knee_vis < 0.25:
        l_hip_angle = 170.0 / 180.0
        r_hip_angle = 170.0 / 180.0
    else:
        l_hip_angle = calculate_angle(pts[LEFT_SHOULDER], pts[LEFT_HIP], pts[LEFT_KNEE]) / 180.0
        r_hip_angle = calculate_angle(pts[RIGHT_SHOULDER], pts[RIGHT_HIP], pts[RIGHT_KNEE]) / 180.0

    if knee_vis < 0.25 or ankle_vis < 0.25:
        l_knee_angle = 172.0 / 180.0
        r_knee_angle = 172.0 / 180.0
    else:
        l_knee_angle = calculate_angle(pts[LEFT_HIP], pts[LEFT_KNEE], pts[LEFT_ANKLE]) / 180.0
        r_knee_angle = calculate_angle(pts[RIGHT_HIP], pts[RIGHT_KNEE], pts[RIGHT_ANKLE]) / 180.0

    alignment = calculate_body_alignment(pts)
    symmetry = calculate_symmetry_score(pts)

    spine_angle = alignment["neck_spine_angle_deg"] / 180.0

    # Proportional features
    shoulder_mid = _midpoint(pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER])
    hip_mid = _midpoint(pts[LEFT_HIP], pts[RIGHT_HIP])
    torso_len = max(calculate_distance(shoulder_mid, hip_mid), 1e-5)
    shoulder_width = max(calculate_distance(pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER]), 1e-5)
    hip_width = max(calculate_distance(pts[LEFT_HIP], pts[RIGHT_HIP]), 1e-5)

    wrist_span = calculate_distance(pts[LEFT_WRIST], pts[RIGHT_WRIST])
    arm_span_ratio = float(np.clip(wrist_span / (torso_len * 3.0), 0.0, 1.0))

    if knee_vis >= 0.25 and ankle_vis >= 0.25:
        l_leg = calculate_distance(pts[LEFT_HIP], pts[LEFT_KNEE]) + calculate_distance(
            pts[LEFT_KNEE], pts[LEFT_ANKLE]
        )
        r_leg = calculate_distance(pts[RIGHT_HIP], pts[RIGHT_KNEE]) + calculate_distance(
            pts[RIGHT_KNEE], pts[RIGHT_ANKLE]
        )
        avg_leg_len = max(0.5 * (l_leg + r_leg), 1e-5)
        torso_to_leg_ratio = float(np.clip(torso_len / (torso_len + avg_leg_len), 0.0, 1.0))
        ankle_dist = calculate_distance(pts[LEFT_ANKLE], pts[RIGHT_ANKLE])
        stance_width_ratio = float(np.clip((ankle_dist / shoulder_width) / 2.5, 0.0, 1.0))
    else:
        torso_to_leg_ratio = 0.42
        stance_width_ratio = 0.38

    shoulder_to_hip_ratio = float(np.clip((shoulder_width / hip_width) / 3.0, 0.0, 1.0))
    average_visibility = float(
        np.mean([np.clip(pts[idx]["visibility"], 0.0, 1.0) for idx in _KEY_BODY_INDICES])
    )

    values = np.array(
        [
            l_elbow_angle,
            r_elbow_angle,
            l_shoulder_angle,
            r_shoulder_angle,
            l_hip_angle,
            r_hip_angle,
            l_knee_angle,
            r_knee_angle,
            spine_angle,
            alignment["shoulder_alignment"],
            alignment["hip_alignment"],
            alignment["spine_alignment"],
            alignment["spine_curvature"],
            alignment["head_alignment"],
            symmetry["arm_symmetry"],
            symmetry["leg_symmetry"],
            symmetry["shoulder_hip_parallelism"],
            arm_span_ratio,
            torso_to_leg_ratio,
            shoulder_to_hip_ratio,
            stance_width_ratio,
            average_visibility,
        ],
        dtype=np.float32,
    )
    values = np.nan_to_num(values, nan=0.5, posinf=1.0, neginf=0.0)
    values = np.clip(values, 0.0, 1.0)

    return values, list(FEATURE_NAMES)
