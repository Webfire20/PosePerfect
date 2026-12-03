"""Human body proportion constants and anatomical dimension estimation utilities."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Union

import numpy as np

# MediaPipe Pose 33-landmark indices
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

LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

NAME_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(LANDMARK_NAMES)}

# Classic artistic & anatomical human proportion ratios (relative to standing height)
HEAD_TO_BODY_RATIO: float = 1.0 / 7.5
HEAD_ASPECT_RATIO: float = 1.2  # height / width
SHOULDER_WIDTH_RATIO: float = 0.23  # joint-to-joint shoulder span relative to height
HIP_WIDTH_RATIO: float = 0.15  # joint-to-joint hip span relative to height
PELVIS_WIDTH_RATIO: float = 0.195  # outer pelvis contour width relative to height
WAIST_WIDTH_RATIO: float = 0.155  # natural waist width relative to height

# Lateral half-width (offset from skeleton centerline) ratios for tapered limb tubes.
# Arms are relative to shoulder_width; legs are relative to hip_width.
ARM_WIDTH_RATIOS: dict[str, float] = {
    "shoulder": 0.15,
    "upper_arm": 0.138,
    "elbow": 0.115,
    "forearm": 0.112,
    "wrist": 0.08,
    "hand": 0.092,
}

LEG_WIDTH_RATIOS: dict[str, float] = {
    "hip": 0.25,
    "thigh": 0.235,
    "knee": 0.155,
    "calf": 0.165,
    "shin": 0.125,
    "ankle": 0.10,
    "foot": 0.115,
}

BODY_PROPORTIONS: dict[str, Any] = {
    "head_to_body": HEAD_TO_BODY_RATIO,
    "head_aspect_ratio": HEAD_ASPECT_RATIO,
    "head_width_to_body": HEAD_TO_BODY_RATIO / HEAD_ASPECT_RATIO,
    "ear_to_head_width": 1.0 / 1.3,
    "neck_length_to_body": 0.045,
    "neck_top_width_to_head": 0.46,
    "neck_base_width_to_head": 0.58,
    "shoulder_width": SHOULDER_WIDTH_RATIO,
    "hip_width": HIP_WIDTH_RATIO,
    "pelvis_width": PELVIS_WIDTH_RATIO,
    "waist_width": WAIST_WIDTH_RATIO,
    "torso_height": 0.30,
    "upper_arm_length": 0.185,
    "forearm_length": 0.145,
    "hand_length": 0.105,
    "thigh_length": 0.245,
    "shin_length": 0.245,
    "foot_length": 0.145,
    "arm_widths": ARM_WIDTH_RATIOS,
    "leg_widths": LEG_WIDTH_RATIOS,
}

JointRef = Union[int, str]


def parse_keypoints(keypoints: Any, num_landmarks: int = 33) -> list[dict[str, float]]:
    """Normalize diverse keypoint container formats into 33 dicts with x, y, z, visibility."""
    if keypoints is None:
        raise ValueError("keypoints cannot be None.")

    if isinstance(keypoints, Mapping):
        if "landmarks" in keypoints:
            keypoints = keypoints["landmarks"]
        elif "keypoints" in keypoints:
            keypoints = keypoints["keypoints"]
    elif hasattr(keypoints, "landmark"):
        keypoints = keypoints.landmark

    parsed: list[dict[str, float]] = []

    if isinstance(keypoints, np.ndarray):
        arr = np.asarray(keypoints, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Invalid keypoints array shape: {arr.shape}")
        for idx, row in enumerate(arr[:num_landmarks]):
            parsed.append(
                {
                    "index": float(idx),
                    "x": float(row[0]),
                    "y": float(row[1]),
                    "z": float(row[2]) if arr.shape[1] > 2 else 0.0,
                    "visibility": float(row[3]) if arr.shape[1] > 3 else 1.0,
                }
            )
    elif isinstance(keypoints, Sequence) and not isinstance(keypoints, (str, bytes)):
        for idx, item in enumerate(keypoints[:num_landmarks]):
            if isinstance(item, Mapping):
                parsed.append(
                    {
                        "index": float(item.get("index", idx)),
                        "x": float(item["x"]),
                        "y": float(item["y"]),
                        "z": float(item.get("z", 0.0)),
                        "visibility": float(item.get("visibility", 1.0)),
                    }
                )
            elif isinstance(item, (Sequence, np.ndarray)):
                arr = np.asarray(item, dtype=np.float64).ravel()
                if arr.size < 2:
                    raise ValueError(f"Keypoint at index {idx} has fewer than 2 coordinates.")
                parsed.append(
                    {
                        "index": float(idx),
                        "x": float(arr[0]),
                        "y": float(arr[1]),
                        "z": float(arr[2]) if arr.size > 2 else 0.0,
                        "visibility": float(arr[3]) if arr.size > 3 else 1.0,
                    }
                )
            elif hasattr(item, "x") and hasattr(item, "y"):
                parsed.append(
                    {
                        "index": float(idx),
                        "x": float(item.x),
                        "y": float(item.y),
                        "z": float(getattr(item, "z", 0.0)),
                        "visibility": float(getattr(item, "visibility", 1.0)),
                    }
                )
            else:
                raise TypeError(f"Unsupported keypoint element type: {type(item).__name__}")
    else:
        raise TypeError(f"Unsupported keypoints container type: {type(keypoints).__name__}")

    if not parsed:
        raise ValueError("keypoints sequence is empty.")

    # Pad trailing missing landmarks with visibility 0.0 so indexing 0..32 is always safe.
    while len(parsed) < num_landmarks:
        idx = len(parsed)
        parsed.append(
            {
                "index": float(idx),
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "visibility": 0.0,
            }
        )

    return parsed


def _is_valid_point(pt: Mapping[str, float], min_vis: float = 0.15) -> bool:
    """Return True when a parsed landmark has finite coordinates and sufficient visibility."""
    return (
        pt.get("visibility", 1.0) >= min_vis
        and np.isfinite(pt["x"])
        and np.isfinite(pt["y"])
    )


def _xy(pts: list[dict[str, float]], idx: int) -> np.ndarray:
    """Extract 2D coordinate vector for landmark index."""
    return np.array([pts[idx]["x"], pts[idx]["y"]], dtype=np.float64)


def _safe_dist(
    pts: list[dict[str, float]],
    idx_a: int,
    idx_b: int,
    min_vis: float = 0.15,
) -> float | None:
    """Compute Euclidean distance between two landmarks if both are valid."""
    if not (_is_valid_point(pts[idx_a], min_vis) and _is_valid_point(pts[idx_b], min_vis)):
        return None
    dist = float(np.linalg.norm(_xy(pts, idx_a) - _xy(pts, idx_b)))
    return dist if np.isfinite(dist) and dist > 1e-6 else None


def _avg_valid_pair_dist(
    pts: list[dict[str, float]],
    pair_left: tuple[int, int],
    pair_right: tuple[int, int],
    min_vis: float = 0.15,
) -> float | None:
    """Return mean length across left and right limb segments if available."""
    dists = [
        d
        for d in (
            _safe_dist(pts, pair_left[0], pair_left[1], min_vis),
            _safe_dist(pts, pair_right[0], pair_right[1], min_vis),
        )
        if d is not None
    ]
    return float(np.mean(dists)) if dists else None


def estimate_body_dimensions(keypoints: Any) -> dict[str, float]:
    """Estimate anatomical body widths and segment lengths from 33 pose keypoints.

    Works identically in normalized [0, 1] space or pixel coordinate space, and applies
    anatomical proportion fallbacks so foreshortened or partially occluded poses keep
    realistic contours.
    """
    pts = parse_keypoints(keypoints)

    # Core torso landmarks
    sh_l = _xy(pts, LEFT_SHOULDER)
    sh_r = _xy(pts, RIGHT_SHOULDER)
    hip_l = _xy(pts, LEFT_HIP)
    hip_r = _xy(pts, RIGHT_HIP)

    has_shoulders = _is_valid_point(pts[LEFT_SHOULDER]) and _is_valid_point(pts[RIGHT_SHOULDER])
    has_hips = _is_valid_point(pts[LEFT_HIP]) and _is_valid_point(pts[RIGHT_HIP])

    raw_shoulder_width = float(np.linalg.norm(sh_l - sh_r)) if has_shoulders else 0.0
    raw_hip_width = float(np.linalg.norm(hip_l - hip_r)) if has_hips else 0.0

    sh_mid = 0.5 * (sh_l + sh_r)
    hip_mid = 0.5 * (hip_l + hip_r)
    raw_torso_height = (
        float(np.linalg.norm(sh_mid - hip_mid)) if (has_shoulders and has_hips) else 0.0
    )

    # Limb segment lengths
    upper_arm_len = _avg_valid_pair_dist(
        pts, (LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW)
    )
    forearm_len = _avg_valid_pair_dist(
        pts, (LEFT_ELBOW, LEFT_WRIST), (RIGHT_ELBOW, RIGHT_WRIST)
    )
    thigh_len = _avg_valid_pair_dist(pts, (LEFT_HIP, LEFT_KNEE), (RIGHT_HIP, RIGHT_KNEE))
    shin_len = _avg_valid_pair_dist(pts, (LEFT_KNEE, LEFT_ANKLE), (RIGHT_KNEE, RIGHT_ANKLE))

    # Establish an overall standing-height scale using the strongest available cues.
    height_candidates: list[float] = []
    if raw_torso_height > 1e-5:
        height_candidates.append(raw_torso_height / BODY_PROPORTIONS["torso_height"])
    if thigh_len and shin_len:
        height_candidates.append(
            (thigh_len + shin_len)
            / (BODY_PROPORTIONS["thigh_length"] + BODY_PROPORTIONS["shin_length"])
        )
    elif thigh_len:
        height_candidates.append(thigh_len / BODY_PROPORTIONS["thigh_length"])
    if upper_arm_len and forearm_len:
        height_candidates.append(
            (upper_arm_len + forearm_len)
            / (BODY_PROPORTIONS["upper_arm_length"] + BODY_PROPORTIONS["forearm_length"])
        )
    if raw_shoulder_width > 1e-5:
        height_candidates.append(raw_shoulder_width / SHOULDER_WIDTH_RATIO)

    if height_candidates:
        # Use median/upper-robust blend so single foreshortened limbs don't shrink the body
        body_height = float(np.percentile(height_candidates, 65))
    else:
        # Extreme fallback using bounding box of valid points
        valid_coords = np.array(
            [[p["x"], p["y"]] for p in pts if _is_valid_point(p, min_vis=0.05)],
            dtype=np.float64,
        )
        if len(valid_coords) >= 2:
            span = np.ptp(valid_coords, axis=0)
            body_height = float(max(span[1], span[0] * 2.0, 1e-3))
        else:
            body_height = 1.0

    body_height = max(body_height, 1e-4)

    torso_height = (
        raw_torso_height
        if raw_torso_height > 0.15 * body_height
        else body_height * BODY_PROPORTIONS["torso_height"]
    )

    # Guard against 2D foreshortening in 3/4 or profile poses while respecting front-view data.
    # Anatomically, landmark shoulder span is ~0.76 * torso_height; hip span is ~0.50 * torso_height.
    effective_shoulder_width = max(
        raw_shoulder_width,
        0.58 * torso_height,
        0.72 * body_height * SHOULDER_WIDTH_RATIO,
    )
    effective_hip_width = max(
        raw_hip_width,
        0.44 * torso_height,
        0.78 * body_height * HIP_WIDTH_RATIO,
    )

    shoulder_width = raw_shoulder_width if raw_shoulder_width > 1e-5 else effective_shoulder_width
    hip_width = raw_hip_width if raw_hip_width > 1e-5 else effective_hip_width

    # Head dimensions: width ~= ear_distance * 1.3, height ~= width * 1.2
    ear_dist = _safe_dist(pts, LEFT_EAR, RIGHT_EAR)
    eye_dist = _safe_dist(pts, LEFT_EYE, RIGHT_EYE)
    ideal_head_height = body_height * HEAD_TO_BODY_RATIO
    ideal_head_width = ideal_head_height / HEAD_ASPECT_RATIO

    if ear_dist is not None and ear_dist >= 0.30 * effective_shoulder_width:
        head_width = ear_dist * 1.3
    elif eye_dist is not None and eye_dist >= 0.14 * effective_shoulder_width:
        head_width = max(eye_dist * 2.4, ideal_head_width * 0.85)
    else:
        head_width = ideal_head_width

    # Clamp head width to plausible anatomical bounds relative to shoulders/body
    head_width = float(
        np.clip(
            head_width,
            0.34 * effective_shoulder_width,
            0.66 * effective_shoulder_width,
        )
    )
    head_height = head_width * HEAD_ASPECT_RATIO
    measured_ear_distance = ear_dist if ear_dist is not None else head_width / 1.3

    # Neck, waist, pelvis
    neck_width = head_width * BODY_PROPORTIONS["neck_top_width_to_head"]
    neck_length = body_height * BODY_PROPORTIONS["neck_length_to_body"]
    min_thigh_offset = max(
        effective_hip_width * LEG_WIDTH_RATIOS["hip"],
        effective_shoulder_width * 0.16,
    )
    pelvis_width = max(
        effective_hip_width + 1.55 * min_thigh_offset,
        body_height * PELVIS_WIDTH_RATIO,
    )
    waist_width = max(
        0.72 * effective_shoulder_width,
        0.78 * pelvis_width,
    )

    # Fallback limb lengths
    upper_arm_length = upper_arm_len or (body_height * BODY_PROPORTIONS["upper_arm_length"])
    forearm_length = forearm_len or (body_height * BODY_PROPORTIONS["forearm_length"])
    thigh_length = thigh_len or (body_height * BODY_PROPORTIONS["thigh_length"])
    shin_length = shin_len or (body_height * BODY_PROPORTIONS["shin_length"])

    # Limb widths (lateral half-width offsets from centerline)
    arm_width_shoulder = effective_shoulder_width * ARM_WIDTH_RATIOS["shoulder"]
    arm_width_elbow = effective_shoulder_width * ARM_WIDTH_RATIOS["elbow"]
    arm_width_wrist = effective_shoulder_width * ARM_WIDTH_RATIOS["wrist"]

    leg_width_hip = max(
        effective_hip_width * LEG_WIDTH_RATIOS["hip"],
        effective_shoulder_width * 0.165,
    )
    leg_width_knee = max(
        effective_hip_width * LEG_WIDTH_RATIOS["knee"],
        effective_shoulder_width * 0.105,
    )
    leg_width_ankle = max(
        effective_hip_width * LEG_WIDTH_RATIOS["ankle"],
        effective_shoulder_width * 0.072,
    )

    hand_length = float(np.clip(0.46 * forearm_length, 1.8 * arm_width_wrist, 0.70 * forearm_length))
    hand_width = 2.25 * arm_width_wrist
    foot_length = float(
        np.clip(
            body_height * BODY_PROPORTIONS["foot_length"],
            2.0 * leg_width_ankle,
            0.58 * shin_length,
        )
    )
    foot_width = 2.2 * leg_width_ankle

    return {
        "body_height": float(body_height),
        "head_height": float(head_height),
        "head_width": float(head_width),
        "ear_distance": float(measured_ear_distance),
        "neck_width": float(neck_width),
        "neck_length": float(neck_length),
        "shoulder_width": float(shoulder_width),
        "effective_shoulder_width": float(effective_shoulder_width),
        "torso_height": float(torso_height),
        "waist_width": float(waist_width),
        "hip_width": float(hip_width),
        "effective_hip_width": float(effective_hip_width),
        "pelvis_width": float(pelvis_width),
        "upper_arm_length": float(upper_arm_length),
        "forearm_length": float(forearm_length),
        "arm_length": float(upper_arm_length + forearm_length),
        "thigh_length": float(thigh_length),
        "shin_length": float(shin_length),
        "leg_length": float(thigh_length + shin_length),
        "hand_length": float(hand_length),
        "hand_width": float(hand_width),
        "foot_length": float(foot_length),
        "foot_width": float(foot_width),
        "arm_width_shoulder": float(arm_width_shoulder),
        "arm_width_elbow": float(arm_width_elbow),
        "arm_width_wrist": float(arm_width_wrist),
        "leg_width_hip": float(leg_width_hip),
        "leg_width_knee": float(leg_width_knee),
        "leg_width_ankle": float(leg_width_ankle),
    }


def _resolve_joint_key(joint: JointRef) -> str:
    """Map an int landmark index or joint string to a canonical limb joint role."""
    if isinstance(joint, (int, np.integer)):
        idx = int(joint)
        if 0 <= idx < len(LANDMARK_NAMES):
            name = LANDMARK_NAMES[idx]
        else:
            raise ValueError(f"Invalid landmark index: {joint}")
    else:
        name = str(joint).strip().lower()

    for role in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        if role in name:
            return role
    if any(tok in name for tok in ("hand", "index", "pinky", "thumb")):
        return "hand"
    if any(tok in name for tok in ("foot", "heel", "toe")):
        return "foot"
    raise ValueError(f"Unsupported limb joint identifier: {joint!r}")


def get_limb_width(
    start_joint: JointRef,
    end_joint: JointRef,
    position_ratio: float,
    body_dims: Mapping[str, float],
) -> float:
    """Compute interpolated limb half-width offset at `position_ratio` in [0, 1].

    Supports integer MediaPipe landmark indices (e.g. 11, 13) or joint names
    (e.g. "left_shoulder", "left_elbow", "hip", "knee").
    """
    t = float(np.clip(position_ratio, 0.0, 1.0))
    start_role = _resolve_joint_key(start_joint)
    end_role = _resolve_joint_key(end_joint)

    shoulder_w = float(
        body_dims.get("effective_shoulder_width", body_dims.get("shoulder_width", 1.0))
    )
    hip_w = float(body_dims.get("effective_hip_width", body_dims.get("hip_width", 1.0)))

    arm_shoulder = float(body_dims.get("arm_width_shoulder", shoulder_w * ARM_WIDTH_RATIOS["shoulder"]))
    arm_elbow = float(body_dims.get("arm_width_elbow", shoulder_w * ARM_WIDTH_RATIOS["elbow"]))
    arm_wrist = float(body_dims.get("arm_width_wrist", shoulder_w * ARM_WIDTH_RATIOS["wrist"]))

    leg_hip = float(
        body_dims.get(
            "leg_width_hip",
            max(hip_w * LEG_WIDTH_RATIOS["hip"], shoulder_w * 0.165),
        )
    )
    leg_knee = float(
        body_dims.get(
            "leg_width_knee",
            max(hip_w * LEG_WIDTH_RATIOS["knee"], shoulder_w * 0.105),
        )
    )
    leg_ankle = float(
        body_dims.get(
            "leg_width_ankle",
            max(hip_w * LEG_WIDTH_RATIOS["ankle"], shoulder_w * 0.072),
        )
    )

    # Order joints canonically and invert t if caller passed distal -> proximal
    order = {
        "shoulder": 0,
        "elbow": 1,
        "wrist": 2,
        "hand": 3,
        "hip": 10,
        "knee": 11,
        "ankle": 12,
        "foot": 13,
    }
    if order[start_role] > order[end_role]:
        start_role, end_role = end_role, start_role
        t = 1.0 - t

    pair = (start_role, end_role)

    if pair == ("shoulder", "elbow"):
        # Smooth deltoid-to-bicep-to-elbow curve
        w_bicep = shoulder_w * ARM_WIDTH_RATIOS["upper_arm"]
        return float(_piecewise_smooth_lerp(t, [0.0, 0.40, 1.0], [arm_shoulder, w_bicep, arm_elbow]))

    if pair == ("elbow", "wrist"):
        # Subtle upper forearm contour tapering smoothly to wrist
        w_forearm = shoulder_w * ARM_WIDTH_RATIOS["forearm"]
        return float(_piecewise_smooth_lerp(t, [0.0, 0.28, 1.0], [arm_elbow, w_forearm, arm_wrist]))

    if pair == ("shoulder", "wrist"):
        if t <= 0.5:
            return get_limb_width("shoulder", "elbow", t * 2.0, body_dims)
        return get_limb_width("elbow", "wrist", (t - 0.5) * 2.0, body_dims)

    if pair == ("wrist", "hand"):
        w_palm = shoulder_w * ARM_WIDTH_RATIOS["hand"]
        w_tip = arm_wrist * 0.45
        return float(_piecewise_smooth_lerp(t, [0.0, 0.40, 1.0], [arm_wrist, w_palm, w_tip]))

    if pair == ("hip", "knee"):
        w_mid_thigh = leg_hip * 0.90
        return float(_piecewise_smooth_lerp(t, [0.0, 0.28, 1.0], [leg_hip, w_mid_thigh, leg_knee]))

    if pair == ("knee", "ankle"):
        # Natural calf fullness ~32% below knee before tapering down to ankle
        w_calf = max(leg_knee * 1.06, hip_w * LEG_WIDTH_RATIOS["calf"])
        return float(_piecewise_smooth_lerp(t, [0.0, 0.32, 1.0], [leg_knee, w_calf, leg_ankle]))

    if pair == ("hip", "ankle"):
        if t <= 0.5:
            return get_limb_width("hip", "knee", t * 2.0, body_dims)
        return get_limb_width("knee", "ankle", (t - 0.5) * 2.0, body_dims)

    if pair == ("ankle", "foot"):
        w_ball = max(leg_ankle * 1.15, hip_w * LEG_WIDTH_RATIOS["foot"])
        w_toe = leg_ankle * 0.55
        return float(_piecewise_smooth_lerp(t, [0.0, 0.55, 1.0], [leg_ankle, w_ball, w_toe]))

    # Generic fallback linear interpolation between mapped roles
    role_widths = {
        "shoulder": arm_shoulder,
        "elbow": arm_elbow,
        "wrist": arm_wrist,
        "hand": arm_wrist * 0.55,
        "hip": leg_hip,
        "knee": leg_knee,
        "ankle": leg_ankle,
        "foot": leg_ankle * 0.65,
    }
    return float((1.0 - t) * role_widths[start_role] + t * role_widths[end_role])


def _piecewise_smooth_lerp(t: float, knots: Sequence[float], values: Sequence[float]) -> float:
    """Cosine-eased piecewise interpolation across sorted knot points."""
    if t <= knots[0]:
        return float(values[0])
    if t >= knots[-1]:
        return float(values[-1])

    for i in range(len(knots) - 1):
        k0, k1 = knots[i], knots[i + 1]
        if k0 <= t <= k1:
            local_t = (t - k0) / max(k1 - k0, 1e-8)
            smooth_t = 0.5 - 0.5 * np.cos(np.pi * local_t)
            return float((1.0 - smooth_t) * values[i] + smooth_t * values[i + 1])
    return float(values[-1])
