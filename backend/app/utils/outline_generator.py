"""Reference pose skeleton outline overlay generator using OpenCV."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np

from app.models.feature_extractor import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    _parse_landmarks,
)

# Teal/cyan guide color (BGR) contrasting nicely against the purple user skeleton
OUTLINE_LINE_BGR: tuple[int, int, int] = (235, 206, 135)   # Soft sky cyan
OUTLINE_GLOW_BGR: tuple[int, int, int] = (212, 182, 6)     # Vibrant teal-cyan
OUTLINE_JOINT_BGR: tuple[int, int, int] = (255, 245, 200)  # Bright highlight


def _align_reference_to_user(
    reference_keypoints: Sequence[Mapping[str, Any]],
    user_landmarks: Optional[Sequence[Mapping[str, Any]]],
    width: int,
    height: int,
) -> np.ndarray:
    """Project normalized [0,1] reference keypoints onto user hip center and torso scale."""
    ref_pts = _parse_landmarks(reference_keypoints)
    ref_xy = np.array([[p["x"], p["y"]] for p in ref_pts[:33]], dtype=np.float64)

    if user_landmarks and len(user_landmarks) >= 29:
        usr_pts = _parse_landmarks(user_landmarks)
        usr_xy = np.array([[p["x"], p["y"]] for p in usr_pts[:33]], dtype=np.float64)
        # Convert to pixel space if user landmarks appear normalized in [0, 1.5]
        if float(np.max(np.abs(usr_xy))) <= 1.5:
            usr_xy[:, 0] *= width
            usr_xy[:, 1] *= height

        ref_hip_mid = 0.5 * (ref_xy[LEFT_HIP] + ref_xy[RIGHT_HIP])
        ref_sh_mid = 0.5 * (ref_xy[LEFT_SHOULDER] + ref_xy[RIGHT_SHOULDER])
        ref_scale = max(
            float(np.linalg.norm(ref_sh_mid - ref_hip_mid)),
            float(np.linalg.norm(ref_xy[LEFT_SHOULDER] - ref_xy[RIGHT_SHOULDER])),
            1e-4,
        )

        usr_hip_mid = 0.5 * (usr_xy[LEFT_HIP] + usr_xy[RIGHT_HIP])
        usr_sh_mid = 0.5 * (usr_xy[LEFT_SHOULDER] + usr_xy[RIGHT_SHOULDER])
        usr_scale = max(
            float(np.linalg.norm(usr_sh_mid - usr_hip_mid)),
            float(np.linalg.norm(usr_xy[LEFT_SHOULDER] - usr_xy[RIGHT_SHOULDER])),
            1e-4,
        )

        projected = ((ref_xy - ref_hip_mid) / ref_scale) * usr_scale + usr_hip_mid
        return projected

    projected = ref_xy.copy()
    projected[:, 0] *= width
    projected[:, 1] *= height
    return projected


def generate_pose_outline(
    base_image: np.ndarray,
    reference_keypoints: Sequence[Mapping[str, Any]],
    output_path: Path,
    user_landmarks: Optional[Sequence[Mapping[str, Any]]] = None,
    alpha: float = 0.72,
) -> Path:
    """Render an aligned translucent reference pose guide overlay and save to disk."""
    height, width = base_image.shape[:2]
    projected_pts = _align_reference_to_user(
        reference_keypoints=reference_keypoints,
        user_landmarks=user_landmarks,
        width=width,
        height=height,
    )

    overlay = base_image.copy()
    glow_layer = np.zeros_like(base_image)
    connections = mp.solutions.pose.POSE_CONNECTIONS

    min_dim = max(min(width, height), 1)
    line_thickness = max(2, int(round(min_dim / 220.0)))
    joint_radius = max(4, int(round(min_dim / 140.0)))

    # Draw soft outer glow and crisp inner reference skeleton guide
    for start_idx, end_idx in connections:
        if start_idx >= len(projected_pts) or end_idx >= len(projected_pts):
            continue
        p1 = (int(round(projected_pts[start_idx, 0])), int(round(projected_pts[start_idx, 1])))
        p2 = (int(round(projected_pts[end_idx, 0])), int(round(projected_pts[end_idx, 1])))
        cv2.line(
            glow_layer,
            p1,
            p2,
            OUTLINE_GLOW_BGR,
            thickness=line_thickness + 4,
            lineType=cv2.LINE_AA,
        )
        cv2.line(
            overlay,
            p1,
            p2,
            OUTLINE_LINE_BGR,
            thickness=line_thickness,
            lineType=cv2.LINE_AA,
        )

    key_joint_indices = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
    for idx in key_joint_indices:
        if idx >= len(projected_pts):
            continue
        pt = (int(round(projected_pts[idx, 0])), int(round(projected_pts[idx, 1])))
        if -50 <= pt[0] <= width + 50 and -50 <= pt[1] <= height + 50:
            cv2.circle(
                glow_layer,
                pt,
                joint_radius + 3,
                OUTLINE_GLOW_BGR,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
            cv2.circle(
                overlay,
                pt,
                joint_radius,
                OUTLINE_JOINT_BGR,
                thickness=2,
                lineType=cv2.LINE_AA,
            )

    blended = cv2.addWeighted(overlay, alpha, base_image, 1.0 - alpha, 0.0)
    blended = cv2.addWeighted(blended, 1.0, glow_layer, 0.25, 0.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(output_path), blended)
    if not success:
        raise IOError(f"Failed to save outline image to {output_path}")

    return output_path
