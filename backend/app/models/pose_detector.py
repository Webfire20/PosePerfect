"""MediaPipe-based human pose detection for PosePerfect AI.

Supports both MediaPipe legacy `mp.solutions.pose` (<0.10.30) and the modern
MediaPipe Tasks `PoseLandmarker` API (0.10.30+ / 1.x).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np

from app.config import (
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
    MEDIAPIPE_MODEL_COMPLEXITY,
    MODEL_DIR,
)

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (3, 7), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (17, 19), (18, 20),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32),
    (27, 31), (28, 32),
]

# Purple color palette (BGR)
SKELETON_COLOR = (234, 51, 147)   # #9333EA
KEYPOINT_COLOR = (247, 85, 168)   # #A855F7

POSE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


class PoseDetector:
    """Detects 33 human body pose landmarks using MediaPipe Pose."""

    def __init__(
        self,
        static_image_mode: bool = True,
        model_complexity: int = MEDIAPIPE_MODEL_COMPLEXITY,
        min_detection_confidence: float = MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
    ) -> None:
        self._use_tasks = not hasattr(mp, "solutions")
        self._pose = None
        self._landmarker = None

        if not self._use_tasks:
            self._mp_pose = mp.solutions.pose
            self._pose = self._mp_pose.Pose(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision

            model_path = self._ensure_task_model()
            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)

    @staticmethod
    def _ensure_task_model() -> Path:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / "pose_landmarker_lite.task"
        if not model_path.exists():
            urllib.request.urlretrieve(POSE_LANDMARKER_MODEL_URL, str(model_path))
        return model_path

    def detect(self, image: np.ndarray) -> Optional[dict[str, Any]]:
        """Detect pose landmarks in a BGR image."""
        h, w = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        raw_landmarks = None
        if not self._use_tasks and self._pose is not None:
            results = self._pose.process(image_rgb)
            if results.pose_landmarks:
                raw_landmarks = results.pose_landmarks.landmark
        elif self._landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            results = self._landmarker.detect(mp_image)
            if results.pose_landmarks:
                raw_landmarks = results.pose_landmarks[0]

        if not raw_landmarks:
            return None

        landmarks: list[dict[str, Any]] = []
        for i, lm in enumerate(raw_landmarks):
            vis = getattr(lm, "visibility", 1.0)
            if vis is None:
                vis = 1.0
            landmarks.append({
                "id": i,
                "name": LANDMARK_NAMES[i] if i < len(LANDMARK_NAMES) else f"landmark_{i}",
                "x": float(lm.x),
                "y": float(lm.y),
                "z": float(lm.z),
                "visibility": float(vis),
                "pixel_x": int(lm.x * w),
                "pixel_y": int(lm.y * h),
            })

        key_points = [0, 11, 12, 23, 24, 27, 28]
        visible_count = sum(1 for idx in key_points if landmarks[idx]["visibility"] > 0.5)
        full_body_visible = visible_count >= 5

        return {
            "detected": True,
            "landmarks": landmarks,
            "normalized_landmarks": self._normalize_landmarks(landmarks),
            "annotated_image": self.draw_skeleton(image, landmarks),
            "image_width": w,
            "image_height": h,
            "full_body_visible": full_body_visible,
            "landmark_count": len(landmarks),
        }

    @staticmethod
    def _normalize_landmarks(landmarks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]

        center_x = (left_shoulder["x"] + right_shoulder["x"] + left_hip["x"] + right_hip["x"]) / 4
        center_y = (left_shoulder["y"] + right_shoulder["y"] + left_hip["y"] + right_hip["y"]) / 4

        shoulder_mid_y = (left_shoulder["y"] + right_shoulder["y"]) / 2
        hip_mid_y = (left_hip["y"] + right_hip["y"]) / 2
        torso_length = abs(hip_mid_y - shoulder_mid_y)
        scale = torso_length if torso_length > 0.01 else 0.2

        return [
            {
                "id": lm["id"],
                "name": lm["name"],
                "x": (lm["x"] - center_x) / scale,
                "y": (lm["y"] - center_y) / scale,
                "z": lm["z"] / scale,
                "visibility": lm["visibility"],
            }
            for lm in landmarks
        ]

    def draw_skeleton(
        self,
        image: np.ndarray,
        landmarks: list[dict[str, Any]],
        line_color: tuple[int, int, int] = SKELETON_COLOR,
        point_color: tuple[int, int, int] = KEYPOINT_COLOR,
        line_thickness: int = 2,
        point_radius: int = 5,
    ) -> np.ndarray:
        """Draw the detected pose skeleton in purple on a copy of the image."""
        output = image.copy()
        h, w = output.shape[:2]

        def get_px(lm: dict[str, Any]) -> tuple[int, int]:
            if "pixel_x" in lm and "pixel_y" in lm:
                return int(lm["pixel_x"]), int(lm["pixel_y"])
            return int(lm["x"] * w), int(lm["y"] * h)

        for start_idx, end_idx in POSE_CONNECTIONS:
            if start_idx >= len(landmarks) or end_idx >= len(landmarks):
                continue
            start = landmarks[start_idx]
            end = landmarks[end_idx]
            if start.get("visibility", 1.0) > 0.3 and end.get("visibility", 1.0) > 0.3:
                cv2.line(output, get_px(start), get_px(end), line_color, line_thickness, cv2.LINE_AA)

        for lm in landmarks:
            if lm.get("visibility", 1.0) > 0.3:
                center = get_px(lm)
                cv2.circle(output, center, point_radius, point_color, -1, cv2.LINE_AA)
                cv2.circle(output, center, point_radius + 1, line_color, 1, cv2.LINE_AA)

        return output

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
