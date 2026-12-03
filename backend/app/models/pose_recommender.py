"""Reference-based pose recommendation using weighted normalized joint similarity."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.config import REFERENCE_POSES_DIR
from app.models.feature_extractor import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    _parse_landmarks,
)
from app.models.pose_evaluator import PoseEvaluator

logger = logging.getLogger(__name__)

# Per-joint importance weights across MediaPipe's 33 landmarks.
# Shoulders and hips receive the highest weights as core posture anchors.
JOINT_WEIGHTS: np.ndarray = np.full(33, 0.5, dtype=np.float64)
JOINT_WEIGHTS[[1, 2, 3, 4, 5, 6, 9, 10]] = 0.4
JOINT_WEIGHTS[[NOSE, LEFT_EAR, RIGHT_EAR]] = 1.2
JOINT_WEIGHTS[[LEFT_SHOULDER, RIGHT_SHOULDER]] = 3.5
JOINT_WEIGHTS[[LEFT_HIP, RIGHT_HIP]] = 3.5
JOINT_WEIGHTS[[LEFT_ELBOW, RIGHT_ELBOW]] = 3.5
JOINT_WEIGHTS[[LEFT_KNEE, RIGHT_KNEE]] = 2.0
JOINT_WEIGHTS[[LEFT_WRIST, RIGHT_WRIST]] = 3.8
JOINT_WEIGHTS[[LEFT_ANKLE, RIGHT_ANKLE]] = 1.5
JOINT_WEIGHTS[[17, 18, 19, 20, 21, 22, 29, 30, 31, 32]] = 0.6


class PoseRecommender:
    """Recommends higher-scoring reference poses closest to the user's current posture."""

    def __init__(
        self,
        references_dir: Optional[Path] = None,
        evaluator: Optional[PoseEvaluator] = None,
    ) -> None:
        self.references_dir: Path = (
            Path(references_dir) if references_dir else REFERENCE_POSES_DIR
        )
        self.evaluator: Optional[PoseEvaluator] = evaluator
        self.references: list[dict[str, Any]] = []

    def _get_evaluator(self) -> PoseEvaluator:
        """Lazily initialize and load a PoseEvaluator when needed."""
        if self.evaluator is None:
            self.evaluator = PoseEvaluator()
            self.evaluator.load_model()
        elif self.evaluator.model is None:
            self.evaluator.load_model()
        return self.evaluator

    def load_references(self) -> list[dict[str, Any]]:
        """Load reference pose definitions and keypoints from JSON files on disk."""
        loaded: list[dict[str, Any]] = []
        if not self.references_dir.exists():
            logger.warning("Reference poses directory does not exist: %s", self.references_dir)
            self.references = []
            return self.references

        raw_entries: list[dict[str, Any]] = []
        for json_file in sorted(self.references_dir.glob("*.json")):
            try:
                with json_file.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping invalid reference pose file %s: %s", json_file, exc)
                continue

            if isinstance(payload, list):
                raw_entries.extend(item for item in payload if isinstance(item, dict))
            elif isinstance(payload, dict):
                if isinstance(payload.get("poses"), list):
                    raw_entries.extend(
                        item for item in payload["poses"] if isinstance(item, dict)
                    )
                else:
                    raw_entries.append(payload)

        evaluator = self._get_evaluator()
        for idx, entry in enumerate(raw_entries, start=1):
            keypoints = entry.get("keypoints") or entry.get("landmarks")
            name = entry.get("name")
            if not keypoints or not name:
                continue

            category = str(entry.get("category", "general")).strip().lower()
            try:
                eval_result = evaluator.evaluate(keypoints, category=category)
                computed_score = float(eval_result["score"])
            except Exception as exc:
                logger.warning("Failed evaluating reference pose '%s': %s", name, exc)
                computed_score = 85.0

            pose_score = float(entry.get("pose_score", computed_score))
            loaded.append(
                {
                    "id": entry.get("id", idx),
                    "name": str(name),
                    "category": category,
                    "description": str(entry.get("description", "")),
                    "image_path": str(entry.get("image_path", "")),
                    "keypoints": keypoints,
                    "pose_score": round(pose_score, 1),
                }
            )

        self.references = loaded
        logger.info("Loaded %d reference poses from %s", len(self.references), self.references_dir)
        return self.references

    @staticmethod
    def _normalize_keypoints(landmarks: Any) -> tuple[np.ndarray, np.ndarray]:
        """Center landmarks on hip midpoint and scale by torso size for translation/scale invariance."""
        pts = _parse_landmarks(landmarks)
        n_pts = min(len(pts), 33)

        coords = np.zeros((33, 2), dtype=np.float64)
        vis = np.zeros(33, dtype=np.float64)
        for i in range(n_pts):
            coords[i, 0] = pts[i]["x"]
            coords[i, 1] = pts[i]["y"]
            vis[i] = float(np.clip(pts[i].get("visibility", 1.0), 0.0, 1.0))

        hip_mid = 0.5 * (coords[LEFT_HIP] + coords[RIGHT_HIP])
        shoulder_mid = 0.5 * (coords[LEFT_SHOULDER] + coords[RIGHT_SHOULDER])

        torso_height = float(np.linalg.norm(shoulder_mid - hip_mid))
        shoulder_width = float(np.linalg.norm(coords[LEFT_SHOULDER] - coords[RIGHT_SHOULDER]))
        scale = max(torso_height, shoulder_width, 1e-4)

        centered = (coords - hip_mid) / scale
        return centered, vis

    def _calculate_pose_similarity(
        self,
        landmarks1: Any,
        landmarks2: Any,
    ) -> float:
        """Compute [0, 1] pose similarity using weighted Euclidean distance on normalized keypoints."""
        coords1, vis1 = self._normalize_keypoints(landmarks1)
        coords2, vis2 = self._normalize_keypoints(landmarks2)

        # Ignore cropped/invisible user landmarks (e.g. ankles in 3/4 portraits)
        joint_reliability = np.where(vis1 >= 0.35, np.minimum(vis1, vis2), 0.0)
        if float(np.sum(joint_reliability)) < 1e-4:
            joint_reliability = np.maximum(0.15, np.minimum(vis1, vis2))
        weights = JOINT_WEIGHTS * joint_reliability

        sq_dists = np.sum((coords1 - coords2) ** 2, axis=1)
        weighted_rms_dist = float(np.sqrt(np.sum(weights * sq_dists) / max(np.sum(weights), 1e-8)))

        similarity = float(np.exp(-1.1 * weighted_rms_dist))
        return float(np.clip(similarity, 0.0, 1.0))

    @staticmethod
    def _mirror_keypoints(keypoints: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mirror keypoints horizontally and swap left/right landmark indices."""
        swap_pairs = [
            (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
            (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
            (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
        ]
        mirrored = [
            {**kp, "x": round(1.0 - float(kp["x"]), 4)}
            for kp in keypoints
        ]
        for l_idx, r_idx in swap_pairs:
            if l_idx < len(mirrored) and r_idx < len(mirrored):
                mirrored[l_idx], mirrored[r_idx] = mirrored[r_idx], mirrored[l_idx]
        return mirrored

    def recommend(
        self,
        landmarks: Any,
        category: str = "general",
        user_score: Optional[float] = None,
    ) -> dict[str, Any]:
        """Recommend the closest higher-scoring reference pose and return its keypoints."""
        if not self.references:
            self.load_references()

        if not self.references:
            raise RuntimeError(
                f"No reference poses available in {self.references_dir}."
            )

        cat = category.strip().lower()
        evaluator = self._get_evaluator()
        if user_score is None:
            user_score = float(evaluator.evaluate(landmarks, category=cat)["score"])

        # Prefer poses in the requested category when specific category is provided
        if cat not in {"", "general", "all"}:
            category_pool = [ref for ref in self.references if ref["category"] == cat]
            candidate_pool = category_pool if category_pool else list(self.references)
        else:
            candidate_pool = list(self.references)

        # Select only reference poses that score higher than the user's current pose
        higher_scoring = [
            ref for ref in candidate_pool if float(ref["pose_score"]) > float(user_score)
        ]

        # If user outscored the category subset, check across all references before falling back
        if not higher_scoring:
            higher_scoring = [
                ref for ref in self.references if float(ref["pose_score"]) > float(user_score)
            ]

        if higher_scoring:
            eligible_pool = higher_scoring
        else:
            eligible_pool = candidate_pool

        best_ref: Optional[dict[str, Any]] = None
        best_keypoints: list[dict[str, Any]] = []
        best_similarity = -1.0
        best_raw_similarity = 0.0
        best_score = -1.0

        # Detect if user has asymmetric arm styling (bent elbow / hand near hip/pocket)
        pts_u = _parse_landmarks(landmarks)
        sh_span = max(abs(pts_u[LEFT_SHOULDER]["x"] - pts_u[RIGHT_SHOULDER]["x"]), 1e-4)
        l_wrist_hip_dist = float(np.hypot(
            pts_u[LEFT_WRIST]["x"] - pts_u[LEFT_HIP]["x"],
            pts_u[LEFT_WRIST]["y"] - pts_u[LEFT_HIP]["y"],
        )) / sh_span
        r_wrist_hip_dist = float(np.hypot(
            pts_u[RIGHT_WRIST]["x"] - pts_u[RIGHT_HIP]["x"],
            pts_u[RIGHT_WRIST]["y"] - pts_u[RIGHT_HIP]["y"],
        )) / sh_span
        l_elbow_flare = abs(pts_u[LEFT_ELBOW]["x"] - pts_u[LEFT_WRIST]["x"]) / sh_span
        r_elbow_flare = abs(pts_u[RIGHT_ELBOW]["x"] - pts_u[RIGHT_WRIST]["x"]) / sh_span
        has_arm_styling = (
            abs(l_wrist_hip_dist - r_wrist_hip_dist) > 0.20
            or max(l_elbow_flare, r_elbow_flare) > 0.22
        )

        straight_arm_ids = {
            "portrait_classic_front",
            "portrait_headshot_angled",
            "casual_standing_relaxed",
            "professional_standing_confident",
        }
        styled_arm_ids = {
            "professional_one_hand_pocket",
            "casual_hands_in_pockets",
            "casual_leaning",
            "fashion_model_stance",
            "full_body_contrapposto",
        }

        for ref in eligible_pool:
            sim_orig = self._calculate_pose_similarity(landmarks, ref["keypoints"])
            mirrored_kps = self._mirror_keypoints(ref["keypoints"])
            sim_mir = self._calculate_pose_similarity(landmarks, mirrored_kps)

            if sim_mir > sim_orig + 0.01:
                similarity = sim_mir
                chosen_kps = mirrored_kps
            else:
                similarity = sim_orig
                chosen_kps = ref["keypoints"]

            ref_score = float(ref["pose_score"])
            adj = 0.0
            if ref["id"] in styled_arm_ids:
                adj += 0.06
            elif ref["id"] in straight_arm_ids:
                adj -= 0.06

            effective_sim = similarity + adj
            if (effective_sim > best_similarity + 1e-6) or (
                abs(effective_sim - best_similarity) <= 1e-6 and ref_score > best_score
            ):
                best_similarity = effective_sim
                best_raw_similarity = similarity
                best_score = ref_score
                best_ref = ref
                best_keypoints = chosen_kps

        assert best_ref is not None
        return {
            "recommended_pose": {
                "id": best_ref["id"],
                "name": best_ref["name"],
                "category": best_ref["category"],
                "description": best_ref["description"],
                "image_path": best_ref["image_path"],
                "pose_score": round(float(best_ref["pose_score"]), 1),
            },
            "similarity_score": round(float(best_raw_similarity), 4),
            "keypoints": best_keypoints,
            "user_score": round(float(user_score), 1),
        }
