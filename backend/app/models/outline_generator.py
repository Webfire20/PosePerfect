"""Full-body human contour outline generator for PosePerfect AI."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.interpolate import splev, splprep

from .body_model import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_FOOT_INDEX,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_THUMB,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_FOOT_INDEX,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_THUMB,
    RIGHT_WRIST,
    estimate_body_dimensions,
    get_limb_width,
    parse_keypoints,
)

# MediaPipe Pose skeletal connections (used when drawing the optional purple skeleton)
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)

# Purple palette matching PoseDetector (BGR)
PURPLE_CONNECTION_BGR: tuple[int, int, int] = (234, 51, 147)  # #9333EA
PURPLE_KEYPOINT_BGR: tuple[int, int, int] = (247, 85, 168)    # #A855F7
PURPLE_BORDER_BGR: tuple[int, int, int] = (168, 33, 107)      # #6B21A8


def _unit_vec(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Return unit vector, or fallback unit vector when length is near zero."""
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6 or not np.isfinite(norm):
        f_norm = float(np.linalg.norm(fallback))
        return fallback / max(f_norm, 1e-6)
    return vec / norm


def _is_usable(pt: Mapping[str, float], min_vis: float = 0.12) -> bool:
    """Return True if landmark has finite coordinates and exceeds visibility threshold."""
    return (
        pt.get("visibility", 1.0) >= min_vis
        and np.isfinite(pt["x"])
        and np.isfinite(pt["y"])
    )


class OutlineGenerator:
    """Generates clean, continuous full-body human contour outlines from MediaPipe keypoints."""

    def __init__(self, smoothing_points: int = 48) -> None:
        self.smoothing_points = max(16, int(smoothing_points))

    def generate_outline(
        self,
        keypoints: Any,
        image_width: int = 800,
        image_height: int = 1200,
        line_color: tuple[int, int, int] = (255, 255, 255),
        line_thickness: int = 3,
        bg_color: tuple[int, int, int] = (20, 20, 30),
    ) -> np.ndarray:
        """Generate a clean minimalistic full-body human contour outline on a dark canvas."""
        width = max(int(image_width), 1)
        height = max(int(image_height), 1)
        thickness = max(int(line_thickness), 3 if min(width, height) >= 600 else 2)

        parsed = parse_keypoints(keypoints)
        scaled = self._scale_keypoints_to_canvas(parsed, width, height)

        canvas = np.full((height, width, 3), bg_color, dtype=np.uint8)
        contours = self._build_body_contour(scaled, canvas.shape)

        if contours:
            cv2.drawContours(
                canvas,
                contours,
                contourIdx=-1,
                color=line_color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

        # Preserve foreground crossed-limb readability when an arm passes deeply across torso
        foreground_arcs = self._build_foreground_limb_arcs(scaled, canvas.shape)
        for arc in foreground_arcs:
            cv2.polylines(
                canvas,
                [arc],
                isClosed=False,
                color=line_color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

        return canvas

    def generate_overlay(
        self,
        original_image: np.ndarray,
        outline_keypoints: Any,
        original_landmarks: Any,
        show_skeleton: bool = True,
    ) -> np.ndarray:
        """Align a proposed outline to the user's pose and composite it over the original image."""
        base = self._ensure_bgr_image(original_image)
        height, width = base.shape[:2]

        composited = base.copy()

        # Optionally render the detected purple skeleton underneath the guide outline
        if show_skeleton and original_landmarks is not None:
            try:
                orig_parsed = parse_keypoints(original_landmarks)
                orig_scaled = self._scale_if_normalized(orig_parsed, width, height)
                skel_layer = self._draw_purple_skeleton(composited, orig_scaled)
                composited = cv2.addWeighted(skel_layer, 0.85, composited, 0.15, 0.0)
            except (ValueError, TypeError):
                pass

        aligned_keypoints = self._scale_and_align(
            outline_keypoints=outline_keypoints,
            target_landmarks=original_landmarks,
            target_image_shape=composited.shape,
        )

        contours = self._build_body_contour(aligned_keypoints, composited.shape)
        foreground_arcs = self._build_foreground_limb_arcs(aligned_keypoints, composited.shape)

        if not contours and not foreground_arcs:
            return composited

        min_dim = max(min(width, height), 1)
        outline_thickness = max(2, int(round(min_dim / 340.0)))

        # Draw soft teal-white outer halo + crisp white outline onto a copy so background stays intact
        halo_layer = composited.copy()
        line_layer = composited.copy()

        if contours:
            cv2.drawContours(
                halo_layer,
                contours,
                contourIdx=-1,
                color=(220, 210, 120),
                thickness=outline_thickness + 4,
                lineType=cv2.LINE_AA,
            )
            cv2.drawContours(
                line_layer,
                contours,
                contourIdx=-1,
                color=(255, 255, 255),
                thickness=outline_thickness,
                lineType=cv2.LINE_AA,
            )

        for arc in foreground_arcs:
            cv2.polylines(
                halo_layer,
                [arc],
                isClosed=False,
                color=(220, 210, 120),
                thickness=outline_thickness + 4,
                lineType=cv2.LINE_AA,
            )
            cv2.polylines(
                line_layer,
                [arc],
                isClosed=False,
                color=(255, 255, 255),
                thickness=outline_thickness,
                lineType=cv2.LINE_AA,
            )

        # Blend semi-transparent halo and crisp semi-transparent white contour
        blended = cv2.addWeighted(halo_layer, 0.30, composited, 0.70, 0.0)
        blended = cv2.addWeighted(line_layer, 0.78, blended, 0.22, 0.0)
        return blended

    def _build_body_contour(
        self,
        keypoints_scaled: Any,
        image_shape: tuple[int, ...],
    ) -> list[np.ndarray]:
        """Build unified, smooth body contour point arrays from scaled keypoints."""
        height, width = int(image_shape[0]), int(image_shape[1])
        pts = parse_keypoints(keypoints_scaled)
        body_dims = estimate_body_dimensions(pts)

        # Supersample at 2x for crisp subpixel contour extraction without raster jaggies
        max_dim = max(width, height)
        supersample = 2.0 if max_dim <= 1800 else max(1.0, 2400.0 / max_dim)
        mask_w = max(int(round(width * supersample)), 2)
        mask_h = max(int(round(height * supersample)), 2)

        ss_pts = self._transform_points(pts, scale=supersample)
        ss_dims = estimate_body_dimensions(ss_pts)

        mask = np.zeros((mask_h, mask_w), dtype=np.uint8)

        # 1. Torso (smooth Bezier chest, narrowed waist, outer hip flare, pelvic arch)
        torso_poly = self._build_torso_polygon(ss_pts, ss_dims)
        if torso_poly is not None and len(torso_poly) >= 3:
            cv2.fillPoly(mask, [np.round(torso_poly).astype(np.int32)], 255)

        # 2. Neck (trapezoidal Bezier curves connecting head bottom to shoulders)
        neck_poly = self._build_neck_polygon(ss_pts, ss_dims)
        if neck_poly is not None and len(neck_poly) >= 3:
            cv2.fillPoly(mask, [np.round(neck_poly).astype(np.int32)], 255)

        # 3. Head ellipse centered above nose (width ~= ear_dist * 1.3, height ~= width * 1.2)
        head_poly = self._build_head_ellipse_polygon(ss_pts, ss_dims)
        if head_poly is not None and len(head_poly) >= 3:
            cv2.fillPoly(mask, [np.round(head_poly).astype(np.int32)], 255)

        # 4. Arms (shoulder -> elbow -> wrist -> hand oval)
        for side in ("left", "right"):
            arm_poly = self._build_arm_polygon(ss_pts, ss_dims, side=side)
            if arm_poly is not None and len(arm_poly) >= 3:
                cv2.fillPoly(mask, [np.round(arm_poly).astype(np.int32)], 255)
            hand_poly = self._build_hand_polygon(ss_pts, ss_dims, side=side)
            if hand_poly is not None and len(hand_poly) >= 3:
                cv2.fillPoly(mask, [np.round(hand_poly).astype(np.int32)], 255)

        # 5. Legs (hip -> knee -> ankle -> elongated foot oval)
        for side in ("left", "right"):
            leg_poly = self._build_leg_polygon(ss_pts, ss_dims, side=side)
            if leg_poly is not None and len(leg_poly) >= 3:
                cv2.fillPoly(mask, [np.round(leg_poly).astype(np.int32)], 255)
            foot_poly = self._build_foot_polygon(ss_pts, ss_dims, side=side)
            if foot_poly is not None and len(foot_poly) >= 3:
                cv2.fillPoly(mask, [np.round(foot_poly).astype(np.int32)], 255)

        # Minimal sub-pixel smoothing to remove 1px raster steps while keeping sharp anatomical corners
        blur_sigma = 0.65
        smoothed_mask = cv2.GaussianBlur(mask, (3, 3), sigmaX=blur_sigma, sigmaY=blur_sigma)
        _, binary = cv2.threshold(smoothed_mask, 127, 255, cv2.THRESH_BINARY)

        raw_contours, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not raw_contours:
            return []

        min_area = max(20.0, 0.025 * ss_dims["head_width"] * ss_dims["head_height"])
        clean_contours: list[np.ndarray] = []

        for cnt in raw_contours:
            if cv2.contourArea(cnt) < min_area:
                continue
            pts_1x = cnt.reshape(-1, 2).astype(np.float64) / supersample
            smoothed = self._smooth_closed_contour(pts_1x)
            if len(smoothed) >= 3:
                smoothed[:, 0] = np.clip(smoothed[:, 0], 0.0, float(width - 1))
                smoothed[:, 1] = np.clip(smoothed[:, 1], 0.0, float(height - 1))
                clean_contours.append(np.round(smoothed).astype(np.int32).reshape(-1, 1, 2))

        # Sort largest outer contour first
        clean_contours.sort(key=cv2.contourArea, reverse=True)
        return clean_contours

    def _draw_smooth_limb(
        self,
        img: np.ndarray,
        joint_points: Sequence[Sequence[float]],
        widths: Sequence[float] | float,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        """Draw a tapered limb outline along joint_points using smooth offset Bezier curves."""
        poly = self._build_limb_polygon(joint_points, widths)
        if poly is None or len(poly) < 3:
            return
        contour = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            img,
            [contour],
            isClosed=True,
            color=color,
            thickness=max(int(thickness), 1),
            lineType=cv2.LINE_AA,
        )

    def _create_bezier_curve(
        self,
        points: Sequence[Sequence[float]] | np.ndarray,
        num_points: int = 50,
    ) -> np.ndarray:
        """Evaluate a smooth Bezier curve across control points using De Casteljau's algorithm."""
        ctrl = np.asarray(points, dtype=np.float64)
        if ctrl.ndim == 1:
            ctrl = ctrl.reshape(1, -1)
        if ctrl.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)

        n_out = max(int(num_points), 2)
        if ctrl.shape[0] == 1:
            return np.repeat(ctrl[:, :2], n_out, axis=0)

        t = np.linspace(0.0, 1.0, n_out, dtype=np.float64)[:, None, None]
        work = np.broadcast_to(ctrl[:, :2][None, :, :], (n_out, ctrl.shape[0], 2)).copy()
        while work.shape[1] > 1:
            work = (1.0 - t) * work[:, :-1, :] + t * work[:, 1:, :]
        return work[:, 0, :]

    def _scale_and_align(
        self,
        outline_keypoints: Any,
        target_landmarks: Any,
        target_image_shape: tuple[int, ...],
    ) -> list[dict[str, float]]:
        """Scale and position outline_keypoints to align with target_landmarks in target_image_shape."""
        height, width = int(target_image_shape[0]), int(target_image_shape[1])
        ref_pts = parse_keypoints(outline_keypoints)
        ref_scaled = self._scale_if_normalized(ref_pts, width, height)

        if target_landmarks is None:
            return ref_scaled

        try:
            tgt_pts = parse_keypoints(target_landmarks)
        except (ValueError, TypeError):
            return ref_scaled

        tgt_scaled = self._scale_if_normalized(tgt_pts, width, height)

        ref_xy = np.array([[p["x"], p["y"]] for p in ref_scaled], dtype=np.float64)
        tgt_xy = np.array([[p["x"], p["y"]] for p in tgt_scaled], dtype=np.float64)

        has_ref_sh = _is_usable(ref_scaled[LEFT_SHOULDER]) and _is_usable(ref_scaled[RIGHT_SHOULDER])
        has_tgt_sh = _is_usable(tgt_scaled[LEFT_SHOULDER]) and _is_usable(tgt_scaled[RIGHT_SHOULDER])

        if not (has_ref_sh and has_tgt_sh):
            return ref_scaled

        ref_sh_mid = 0.5 * (ref_xy[LEFT_SHOULDER] + ref_xy[RIGHT_SHOULDER])
        tgt_sh_mid = 0.5 * (tgt_xy[LEFT_SHOULDER] + tgt_xy[RIGHT_SHOULDER])

        ref_sh_w = float(np.linalg.norm(ref_xy[LEFT_SHOULDER] - ref_xy[RIGHT_SHOULDER]))
        tgt_sh_w = float(np.linalg.norm(tgt_xy[LEFT_SHOULDER] - tgt_xy[RIGHT_SHOULDER]))

        has_ref_hip = _is_usable(ref_scaled[LEFT_HIP]) and _is_usable(ref_scaled[RIGHT_HIP])
        has_tgt_hip = _is_usable(tgt_scaled[LEFT_HIP]) and _is_usable(tgt_scaled[RIGHT_HIP])

        if has_ref_hip and has_tgt_hip:
            ref_hip_mid = 0.5 * (ref_xy[LEFT_HIP] + ref_xy[RIGHT_HIP])
            tgt_hip_mid = 0.5 * (tgt_xy[LEFT_HIP] + tgt_xy[RIGHT_HIP])
            ref_torso = float(np.linalg.norm(ref_sh_mid - ref_hip_mid))
            tgt_torso = float(np.linalg.norm(tgt_sh_mid - tgt_hip_mid))

            # Combine torso proportion and shoulder span while resisting side-view foreshortening
            ref_prop = max(ref_torso, 1.15 * ref_sh_w, 1e-4)
            tgt_prop = max(tgt_torso, 1.15 * tgt_sh_w, 1e-4)
            if ref_sh_w > 0.35 * ref_torso and tgt_sh_w > 0.35 * tgt_torso and ref_torso > 1e-4:
                scale = 0.70 * (tgt_torso / ref_torso) + 0.30 * (tgt_sh_w / ref_sh_w)
            else:
                scale = tgt_prop / ref_prop
        else:
            scale = tgt_sh_w / max(ref_sh_w, 1e-4)

        scale = float(np.clip(scale, 0.15, 6.0))
        aligned_xy = (ref_xy - ref_sh_mid) * scale + tgt_sh_mid

        aligned: list[dict[str, float]] = []
        for idx, pt in enumerate(ref_scaled):
            aligned.append(
                {
                    "index": float(pt.get("index", idx)),
                    "x": float(aligned_xy[idx, 0]),
                    "y": float(aligned_xy[idx, 1]),
                    "z": float(pt.get("z", 0.0)) * scale,
                    "visibility": float(pt.get("visibility", 1.0)),
                }
            )
        return aligned

    # ------------------------------------------------------------------
    # Internal anatomical geometry builders
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_bgr_image(image: np.ndarray) -> np.ndarray:
        """Convert input array to a writable 3-channel BGR uint8 image."""
        arr = np.asarray(image)
        if arr.ndim == 2:
            return cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_GRAY2BGR)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_BGRA2BGR)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return arr.astype(np.uint8, copy=True)
        raise ValueError(f"Unsupported image shape for overlay: {arr.shape}")

    @staticmethod
    def _scale_if_normalized(
        pts: list[dict[str, float]],
        width: int,
        height: int,
    ) -> list[dict[str, float]]:
        """Scale keypoints to pixel space if they appear normalized in [0, 1]."""
        valid_vals = [
            max(abs(p["x"]), abs(p["y"]))
            for p in pts
            if _is_usable(p, min_vis=0.05)
        ]
        max_coord = max(valid_vals) if valid_vals else 0.0
        is_normalized = max_coord <= 2.0

        sx = float(width) if is_normalized else 1.0
        sy = float(height) if is_normalized else 1.0
        scaled: list[dict[str, float]] = []
        for p in pts:
            scaled.append(
                {
                    "index": p["index"],
                    "x": p["x"] * sx,
                    "y": p["y"] * sy,
                    "z": p["z"] * sx,
                    "visibility": p["visibility"],
                }
            )
        return scaled

    @staticmethod
    def _transform_points(
        pts: list[dict[str, float]],
        scale: float = 1.0,
    ) -> list[dict[str, float]]:
        """Multiply coordinates by a uniform scale factor."""
        return [
            {
                "index": p["index"],
                "x": p["x"] * scale,
                "y": p["y"] * scale,
                "z": p["z"] * scale,
                "visibility": p["visibility"],
            }
            for p in pts
        ]

    def _scale_keypoints_to_canvas(
        self,
        pts: list[dict[str, float]],
        width: int,
        height: int,
    ) -> list[dict[str, float]]:
        """Scale normalized keypoints to canvas dimensions, gently padding if limbs clip edges."""
        scaled = self._scale_if_normalized(pts, width, height)
        dims = estimate_body_dimensions(scaled)

        valid_xy = np.array(
            [[p["x"], p["y"]] for p in scaled if _is_usable(p, min_vis=0.1)],
            dtype=np.float64,
        )
        if len(valid_xy) == 0:
            return scaled

        head_pad = 0.72 * dims["head_height"]
        limb_pad = 1.5 * dims["arm_width_shoulder"]
        min_x = float(np.min(valid_xy[:, 0])) - limb_pad
        max_x = float(np.max(valid_xy[:, 0])) + limb_pad
        min_y = float(np.min(valid_xy[:, 1])) - head_pad
        max_y = float(np.max(valid_xy[:, 1])) + 0.55 * dims["foot_length"]

        margin = 0.03 * min(width, height)
        if (
            min_x < margin
            or max_x > width - margin
            or min_y < margin
            or max_y > height - margin
        ):
            span_x = max(max_x - min_x, 1.0)
            span_y = max(max_y - min_y, 1.0)
            avail_w = max(width - 2.0 * margin, 1.0)
            avail_h = max(height - 2.0 * margin, 1.0)
            fit_scale = min(avail_w / span_x, avail_h / span_y, 1.0)
            if fit_scale < 0.999:
                cx = 0.5 * (min_x + max_x)
                cy = 0.5 * (min_y + max_y)
                target_cx = 0.5 * width
                target_cy = 0.5 * height
                fitted: list[dict[str, float]] = []
                for p in scaled:
                    fitted.append(
                        {
                            "index": p["index"],
                            "x": (p["x"] - cx) * fit_scale + target_cx,
                            "y": (p["y"] - cy) * fit_scale + target_cy,
                            "z": p["z"] * fit_scale,
                            "visibility": p["visibility"],
                        }
                    )
                return fitted
        return scaled

    @staticmethod
    def _head_frame(
        pts: list[dict[str, float]],
        dims: dict[str, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Compute head center, up-axis, right-axis, width, and height."""
        sh_l = np.array([pts[LEFT_SHOULDER]["x"], pts[LEFT_SHOULDER]["y"]], dtype=np.float64)
        sh_r = np.array([pts[RIGHT_SHOULDER]["x"], pts[RIGHT_SHOULDER]["y"]], dtype=np.float64)
        sh_mid = 0.5 * (sh_l + sh_r)

        has_ears = _is_usable(pts[LEFT_EAR]) and _is_usable(pts[RIGHT_EAR])
        has_eyes = _is_usable(pts[LEFT_EYE]) and _is_usable(pts[RIGHT_EYE])

        # Determine upward head orientation
        if _is_usable(pts[NOSE]):
            nose = np.array([pts[NOSE]["x"], pts[NOSE]["y"]], dtype=np.float64)
        else:
            nose = sh_mid + np.array([0.0, -dims["neck_length"] - 0.5 * dims["head_height"]])

        default_up = _unit_vec(nose - sh_mid, np.array([0.0, -1.0], dtype=np.float64))

        if has_ears:
            ear_l = np.array([pts[LEFT_EAR]["x"], pts[LEFT_EAR]["y"]], dtype=np.float64)
            ear_r = np.array([pts[RIGHT_EAR]["x"], pts[RIGHT_EAR]["y"]], dtype=np.float64)
            ear_vec = ear_l - ear_r
            if float(np.linalg.norm(ear_vec)) > 0.25 * dims["head_width"]:
                lat = _unit_vec(ear_vec, np.array([1.0, 0.0], dtype=np.float64))
                # Rotate 90 deg counter-clockwise in screen coords (x right, y down) for upward vector
                up_cand = np.array([lat[1], -lat[0]], dtype=np.float64)
                if float(np.dot(up_cand, default_up)) < 0.0:
                    up_cand = -up_cand
                head_up = _unit_vec(0.65 * up_cand + 0.35 * default_up, default_up)
            else:
                head_up = default_up
        elif has_eyes:
            eye_l = np.array([pts[LEFT_EYE]["x"], pts[LEFT_EYE]["y"]], dtype=np.float64)
            eye_r = np.array([pts[RIGHT_EYE]["x"], pts[RIGHT_EYE]["y"]], dtype=np.float64)
            lat = _unit_vec(eye_l - eye_r, np.array([1.0, 0.0], dtype=np.float64))
            up_cand = np.array([lat[1], -lat[0]], dtype=np.float64)
            if float(np.dot(up_cand, default_up)) < 0.0:
                up_cand = -up_cand
            head_up = _unit_vec(0.65 * up_cand + 0.35 * default_up, default_up)
        else:
            head_up = default_up

        head_right = np.array([-head_up[1], head_up[0]], dtype=np.float64)
        head_w = dims["head_width"]
        head_h = dims["head_height"]

        # Place ellipse center slightly above the nose landmark (near eye bridge)
        if has_eyes and _is_usable(pts[NOSE]):
            eyes_mid = 0.5 * (
                np.array([pts[LEFT_EYE]["x"], pts[LEFT_EYE]["y"]], dtype=np.float64)
                + np.array([pts[RIGHT_EYE]["x"], pts[RIGHT_EYE]["y"]], dtype=np.float64)
            )
            head_center = 0.65 * (nose + head_up * (0.10 * head_h)) + 0.35 * eyes_mid
        else:
            head_center = nose + head_up * (0.12 * head_h)

        return head_center, head_up, head_right, head_w, head_h

    def _build_head_ellipse_polygon(
        self,
        pts: list[dict[str, float]],
        dims: dict[str, float],
        num_points: int = 64,
    ) -> np.ndarray | None:
        """Sample a rotated head ellipse centered slightly above the nose landmark."""
        if not (_is_usable(pts[NOSE]) or _is_usable(pts[LEFT_SHOULDER])):
            return None

        center, head_up, head_right, head_w, head_h = self._head_frame(pts, dims)
        rx = 0.5 * head_w
        ry = 0.5 * head_h

        angles = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
        cos_a = np.cos(angles)[:, None]
        sin_a = np.sin(angles)[:, None]
        poly = center[None, :] + (cos_a * rx) * head_right[None, :] - (sin_a * ry) * head_up[None, :]
        return poly

    def _build_neck_polygon(
        self,
        pts: list[dict[str, float]],
        dims: dict[str, float],
    ) -> np.ndarray | None:
        """Build trapezoidal Bezier neck connecting lower head ellipse smoothly to shoulders."""
        if not (_is_usable(pts[LEFT_SHOULDER]) and _is_usable(pts[RIGHT_SHOULDER])):
            return None

        sh_l = np.array([pts[LEFT_SHOULDER]["x"], pts[LEFT_SHOULDER]["y"]], dtype=np.float64)
        sh_r = np.array([pts[RIGHT_SHOULDER]["x"], pts[RIGHT_SHOULDER]["y"]], dtype=np.float64)
        sh_mid = 0.5 * (sh_l + sh_r)

        head_center, head_up, head_right, head_w, head_h = self._head_frame(pts, dims)
        head_down = -head_up

        # Determine shoulder lateral axis aligned with head_right
        sh_lat_vec = sh_l - sh_r
        if float(np.linalg.norm(sh_lat_vec)) > 0.25 * dims["effective_shoulder_width"]:
            sh_lat = _unit_vec(sh_lat_vec, head_right)
            if float(np.dot(sh_lat, head_right)) < 0.0:
                sh_lat = -sh_lat
        else:
            sh_lat = head_right

        neck_top_half = 0.27 * head_w
        neck_base_half = 0.36 * head_w
        sh_dist = float(np.linalg.norm(sh_l - sh_r))

        # Anchor inside lower head and flare smoothly outward directly to the shoulders
        top_center = head_center + head_down * (0.34 * head_h)
        mid_center = 0.45 * top_center + 0.55 * (sh_mid - head_down * (0.10 * dims["torso_height"]))
        base_center = sh_mid - head_down * (0.08 * dims["torso_height"])
        chest_sink = sh_mid + head_down * (0.06 * dims["torso_height"])

        left_top = top_center + head_right * neck_top_half
        left_mid = mid_center + sh_lat * (1.02 * neck_top_half)
        left_base = base_center + sh_lat * neck_base_half
        left_trap = chest_sink + sh_lat * max(0.52 * sh_dist, neck_base_half * 1.45)

        right_top = top_center - head_right * neck_top_half
        right_mid = mid_center - sh_lat * (1.02 * neck_top_half)
        right_base = base_center - sh_lat * neck_base_half
        right_trap = chest_sink - sh_lat * max(0.52 * sh_dist, neck_base_half * 1.45)

        left_curve = self._create_bezier_curve([left_top, left_mid, left_base, left_trap], num_points=24)
        right_curve = self._create_bezier_curve([right_trap, right_base, right_mid, right_top], num_points=24)

        return np.vstack([left_curve, right_curve])

    def _build_torso_polygon(
        self,
        pts: list[dict[str, float]],
        dims: dict[str, float],
    ) -> np.ndarray | None:
        """Build anatomical torso contour with ribcage, waist narrowing, and hip flare."""
        if not (_is_usable(pts[LEFT_SHOULDER]) and _is_usable(pts[RIGHT_SHOULDER])):
            return None

        sh_l = np.array([pts[LEFT_SHOULDER]["x"], pts[LEFT_SHOULDER]["y"]], dtype=np.float64)
        sh_r = np.array([pts[RIGHT_SHOULDER]["x"], pts[RIGHT_SHOULDER]["y"]], dtype=np.float64)
        sh_mid = 0.5 * (sh_l + sh_r)

        has_hips = _is_usable(pts[LEFT_HIP]) and _is_usable(pts[RIGHT_HIP])
        if has_hips:
            hip_l = np.array([pts[LEFT_HIP]["x"], pts[LEFT_HIP]["y"]], dtype=np.float64)
            hip_r = np.array([pts[RIGHT_HIP]["x"], pts[RIGHT_HIP]["y"]], dtype=np.float64)
            hip_mid = 0.5 * (hip_l + hip_r)
        else:
            # Portrait fallback: synthesize lower torso below shoulders
            torso_down_fb = np.array([0.0, 1.0], dtype=np.float64)
            half_w = 0.5 * dims["effective_shoulder_width"]
            lat_fb = _unit_vec(sh_l - sh_r, np.array([1.0, 0.0], dtype=np.float64))
            hip_mid = sh_mid + torso_down_fb * dims["torso_height"]
            hip_l = hip_mid + lat_fb * (0.65 * half_w)
            hip_r = hip_mid - lat_fb * (0.65 * half_w)

        spine_down = _unit_vec(hip_mid - sh_mid, np.array([0.0, 1.0], dtype=np.float64))
        spine_up = -spine_down
        torso_len = max(float(np.linalg.norm(hip_mid - sh_mid)), dims["torso_height"] * 0.5)

        # Lateral axes perpendicular to spine
        perp = np.array([-spine_down[1], spine_down[0]], dtype=np.float64)
        if float(np.dot(sh_l - sh_mid, perp)) < 0.0:
            perp = -perp
        out_l = perp
        out_r = -perp

        # Measure true projected lateral spreads on left/right sides (with side-view anatomical floor)
        min_sh_half = 0.24 * dims["torso_height"]
        min_hip_half = 0.21 * dims["torso_height"]

        sh_half_l = max(abs(float(np.dot(sh_l - sh_mid, out_l))), min_sh_half)
        sh_half_r = max(abs(float(np.dot(sh_r - sh_mid, out_r))), min_sh_half)

        hip_half_l = max(abs(float(np.dot(hip_l - hip_mid, out_l))), min_hip_half)
        hip_half_r = max(abs(float(np.dot(hip_r - hip_mid, out_r))), min_hip_half)

        r_sh_arm = dims["arm_width_shoulder"]
        r_hip_leg = dims["leg_width_hip"]

        # Preserve natural contrapposto shoulder and hip tilt while preventing foldovers
        tilt_bound = 0.22 * torso_len
        sh_tilt_l = float(np.clip(np.dot(sh_l - sh_mid, spine_down), -tilt_bound, tilt_bound))
        sh_tilt_r = float(np.clip(np.dot(sh_r - sh_mid, spine_down), -tilt_bound, tilt_bound))
        hip_tilt_l = float(np.clip(np.dot(hip_l - hip_mid, spine_down), -tilt_bound, tilt_bound))
        hip_tilt_r = float(np.clip(np.dot(hip_r - hip_mid, spine_down), -tilt_bound, tilt_bound))

        # Anatomical lateral profiles along spine: shoulder -> ribcage -> waist -> outer hip
        sh_anchor_l = (
            sh_mid
            + out_l * (sh_half_l + 0.12 * r_sh_arm)
            + spine_down * sh_tilt_l
            + spine_down * (0.05 * r_sh_arm)
        )
        sh_anchor_r = (
            sh_mid
            + out_r * (sh_half_r + 0.12 * r_sh_arm)
            + spine_down * sh_tilt_r
            + spine_down * (0.05 * r_sh_arm)
        )

        rib_center = sh_mid + spine_down * (0.26 * torso_len)
        rib_half_l = max(0.68 * sh_half_l, 0.25 * torso_len)
        rib_half_r = max(0.68 * sh_half_r, 0.25 * torso_len)
        rib_l = rib_center + out_l * rib_half_l + spine_down * (0.5 * sh_tilt_l)
        rib_r = rib_center + out_r * rib_half_r + spine_down * (0.5 * sh_tilt_r)

        waist_center = sh_mid + spine_down * (0.62 * torso_len)
        waist_half_l = max(0.55 * sh_half_l, 0.21 * torso_len)
        waist_half_r = max(0.55 * sh_half_r, 0.21 * torso_len)
        waist_l = waist_center + out_l * waist_half_l + spine_down * (0.3 * hip_tilt_l)
        waist_r = waist_center + out_r * waist_half_r + spine_down * (0.3 * hip_tilt_r)

        pelvis_half_l = hip_half_l + 0.45 * r_hip_leg
        pelvis_half_r = hip_half_r + 0.45 * r_hip_leg
        hip_out_l = hip_mid + out_l * pelvis_half_l + spine_down * hip_tilt_l
        hip_out_r = hip_mid + out_r * pelvis_half_r + spine_down * hip_tilt_r

        # Smooth pelvic floor curve connecting left hip to right hip
        groin_mid = hip_mid + spine_down * (0.68 * r_hip_leg)
        pelvis_l_ctrl = hip_mid + out_l * (0.52 * pelvis_half_l) + spine_down * (0.64 * r_hip_leg)
        pelvis_r_ctrl = hip_mid + out_r * (0.52 * pelvis_half_r) + spine_down * (0.64 * r_hip_leg)

        # Natural sloped trapezius/clavicle bridge (higher in center than outer shoulders)
        clavicle_mid = sh_mid + spine_up * (0.14 * torso_len)

        left_side = self._create_bezier_curve(
            [sh_anchor_l, rib_l, waist_l, hip_out_l],
            num_points=28,
        )
        bottom_curve = self._create_bezier_curve(
            [hip_out_l, pelvis_l_ctrl, groin_mid, pelvis_r_ctrl, hip_out_r],
            num_points=24,
        )
        right_side = self._create_bezier_curve(
            [hip_out_r, waist_r, rib_r, sh_anchor_r],
            num_points=28,
        )
        top_curve = self._create_bezier_curve(
            [sh_anchor_r, clavicle_mid, sh_anchor_l],
            num_points=16,
        )

        return np.vstack([left_side, bottom_curve[1:], right_side[1:], top_curve[1:-1]])

    def _build_arm_polygon(
        self,
        pts: list[dict[str, float]],
        dims: dict[str, float],
        side: str,
    ) -> np.ndarray | None:
        """Build tapered arm tube from shoulder through elbow to wrist."""
        if side == "left":
            sh_i, el_i, wr_i = LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
        else:
            sh_i, el_i, wr_i = RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST

        if not (_is_usable(pts[sh_i]) and _is_usable(pts[el_i]) and _is_usable(pts[wr_i])):
            return None

        p_sh = np.array([pts[sh_i]["x"], pts[sh_i]["y"]], dtype=np.float64)
        p_el = np.array([pts[el_i]["x"], pts[el_i]["y"]], dtype=np.float64)
        p_wr = np.array([pts[wr_i]["x"], pts[wr_i]["y"]], dtype=np.float64)

        w_sh = get_limb_width(sh_i, el_i, 0.0, dims)
        w_bi = get_limb_width(sh_i, el_i, 0.40, dims)
        w_el = get_limb_width(sh_i, el_i, 1.0, dims)
        w_fa = get_limb_width(el_i, wr_i, 0.28, dims)
        w_wr = get_limb_width(el_i, wr_i, 1.0, dims)

        # Include subtle intermediate muscle control stations for organic arm contour
        p_bi = 0.60 * p_sh + 0.40 * p_el
        p_fa = 0.72 * p_el + 0.28 * p_wr

        return self._build_limb_polygon(
            joint_points=[p_sh, p_bi, p_el, p_fa, p_wr],
            widths=[w_sh, w_bi, w_el, w_fa, w_wr],
        )

    def _build_hand_polygon(
        self,
        pts: list[dict[str, float]],
        dims: dict[str, float],
        side: str,
    ) -> np.ndarray | None:
        """Build a small oval hand extending naturally from the wrist landmark."""
        if side == "left":
            el_i, wr_i, idx_i, pnk_i, thm_i = (
                LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB
            )
        else:
            el_i, wr_i, idx_i, pnk_i, thm_i = (
                RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB
            )

        if not _is_usable(pts[wr_i]):
            return None

        p_wr = np.array([pts[wr_i]["x"], pts[wr_i]["y"]], dtype=np.float64)
        forearm_dir = (
            _unit_vec(
                p_wr - np.array([pts[el_i]["x"], pts[el_i]["y"]], dtype=np.float64),
                np.array([0.0, 1.0], dtype=np.float64),
            )
            if _is_usable(pts[el_i])
            else np.array([0.0, 1.0], dtype=np.float64)
        )

        finger_pts: list[np.ndarray] = []
        for f_i in (idx_i, pnk_i):
            if _is_usable(pts[f_i]):
                finger_pts.append(np.array([pts[f_i]["x"], pts[f_i]["y"]], dtype=np.float64))

        if finger_pts:
            finger_mid = np.mean(finger_pts, axis=0)
            raw_vec = finger_mid - p_wr
            raw_len = float(np.linalg.norm(raw_vec))
            if raw_len > 0.25 * dims["arm_width_wrist"]:
                hand_dir = _unit_vec(raw_vec, forearm_dir)
                hand_len = float(
                    np.clip(
                        raw_len * 1.25,
                        0.72 * dims["hand_length"],
                        1.35 * dims["hand_length"],
                    )
                )
            else:
                hand_dir = forearm_dir
                hand_len = dims["hand_length"]
        else:
            hand_dir = forearm_dir
            hand_len = dims["hand_length"]

        hand_perp = np.array([-hand_dir[1], hand_dir[0]], dtype=np.float64)
        center = p_wr + hand_dir * (0.42 * hand_len)
        rx = 0.55 * hand_len
        ry = 0.50 * dims["hand_width"]

        # Blend slightly toward thumb side if visible for subtle natural silhouette
        if _is_usable(pts[thm_i]):
            p_thm = np.array([pts[thm_i]["x"], pts[thm_i]["y"]], dtype=np.float64)
            side_offset = float(np.dot(p_thm - p_wr, hand_perp))
            center = center + hand_perp * np.clip(0.12 * side_offset, -0.18 * ry, 0.18 * ry)

        angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        return (
            center[None, :]
            + (np.cos(angles)[:, None] * rx) * hand_dir[None, :]
            + (np.sin(angles)[:, None] * ry) * hand_perp[None, :]
        )

    def _build_leg_polygon(
        self,
        pts: list[dict[str, float]],
        dims: dict[str, float],
        side: str,
    ) -> np.ndarray | None:
        """Build tapered leg tube from hip through knee to ankle with natural calf contour."""
        if side == "left":
            hip_i, kn_i, an_i = LEFT_HIP, LEFT_KNEE, LEFT_ANKLE
        else:
            hip_i, kn_i, an_i = RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE

        if not (_is_usable(pts[hip_i]) and _is_usable(pts[kn_i]) and _is_usable(pts[an_i])):
            return None

        p_hip = np.array([pts[hip_i]["x"], pts[hip_i]["y"]], dtype=np.float64)
        p_kn = np.array([pts[kn_i]["x"], pts[kn_i]["y"]], dtype=np.float64)
        p_an = np.array([pts[an_i]["x"], pts[an_i]["y"]], dtype=np.float64)

        w_hip = get_limb_width(hip_i, kn_i, 0.0, dims)
        w_thigh = get_limb_width(hip_i, kn_i, 0.28, dims)
        w_knee = get_limb_width(hip_i, kn_i, 1.0, dims)
        w_calf = get_limb_width(kn_i, an_i, 0.32, dims)
        w_ankle = get_limb_width(kn_i, an_i, 1.0, dims)

        p_thigh = 0.72 * p_hip + 0.28 * p_kn
        p_calf = 0.68 * p_kn + 0.32 * p_an

        return self._build_limb_polygon(
            joint_points=[p_hip, p_thigh, p_kn, p_calf, p_an],
            widths=[w_hip, w_thigh, w_knee, w_calf, w_ankle],
        )

    def _build_foot_polygon(
        self,
        pts: list[dict[str, float]],
        dims: dict[str, float],
        side: str,
    ) -> np.ndarray | None:
        """Build a sharp, natural foot profile (flat sole, curved instep, tapered toe)."""
        if side == "left":
            kn_i, an_i, hl_i, ft_i = LEFT_KNEE, LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX
        else:
            kn_i, an_i, hl_i, ft_i = RIGHT_KNEE, RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX

        if not _is_usable(pts[an_i]):
            return None

        p_an = np.array([pts[an_i]["x"], pts[an_i]["y"]], dtype=np.float64)
        shin_dir = (
            _unit_vec(
                p_an - np.array([pts[kn_i]["x"], pts[kn_i]["y"]], dtype=np.float64),
                np.array([0.0, 1.0], dtype=np.float64),
            )
            if _is_usable(pts[kn_i])
            else np.array([0.0, 1.0], dtype=np.float64)
        )

        # Outward horizontal direction for natural stance (left foot points slightly left, right slightly right)
        out_sign = 1.0 if side == "left" else -1.0
        ankle_w = dims["leg_width_ankle"]
        foot_h = max(0.85 * ankle_w, 0.34 * dims["foot_width"])

        # Heel base right below ankle
        if _is_usable(pts[hl_i]):
            p_hl = np.array([pts[hl_i]["x"], pts[hl_i]["y"]], dtype=np.float64)
            if float(np.linalg.norm(p_hl - p_an)) <= 0.45 * dims["shin_length"]:
                heel_bottom = p_hl + np.array([0.0, 0.35 * foot_h])
            else:
                heel_bottom = p_an + shin_dir * (0.9 * foot_h)
        else:
            heel_bottom = p_an + shin_dir * (0.9 * foot_h)

        # Determine toe tip with natural outward flare when foreshortened
        default_toe_vec = np.array([out_sign * 0.85, 0.25], dtype=np.float64)
        if _is_usable(pts[ft_i]):
            p_ft = np.array([pts[ft_i]["x"], pts[ft_i]["y"]], dtype=np.float64)
            raw_vec = p_ft - heel_bottom
            horiz = abs(float(raw_vec[0]))
            if horiz < 0.55 * dims["foot_length"]:
                # Front-facing foreshortened foot: project a crisp outward foot profile
                toe_dir = _unit_vec(
                    np.array([out_sign * max(horiz, 0.55 * dims["foot_length"]), 0.14 * dims["foot_length"]]),
                    default_toe_vec,
                )
                foot_len = 0.58 * dims["foot_length"]
            else:
                toe_dir = _unit_vec(raw_vec, default_toe_vec)
                foot_len = float(np.clip(np.linalg.norm(raw_vec), 0.55 * dims["foot_length"], 1.05 * dims["foot_length"]))
        else:
            toe_dir = _unit_vec(default_toe_vec, np.array([out_sign, 0.0]))
            foot_len = 0.58 * dims["foot_length"]

        up_dir = np.array([0.0, -1.0], dtype=np.float64)
        back_dir = -np.array([toe_dir[0], 0.0])
        if float(np.linalg.norm(back_dir)) < 1e-4:
            back_dir = np.array([-out_sign, 0.0])
        else:
            back_dir = back_dir / float(np.linalg.norm(back_dir))

        sole_start = heel_bottom + back_dir * (0.35 * ankle_w)
        heel_back = sole_start + up_dir * (0.65 * foot_h)
        ankle_front = p_an - back_dir * (0.48 * ankle_w)
        instep_mid = heel_bottom + toe_dir * (0.55 * foot_len) + up_dir * (0.55 * foot_h)
        toe_tip = heel_bottom + toe_dir * foot_len
        sole_mid = heel_bottom + toe_dir * (0.52 * foot_len)

        return np.array(
            [
                p_an + back_dir * (0.48 * ankle_w),
                heel_back,
                sole_start,
                sole_mid,
                toe_tip,
                toe_tip + up_dir * (0.32 * foot_h),
                instep_mid,
                ankle_front,
            ],
            dtype=np.float64,
        )

    def _build_limb_polygon(
        self,
        joint_points: Sequence[Sequence[float]],
        widths: Sequence[float] | float,
    ) -> np.ndarray | None:
        """Build a closed smooth tapered tube polygon around a chain of limb joints."""
        joints = np.asarray(joint_points, dtype=np.float64)
        if joints.ndim != 2 or joints.shape[0] < 2 or joints.shape[1] < 2:
            return None
        joints = joints[:, :2]

        # Collapse near-identical consecutive joints so tangent math stays well-conditioned
        filtered_joints = [joints[0]]
        if np.ndim(widths) == 0:
            raw_widths = [float(widths)] * len(joints)
        else:
            w_arr = [float(w) for w in widths]
            if len(w_arr) == len(joints):
                raw_widths = w_arr
            else:
                raw_widths = list(
                    np.interp(
                        np.linspace(0.0, 1.0, len(joints)),
                        np.linspace(0.0, 1.0, len(w_arr)),
                        w_arr,
                    )
                )
        filtered_widths = [max(raw_widths[0], 0.5)]

        for idx in range(1, len(joints)):
            if float(np.linalg.norm(joints[idx] - filtered_joints[-1])) > 1e-3:
                filtered_joints.append(joints[idx])
                filtered_widths.append(max(raw_widths[idx], 0.5))

        if len(filtered_joints) < 2:
            return None

        pts = np.asarray(filtered_joints, dtype=np.float64)
        w_vals = np.asarray(filtered_widths, dtype=np.float64)
        n = len(pts)

        # Segment tangents and left-hand unit normals
        seg_tangents = np.zeros((n - 1, 2), dtype=np.float64)
        seg_normals = np.zeros((n - 1, 2), dtype=np.float64)
        for i in range(n - 1):
            t_vec = _unit_vec(pts[i + 1] - pts[i], np.array([0.0, 1.0], dtype=np.float64))
            seg_tangents[i] = t_vec
            seg_normals[i] = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)

        left_offsets = np.zeros((n, 2), dtype=np.float64)
        right_offsets = np.zeros((n, 2), dtype=np.float64)

        for i in range(n):
            if i == 0:
                nrm = seg_normals[0]
                scale = 1.0
            elif i == n - 1:
                nrm = seg_normals[-1]
                scale = 1.0
            else:
                n_prev = seg_normals[i - 1]
                n_next = seg_normals[i]
                bisector = n_prev + n_next
                if float(np.linalg.norm(bisector)) < 1e-4:
                    nrm = n_prev
                    scale = 1.0
                else:
                    nrm = _unit_vec(bisector, n_prev)
                    cos_half = float(np.dot(nrm, n_prev))
                    # Clamp miter expansion on tight joint bends to avoid pointy elbows/knees
                    scale = min(1.0 / max(abs(cos_half), 0.45), 1.45)

            offset = nrm * (w_vals[i] * scale)
            left_offsets[i] = pts[i] + offset
            right_offsets[i] = pts[i] - offset

        # Build piecewise smooth Bezier curves along left and right sides
        left_curve = self._smooth_offset_chain(left_offsets, samples_per_seg=14)
        right_curve = self._smooth_offset_chain(right_offsets[::-1], samples_per_seg=14)

        # Rounded semicircular caps at distal and proximal ends
        end_cap = self._build_semicircle_cap(
            center=pts[-1],
            start_pt=left_offsets[-1],
            end_pt=right_offsets[-1],
            outward_dir=seg_tangents[-1],
            radius=w_vals[-1],
        )
        start_cap = self._build_semicircle_cap(
            center=pts[0],
            start_pt=right_offsets[0],
            end_pt=left_offsets[0],
            outward_dir=-seg_tangents[0],
            radius=w_vals[0],
        )

        return np.vstack([left_curve, end_cap[1:-1], right_curve, start_cap[1:-1]])

    def _smooth_offset_chain(
        self,
        points: np.ndarray,
        samples_per_seg: int = 12,
    ) -> np.ndarray:
        """Create a C1-smooth Catmull-style cubic Bezier chain interpolating all offset stations."""
        n = len(points)
        if n <= 2:
            return self._create_bezier_curve(points, num_points=max(samples_per_seg, 8))
        if n <= 4:
            # For short chains, pass intermediate midpoint anchors to smooth without losing control
            return self._create_bezier_curve(points, num_points=samples_per_seg * (n - 1))

        # Convert chain into piecewise cubic Bezier segments passing through each station
        segments: list[np.ndarray] = []
        for i in range(n - 1):
            p0 = points[i]
            p3 = points[i + 1]
            t0 = (points[i + 1] - points[max(i - 1, 0)]) * 0.25
            t1 = (points[min(i + 2, n - 1)] - points[i]) * 0.25
            p1 = p0 + t0
            p2 = p3 - t1
            seg = self._create_bezier_curve([p0, p1, p2, p3], num_points=samples_per_seg)
            segments.append(seg if i == 0 else seg[1:])
        return np.vstack(segments)

    def _build_semicircle_cap(
        self,
        center: np.ndarray,
        start_pt: np.ndarray,
        end_pt: np.ndarray,
        outward_dir: np.ndarray,
        radius: float,
    ) -> np.ndarray:
        """Build a rounded Bezier cap connecting start_pt to end_pt along outward_dir."""
        ctrl_a = start_pt + outward_dir * (1.25 * radius)
        ctrl_b = end_pt + outward_dir * (1.25 * radius)
        return self._create_bezier_curve([start_pt, ctrl_a, ctrl_b, end_pt], num_points=12)

    def _build_foreground_limb_arcs(
        self,
        pts: list[dict[str, float]],
        image_shape: tuple[int, ...],
    ) -> list[np.ndarray]:
        """Return subtle inner contour arcs only when an arm crosses clearly in front of the torso."""
        height, width = int(image_shape[0]), int(image_shape[1])
        dims = estimate_body_dimensions(pts)
        torso_poly = self._build_torso_polygon(pts, dims)
        if torso_poly is None or len(torso_poly) < 3:
            return []

        torso_contour = np.round(torso_poly).astype(np.float32).reshape(-1, 1, 2)
        torso_z = float(
            np.mean(
                [
                    pts[i]["z"]
                    for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
                    if _is_usable(pts[i])
                ]
                or [0.0]
            )
        )

        arcs: list[np.ndarray] = []
        for side in ("left", "right"):
            el_i = LEFT_ELBOW if side == "left" else RIGHT_ELBOW
            wr_i = LEFT_WRIST if side == "left" else RIGHT_WRIST
            if not (_is_usable(pts[el_i], 0.35) and _is_usable(pts[wr_i], 0.35)):
                continue

            wr_xy = (float(pts[wr_i]["x"]), float(pts[wr_i]["y"]))
            dist_inside = cv2.pointPolygonTest(torso_contour, wr_xy, measureDist=True)
            is_in_front = pts[wr_i]["z"] <= torso_z + 0.03 * dims["effective_shoulder_width"]

            if dist_inside > 0.25 * dims["arm_width_wrist"] and is_in_front:
                p_el = np.array([pts[el_i]["x"], pts[el_i]["y"]], dtype=np.float64)
                p_wr = np.array([pts[wr_i]["x"], pts[wr_i]["y"]], dtype=np.float64)
                arm_poly = self._build_limb_polygon(
                    [p_el, 0.7 * p_el + 0.3 * p_wr, p_wr],
                    [
                        dims["arm_width_elbow"],
                        0.5 * (dims["arm_width_elbow"] + dims["arm_width_wrist"]),
                        dims["arm_width_wrist"],
                    ],
                )
                hand_poly = self._build_hand_polygon(pts, dims, side=side)
                if arm_poly is None:
                    continue

                # Clip forearm+hand boundary to strictly inside the torso silhouette
                temp = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(temp, [np.round(arm_poly).astype(np.int32)], 255)
                if hand_poly is not None:
                    cv2.fillPoly(temp, [np.round(hand_poly).astype(np.int32)], 255)

                torso_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(torso_mask, [np.round(torso_poly).astype(np.int32)], 255)
                # Erode torso slightly so we only keep clean interior edges away from outer boundary
                erode_k = max(3, int(round(0.45 * dims["arm_width_wrist"])))
                erode_k = erode_k if erode_k % 2 == 1 else erode_k + 1
                torso_inner = cv2.erode(
                    torso_mask,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)),
                )

                forearm_cnts, _ = cv2.findContours(temp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for cnt in forearm_cnts:
                    c_pts = cnt.reshape(-1, 2)
                    in_flags = [
                        0 <= int(pt[1]) < height
                        and 0 <= int(pt[0]) < width
                        and torso_inner[int(pt[1]), int(pt[0])] > 0
                        for pt in c_pts
                    ]
                    if all(in_flags) and len(c_pts) >= 8:
                        smoothed = self._smooth_closed_contour(c_pts.astype(np.float64))
                        closed_arc = np.vstack([smoothed, smoothed[0]]) if len(smoothed) >= 3 else smoothed
                        arcs.append(np.round(closed_arc).astype(np.int32).reshape(-1, 1, 2))
                        continue

                    # Rotate seam away from index 0 if contour begins and ends inside torso_inner
                    if in_flags and in_flags[0] and in_flags[-1] and not all(in_flags):
                        first_out = in_flags.index(False)
                        c_pts = np.roll(c_pts, -first_out, axis=0)
                        in_flags = in_flags[first_out:] + in_flags[:first_out]

                    # Extract contiguous interior runs as open arcs
                    run: list[np.ndarray] = []
                    for pt, inside in zip(c_pts, in_flags):
                        if inside:
                            run.append(pt)
                        elif len(run) >= 8:
                            arcs.append(
                                np.round(self._smooth_open_arc(np.asarray(run, dtype=np.float64)))
                                .astype(np.int32)
                                .reshape(-1, 1, 2)
                            )
                            run = []
                        else:
                            run = []
                    if len(run) >= 8:
                        arcs.append(
                            np.round(self._smooth_open_arc(np.asarray(run, dtype=np.float64)))
                            .astype(np.int32)
                            .reshape(-1, 1, 2)
                        )
        return arcs

    @staticmethod
    def _resample_polyline(points: np.ndarray, step: float = 4.0, closed: bool = True) -> np.ndarray:
        """Resample a 2D polyline at roughly uniform arc-length intervals."""
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) < 3:
            return pts

        if closed:
            pts = np.vstack([pts, pts[0]])

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = np.concatenate([[True], seg_lens > 1e-4])
        pts = pts[keep]
        if len(pts) < 3:
            return pts

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(cum_len[-1])
        if total_len <= 1e-4:
            return pts[:-1] if closed else pts

        n_samples = max(int(round(total_len / max(step, 1.5))), 16)
        sample_dists = np.linspace(0.0, total_len, n_samples, endpoint=not closed)
        rx = np.interp(sample_dists, cum_len, pts[:, 0])
        ry = np.interp(sample_dists, cum_len, pts[:, 1])
        return np.column_stack([rx, ry])

    def _smooth_closed_contour(self, points: np.ndarray) -> np.ndarray:
        """Smooth a closed contour using cv2.approxPolyDP and periodic B-spline interpolation."""
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) < 6:
            return pts

        # Step 1: Remove micro staircase jitter via approxPolyDP while keeping sharp anatomical corners
        approx = cv2.approxPolyDP(
            pts.astype(np.float32).reshape(-1, 1, 2),
            epsilon=0.55,
            closed=True,
        ).reshape(-1, 2).astype(np.float64)

        resampled = self._resample_polyline(approx if len(approx) >= 8 else pts, step=3.5, closed=True)
        if len(resampled) < 6:
            return approx if len(approx) >= 3 else pts

        # Ensure strict periodicity with no duplicate adjacent points
        closed_pts = np.vstack([resampled, resampled[0]])
        try:
            smooth_factor = float(len(closed_pts)) * 0.12
            tck, _ = splprep([closed_pts[:, 0], closed_pts[:, 1]], s=smooth_factor, per=True, k=3)
            u_fine = np.linspace(0.0, 1.0, max(len(resampled) * 3, 120), endpoint=False)
            x_fine, y_fine = splev(u_fine, tck)
            return np.column_stack([x_fine, y_fine])
        except Exception:
            return resampled

    def _smooth_open_arc(self, points: np.ndarray) -> np.ndarray:
        """Smooth an open foreground arc using cubic B-spline interpolation."""
        resampled = self._resample_polyline(points, step=4.0, closed=False)
        if len(resampled) < 5:
            return resampled
        try:
            smooth_factor = float(len(resampled)) * 0.35
            tck, _ = splprep([resampled[:, 0], resampled[:, 1]], s=smooth_factor, per=False, k=3)
            u_fine = np.linspace(0.0, 1.0, max(len(resampled) * 2, 32))
            x_fine, y_fine = splev(u_fine, tck)
            return np.column_stack([x_fine, y_fine])
        except Exception:
            return resampled

    @staticmethod
    def _draw_purple_skeleton(
        image: np.ndarray,
        landmarks_scaled: list[dict[str, float]],
    ) -> np.ndarray:
        """Draw the user's purple MediaPipe skeleton onto a copy of the image."""
        annotated = image.copy()
        height, width = annotated.shape[:2]
        min_dim = max(min(width, height), 1)
        line_thickness = max(2, int(round(min_dim / 240.0)))
        circle_radius = max(3, int(round(min_dim / 160.0)))

        for start_idx, end_idx in POSE_CONNECTIONS:
            if start_idx >= len(landmarks_scaled) or end_idx >= len(landmarks_scaled):
                continue
            p1_d = landmarks_scaled[start_idx]
            p2_d = landmarks_scaled[end_idx]
            if not (_is_usable(p1_d, 0.25) and _is_usable(p2_d, 0.25)):
                continue
            p1 = (int(round(p1_d["x"])), int(round(p1_d["y"])))
            p2 = (int(round(p2_d["x"])), int(round(p2_d["y"])))
            cv2.line(
                annotated,
                p1,
                p2,
                PURPLE_CONNECTION_BGR,
                thickness=line_thickness,
                lineType=cv2.LINE_AA,
            )

        for pt in landmarks_scaled:
            if not _is_usable(pt, 0.25):
                continue
            cx = int(round(pt["x"]))
            cy = int(round(pt["y"]))
            if 0 <= cx < width and 0 <= cy < height:
                cv2.circle(
                    annotated,
                    (cx, cy),
                    circle_radius,
                    PURPLE_KEYPOINT_BGR,
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
                cv2.circle(
                    annotated,
                    (cx, cy),
                    circle_radius + 1,
                    PURPLE_BORDER_BGR,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

        return annotated
