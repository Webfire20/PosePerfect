"""ML training pipeline for the PosePerfect AI pose quality evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

from app.config import MODEL_DIR, REFERENCE_POSES_DIR
from app.models.feature_extractor import extract_features


def _generate_training_samples(
    reference_poses: list[dict], samples_per_pose: int = 120, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate labeled training feature vectors from curated reference poses."""
    rng = np.random.RandomState(seed)
    X_list: list[np.ndarray] = []
    y_list: list[float] = []

    for pose in reference_poses:
        base_kps = pose["keypoints"]
        for _ in range(samples_per_pose):
            tier = rng.choice(["good", "medium", "poor"], p=[0.4, 0.35, 0.25])
            if tier == "good":
                noise_std = rng.uniform(0.003, 0.015)
                target = rng.uniform(75.0, 98.0)
            elif tier == "medium":
                noise_std = rng.uniform(0.02, 0.055)
                target = rng.uniform(45.0, 74.0)
            else:
                noise_std = rng.uniform(0.06, 0.14)
                target = rng.uniform(10.0, 44.0)

            perturbed = []
            for kp in base_kps:
                perturbed.append({
                    "x": float(np.clip(kp["x"] + rng.normal(0, noise_std), 0.0, 1.0)),
                    "y": float(np.clip(kp["y"] + rng.normal(0, noise_std), 0.0, 1.0)),
                    "z": float(kp.get("z", 0.0) + rng.normal(0, noise_std * 0.5)),
                    "visibility": float(kp.get("visibility", 1.0)),
                })

            feats, _ = extract_features(perturbed)
            X_list.append(feats)
            y_list.append(target)

    return np.vstack(X_list), np.array(y_list, dtype=np.float32)


def train_pose_evaluator(data_path: Optional[Path] = None) -> Path:
    """Train RandomForest and MLP models on reference-derived pose data and save the best."""
    ref_path = data_path or (REFERENCE_POSES_DIR / "reference_poses.json")
    with open(ref_path, "r", encoding="utf-8") as f:
        reference_poses = json.load(f)

    X, y = _generate_training_samples(reference_poses)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    rf = RandomForestRegressor(
        n_estimators=150, max_depth=16, min_samples_split=4, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_mae = float(mean_absolute_error(y_test, rf_pred))
    rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_pred)))
    rf_r2 = float(r2_score(y_test, rf_pred))

    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
    )
    mlp.fit(X_train, y_train)
    mlp_pred = mlp.predict(X_test)
    mlp_mae = float(mean_absolute_error(y_test, mlp_pred))
    mlp_rmse = float(np.sqrt(mean_squared_error(y_test, mlp_pred)))
    mlp_r2 = float(r2_score(y_test, mlp_pred))

    print(f"RandomForest -> MAE: {rf_mae:.2f}, RMSE: {rf_rmse:.2f}, R2: {rf_r2:.3f}")
    print(f"MLPRegressor -> MAE: {mlp_mae:.2f}, RMSE: {mlp_rmse:.2f}, R2: {mlp_r2:.3f}")

    best_model = rf if rf_mae <= mlp_mae else mlp
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "pose_evaluator.joblib"
    joblib.dump(best_model, out_path)
    print(f"Saved best pose evaluator model to {out_path}")
    return out_path


if __name__ == "__main__":
    train_pose_evaluator()
