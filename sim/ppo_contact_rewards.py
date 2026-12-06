"""Reward and observation primitives for physical contact PPO.

Trimesh is used only once per finger when the patch cache is built.  The
per-step path is pure NumPy and keeps hovering physically expensive.
"""

import math
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ContactPatch:
    points: np.ndarray
    normals: np.ndarray
    center: np.ndarray
    center_normal: np.ndarray
    radius: float


@dataclass(frozen=True)
class ContactRewardResult:
    reward: float
    distances: np.ndarray
    alignments: np.ndarray


def _farthest_point_indices(candidates, count, seed_indices):
    chosen = list(int(i) for i in seed_indices)
    if len(chosen) >= count:
        return np.asarray(chosen[:count])
    min_sq = np.full(len(candidates), np.inf)
    for idx in chosen:
        min_sq = np.minimum(
            min_sq, np.einsum("ij,ij->i", candidates - candidates[idx], candidates - candidates[idx])
        )
    while len(chosen) < count:
        idx = int(np.argmax(min_sq))
        chosen.append(idx)
        delta = candidates - candidates[idx]
        min_sq = np.minimum(min_sq, np.einsum("ij,ij->i", delta, delta))
    return np.asarray(chosen)


def sample_patch(region, n_points=96, seed=0):
    if int(n_points) < 1:
        raise ValueError("n_points must be positive")
    n_points = int(n_points)
    candidates, face_indices = trimesh.sample.sample_surface(
        region.patch, max(8 * n_points, n_points), seed=int(seed)
    )
    candidates = np.asarray(candidates, dtype=float)
    candidate_normals = np.asarray(region.patch.face_normals, dtype=float)[face_indices]
    center = np.asarray(region.center_local, dtype=float)
    center_normal = np.asarray(region.normal_local, dtype=float)
    # Keep the true surface center, then cover the remaining disk uniformly.
    candidates = np.vstack([center, candidates])
    candidate_normals = np.vstack([center_normal, candidate_normals])
    chosen = _farthest_point_indices(candidates, n_points, seed_indices=[0])
    points = candidates[chosen]
    normals = candidate_normals[chosen]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    dots = np.einsum("ij,j->i", normals, region.normal_local)
    if not np.all(dots > 0.0):
        raise ValueError(
            f"Sampled patch contains opposite-facing normals (min dot={float(np.min(dots)):.4f})"
        )
    if np.max(np.linalg.norm(points - center, axis=1)) > region.radius + 1e-6:
        raise ValueError("Sampled patch escaped its region radius")
    return ContactPatch(
        points=points,
        normals=normals,
        center=center,
        center_normal=center_normal,
        radius=float(region.radius),
    )


def contact_reward(pad_points, pad_normals, patch_points, patch_normals):
    pad_points = np.asarray(pad_points, dtype=float)
    pad_normals = np.asarray(pad_normals, dtype=float)
    patch_points = np.asarray(patch_points, dtype=float)
    patch_normals = np.asarray(patch_normals, dtype=float)
    if pad_points.shape != (3, 3) or pad_normals.shape != (3, 3):
        raise ValueError("Expected three pad positions and normals")
    if patch_points.ndim != 3 or patch_points.shape[0] != 3:
        raise ValueError("Expected one patch point cloud per finger")

    distances = np.empty(3, dtype=float)
    alignments = np.empty(3, dtype=float)
    per_finger = np.empty(3, dtype=float)
    for finger in range(3):
        delta = patch_points[finger] - pad_points[finger]
        squared = np.einsum("kp,kp->k", delta, delta)
        nearest = int(np.argmin(squared))
        distance = math.sqrt(max(float(squared[nearest]), 0.0))
        opposite = -float(np.dot(pad_normals[finger], patch_normals[finger, nearest]))
        alignment = 0.5 * (1.0 + max(-1.0, min(1.0, opposite)))
        broad = 0.35 * (1.0 - math.tanh(3.0 * distance))
        near = 0.65 * (1.0 - math.tanh(25.0 * distance))
        distances[finger] = distance
        alignments[finger] = alignment
        per_finger[finger] = broad + near * alignment
    r_inner = float(per_finger[0])
    r_outer = 0.5 * float(per_finger[1] + per_finger[2])
    reward = 0.5 * (r_inner + r_outer) + (r_inner * r_outer)
    return ContactRewardResult(
        reward=float(reward),
        distances=distances,
        alignments=alignments,
    )


def contact_terms(reward_mode, geometry_reward, thumb_and_other):
    binary = 1.0 if bool(thumb_and_other) else 0.0
    if reward_mode == "paper-Rf":
        return 0.0, binary
    if reward_mode in ("exact-point", "soft-region"):
        return float(geometry_reward), binary
    if reward_mode == "no-contact-control":
        return 0.0, 0.0
    raise ValueError(f"Unknown reward mode: {reward_mode}")


def contact_track_gate(ref_displacement_m, pos_error_m, rot_error_rad=0.0):
    del ref_displacement_m
    pos_gate = math.exp(-8.0 * max(0.0, float(pos_error_m) - 0.03))
    rot_gate = math.exp(-1.5 * max(0.0, float(rot_error_rad) - 0.50))
    return float(pos_gate * rot_gate)


def _base_object_score(position, rotation, target_position, target_rotation):
    distance = float(
        np.linalg.norm(np.asarray(position) - np.asarray(target_position))
    )
    rotation_error = float(
        np.linalg.norm(
            Rotation.from_matrix(
                np.asarray(target_rotation).T @ np.asarray(rotation)
            ).as_rotvec()
        )
    )
    return float(1.5 * math.exp(-4.0 * distance) + 0.5 * math.exp(-2.0 * rotation_error))


def object_follow_reward(
    current_position,
    current_rotation,
    target_position,
    target_rotation,
    origin_position=None,
    origin_rotation=None,
):
    if origin_position is None or origin_rotation is None:
        return _base_object_score(
            current_position, current_rotation, target_position, target_rotation
        )
    target_pos = np.asarray(target_position, dtype=float)
    origin_pos = np.asarray(origin_position, dtype=float)
    current_pos = np.asarray(current_position, dtype=float)
    d0 = float(np.linalg.norm(target_pos - origin_pos))
    d = float(np.linalg.norm(target_pos - current_pos))
    eta_pos = float(np.clip((d0 - d) / max(d0, 0.05), 0.0, 1.0))

    theta = float(
        np.linalg.norm(
            Rotation.from_matrix(
                np.asarray(target_rotation, dtype=float).T
                @ np.asarray(current_rotation, dtype=float)
            ).as_rotvec()
        )
    )
    s_rot = float(np.clip(1.0 - theta / (0.5 * math.pi), 0.0, 1.0))
    return float(eta_pos * (0.6 + 1.4 * s_rot))


def action_smoothness_reward(action, previous_action):
    action = np.asarray(action, dtype=float)
    previous_action = np.asarray(previous_action, dtype=float)
    if action.shape != previous_action.shape:
        raise ValueError("Action smoothness requires matching action shapes")
    return float(
        -0.05 * np.mean(action**2)
        - 0.05 * np.mean((action - previous_action) ** 2)
    )


class StableLiftSuccessTracker:
    def __init__(self, lift_threshold_m=0.10, hold_seconds=0.3):
        if lift_threshold_m <= 0.0 or hold_seconds <= 0.0:
            raise ValueError("Success threshold and hold must be positive")
        self.lift_threshold_m = float(lift_threshold_m)
        self.hold_seconds = float(hold_seconds)
        self._hold_time = 0.0
        self._success = False

    def reset(self):
        self._hold_time = 0.0
        self._success = False

    def update(self, lift_m, has_contact, dt):
        if self._success:
            return True
        if float(lift_m) >= self.lift_threshold_m and bool(has_contact):
            self._hold_time += float(dt)
        else:
            self._hold_time = 0.0
        self._success = self._hold_time + 1e-12 >= self.hold_seconds
        return self._success


def _matrix_from_wxyz(quaternion):
    quaternion = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        raise ValueError("Quaternion must be non-zero")
    return Rotation.from_quat(np.r_[quaternion[1:], quaternion[0]] / norm).as_matrix()


def build_observation(
    joint_positions,
    joint_low,
    joint_high,
    joint_velocities,
    joint_vel_scale,
    ctrl_targets,
    ctrl_lag_scale,
    object_position,
    object_quaternion_wxyz,
    episode_origin_position,
    episode_origin_quaternion_wxyz,
    target_position,
    target_quaternion_wxyz,
    palm_position,
    palm_quaternion_wxyz,
    pad_positions_in_object,
    progress,
):
    joint_positions = np.asarray(joint_positions, dtype=float)
    joint_low = np.asarray(joint_low, dtype=float)
    joint_high = np.asarray(joint_high, dtype=float)
    joint_velocities = np.asarray(joint_velocities, dtype=float)
    joint_vel_scale = np.asarray(joint_vel_scale, dtype=float)
    ctrl_targets = np.asarray(ctrl_targets, dtype=float)
    ctrl_lag_scale = np.asarray(ctrl_lag_scale, dtype=float)
    if not (
        joint_positions.shape
        == joint_low.shape
        == joint_high.shape
        == joint_velocities.shape
        == joint_vel_scale.shape
        == ctrl_targets.shape
        == ctrl_lag_scale.shape
    ):
        raise ValueError(
            "Joint positions, velocities, limits, targets, and scales must have equal shape"
        )
    half_range = 0.5 * (joint_high - joint_low)
    if np.any(half_range <= 0.0):
        raise ValueError("Joint limits must be strictly ordered")
    if np.any(joint_vel_scale <= 0.0):
        raise ValueError("Joint velocity scales must be positive")
    if np.any(ctrl_lag_scale <= 0.0):
        raise ValueError("Control lag scales must be positive")
    joint_norm = np.clip((joint_positions - 0.5 * (joint_high + joint_low)) / half_range, -1.0, 1.0)
    joint_vel_norm = np.clip(joint_velocities / joint_vel_scale, -1.0, 1.0)
    ctrl_lag_norm = np.clip((ctrl_targets - joint_positions) / ctrl_lag_scale, -1.0, 1.0)

    origin_rotation = _matrix_from_wxyz(episode_origin_quaternion_wxyz)
    object_rotation = _matrix_from_wxyz(object_quaternion_wxyz)
    target_rotation = _matrix_from_wxyz(target_quaternion_wxyz)
    palm_rotation = _matrix_from_wxyz(palm_quaternion_wxyz)
    object_position = np.asarray(object_position, dtype=float)
    target_position = np.asarray(target_position, dtype=float)
    palm_position = np.asarray(palm_position, dtype=float)
    pad_positions_in_object = np.asarray(pad_positions_in_object, dtype=float)
    if pad_positions_in_object.shape != (3, 3):
        raise ValueError("Expected three pad positions in object frame with shape (3, 3)")

    object_relative_position = origin_rotation.T @ (
        object_position - np.asarray(episode_origin_position, dtype=float)
    )
    object_relative_rotation = Rotation.from_matrix(
        origin_rotation.T @ object_rotation
    ).as_rotvec()
    target_relative_position = object_rotation.T @ (target_position - object_position)
    target_relative_rotation = Rotation.from_matrix(
        object_rotation.T @ target_rotation
    ).as_rotvec()
    palm_in_object_position = object_rotation.T @ (palm_position - object_position)
    palm_in_object_rotation = Rotation.from_matrix(
        object_rotation.T @ palm_rotation
    ).as_rotvec()

    return np.concatenate(
        [
            joint_norm,
            joint_vel_norm,
            ctrl_lag_norm,
            object_relative_position / 0.1,
            object_relative_rotation,
            np.array([np.clip(float(progress), 0.0, 1.0)]),
            target_relative_position / 0.1,
            target_relative_rotation,
            palm_in_object_position / 0.1,
            palm_in_object_rotation,
            pad_positions_in_object.reshape(-1) / 0.1,
        ]
    ).astype(np.float32)