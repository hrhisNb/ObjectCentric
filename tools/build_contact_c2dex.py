"""
build_contact_c2dex.py — C2Dex-style object-side contact stabilization.

Implements the contact-consistency representation from:
  Ren et al., "C2Dex: Contact-Consistent Reconstruction and Retargeting for
  Dexterous Manipulation from Monocular Video", arXiv:2608.07045.

This file implements only Sec. III-A-b: candidate contact extraction and
cross-frame contact stabilization. It does not implement Sec. III-A-c (HOI
optimization) or Sec. III-B (retargeting). DexYCB already supplies accurate
MANO poses, so no monocular HOI optimization is performed here.

Pipeline:
    DexYCB MANO + object pose
    -> hand/object silhouettes + ray/object intersection + normal consistency
    -> candidate object-side observations in the canonical object frame
    -> locally stable temporal segments
    -> per hand vertex DBSCAN dominant cluster, medoid contact
    -> stable contacts transformed back to every frame in the segment
    -> labels, summary, review video

Outputs are deliberately new files; existing SDF labels are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

import build_contact_sdf_video as sdf

base = sdf


ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data/raw/dexycb_20200709_150906/20200709-subject-01/20200709_150906"
CAM = "932122060861"
MESH = ROOT / "data/raw/models/024_bowl/textured_simple.obj"
INTR_PATH = ROOT / "data/raw/calibration/calibration/intrinsics/932122060861_640x480.yaml"
INTR_PATH = INTR_PATH.with_suffix(".yml")
MANO_DIR = ROOT / "mano_v1_2/models"
BETAS_YML = ROOT / "data/raw/calibration/calibration/mano_20200709_140042_subject-01_right/mano.yml"
OUT = ROOT / "data/processed/dexycb_20200709_150906"
VIDEO = ROOT / "docs/videos/dexycb_20200709_150906_contact_c2dex_geometric.mp4"
GOAL_TEXT = "pick up the bowl"
FONT = ImageFont.load_default()

@dataclass(frozen=True)
class SegmentThresholds:
    """Thresholds for locally stable contact phases.

    C2Dex states the three conditions but does not publish their numeric
    values. These are explicit, configurable defaults rather than claimed
    paper values.
    """

    articulation_deg: float = 20.0
    relative_translation_m: float = 0.020
    relative_rotation_deg: float = 15.0


@dataclass
class ContactRecords:
    frame_ids: np.ndarray
    object_pose_cam: np.ndarray
    hand_valid: np.ndarray
    hand_vertices_cam: np.ndarray
    hand_normals_cam: np.ndarray
    hand_joints_cam: np.ndarray
    hand_faces: np.ndarray
    candidate_mask: np.ndarray
    candidate_points_obj: np.ndarray
    stable_mask: np.ndarray
    stable_points_obj: np.ndarray
    stable_finger_id: np.ndarray
    segment_id: np.ndarray
    stable_observation_count: np.ndarray
    stable_dispersion_m: np.ndarray
    seg_masks: list[np.ndarray]
    sequence_dir: Path = SEQ
    camera: str = CAM
    goal_text: str = GOAL_TEXT


def rigid_inverse(t: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def canonical_to_camera(point: np.ndarray, object_pose: np.ndarray) -> np.ndarray:
    return object_pose[:3, :3] @ point + object_pose[:3, 3]


def camera_to_canonical(point: np.ndarray, object_pose: np.ndarray) -> np.ndarray:
    return object_pose[:3, :3].T @ (point - object_pose[:3, 3])


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12)
    normals = np.zeros_like(vertices)
    for face, normal in zip(faces, face_normals):
        normals[face] += normal
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # Native MANO/YCB winding defines outward normals. A centroid-direction
    # heuristic is invalid for a non-convex hand and reverses valid normals.
    return normals


def ray_mesh_intersections(
    origins: np.ndarray,
    directions: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest positive ray/triangle intersection (Möller–Trumbore)."""
    tri = vertices[faces]
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    all_t = np.full(len(directions), np.inf)
    all_tri = np.full(len(directions), -1, dtype=np.int64)
    for start in range(0, len(directions), chunk):
        stop = min(start + chunk, len(directions))
        d = directions[start:stop, None, :]
        o = origins[start:stop, None, :]
        pvec = np.cross(d, e2[None, :, :])
        det = np.sum(e1[None, :, :] * pvec, axis=2)
        valid = np.abs(det) > 1e-12
        inv = np.zeros_like(det)
        inv[valid] = 1.0 / det[valid]
        tvec = o - v0[None, :, :]
        u = np.sum(tvec * pvec, axis=2) * inv
        qvec = np.cross(tvec, e1[None, :, :])
        v = np.sum(d * qvec, axis=2) * inv
        t = np.sum(e2[None, :, :] * qvec, axis=2) * inv
        valid &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > 1e-9)
        t = np.where(valid, t, np.inf)
        best = np.argmin(t, axis=1)
        rows = np.arange(stop - start)
        all_t[start:stop] = t[rows, best]
        all_tri[start:stop] = np.where(np.isfinite(all_t[start:stop]), best, -1)
    return all_t, all_tri


def mano_articulation_rotations(pose_m: np.ndarray, mano: object) -> np.ndarray:
    """Recover the 15 local MANO rotations from the original PCA parameterization."""
    if pose_m.shape != (51,) or not np.isfinite(pose_m).all():
        raise ValueError(f"expected a finite (51,) DexYCB MANO vector, got {pose_m.shape}")
    mean = mano.th_hands_mean.detach().cpu().numpy().reshape(-1)
    components = mano.th_selected_comps.detach().cpu().numpy()
    if components.shape != (45, 45) or mean.shape != (45,):
        raise ValueError("MANO decoder must expose the expected 45-component PCA basis")
    axis_angle = mean + components.T @ pose_m[3:48].astype(np.float64)
    return Rotation.from_rotvec(axis_angle.reshape(15, 3)).as_matrix()


def mano_global_transform(pose_m: np.ndarray, decoded_joints_m: np.ndarray) -> np.ndarray:
    """MANO global root frame anchored at the already verified decoded wrist.

    The local articulation is excluded. Reusing the decoder's wrist avoids
    duplicating MANO's internal center-joint convention and unit conversions.
    """
    if pose_m.shape != (51,) or not np.isfinite(pose_m).all():
        raise ValueError(f"expected a finite (51,) DexYCB MANO vector, got {pose_m.shape}")
    if decoded_joints_m.shape != (21, 3) or not np.isfinite(decoded_joints_m).all():
        raise ValueError("expected finite decoded MANO joints in metres")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_rotvec(pose_m[:3].astype(np.float64)).as_matrix()
    transform[:3, 3] = decoded_joints_m[0]
    return transform


def mano_articulation_change_deg(previous: np.ndarray, current: np.ndarray) -> float:
    """Maximum local joint rotation change, in degrees; never uses joint positions."""
    delta = previous.transpose(0, 2, 1) @ current
    return float(np.degrees(Rotation.from_matrix(delta).magnitude()).max())


def relative_global_hand_change(
    hand_prev: np.ndarray,
    hand_curr: np.ndarray,
    object_prev: np.ndarray,
    object_curr: np.ndarray,
) -> tuple[float, float]:
    """Change of the global hand-to-object transform, not a palm-frame proxy."""
    relative_prev = rigid_inverse(object_prev) @ hand_prev
    relative_curr = rigid_inverse(object_curr) @ hand_curr
    translation = float(np.linalg.norm(relative_curr[:3, 3] - relative_prev[:3, 3]))
    rotation = float(np.degrees(Rotation.from_matrix(
        relative_prev[:3, :3].T @ relative_curr[:3, :3]
    ).magnitude()))
    return translation, rotation


def segment_frames(
    articulation_delta_deg: np.ndarray,
    relative_translation_m: np.ndarray,
    relative_rotation_deg: np.ndarray,
    valid: np.ndarray,
    thresholds: SegmentThresholds,
) -> np.ndarray:
    segment = np.full(len(valid), -1, dtype=np.int32)
    current = -1
    previous_valid = False
    for t in range(len(valid)):
        if not valid[t]:
            previous_valid = False
            continue
        split = (
            not previous_valid
            or not np.isfinite(articulation_delta_deg[t])
            or not np.isfinite(relative_translation_m[t])
            or not np.isfinite(relative_rotation_deg[t])
            or articulation_delta_deg[t] > thresholds.articulation_deg
            or relative_translation_m[t] > thresholds.relative_translation_m
            or relative_rotation_deg[t] > thresholds.relative_rotation_deg
        )
        if split:
            current += 1
        segment[t] = current
        previous_valid = True
    return segment


def dominant_cluster_medoid(
    points: np.ndarray, eps_m: float, min_samples: int
) -> np.ndarray | None:
    """DBSCAN dominant cluster, then its medoid (C2Dex Eq. 1)."""
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < min_samples:
        return None
    distances = cdist(points, points)
    neighbors = distances <= eps_m
    core = neighbors.sum(axis=1) >= min_samples
    if not core.any():
        return None
    assigned = np.full(len(points), -1, dtype=np.int64)
    cluster_id = 0
    clusters: list[list[int]] = []
    for seed in np.flatnonzero(core):
        if assigned[seed] >= 0:
            continue
        queue = [int(seed)]
        assigned[seed] = cluster_id
        members: list[int] = []
        while queue:
            i = queue.pop()
            members.append(i)
            for j in np.flatnonzero(neighbors[i]):
                if assigned[j] >= 0:
                    continue
                assigned[j] = cluster_id
                if core[j]:
                    queue.append(int(j))
        clusters.append(members)
        cluster_id += 1
    largest = max(clusters, key=lambda c: (len(c), -min(c)))
    chosen = np.asarray(largest, dtype=np.int64)
    sub = distances[np.ix_(chosen, chosen)]
    medoid_index = int(chosen[int(np.argmin(sub.sum(axis=1)))])
    return points[medoid_index].copy()


def stabilize_contacts(
    observations_obj: np.ndarray,
    candidate_mask: np.ndarray,
    segments: np.ndarray,
    eps_m: float,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign one stable canonical contact per hand vertex and segment.

    Stable points are transformed back to every valid frame in their segment,
    as described in C2Dex Sec. III-A-b. Also retain evidence diagnostics:
    number of candidate observations and maximum distance to the medoid.
    """
    n, num_vertices = candidate_mask.shape
    stable_points = np.full((n, num_vertices, 3), np.nan)
    stable_mask = np.zeros((n, num_vertices), dtype=bool)
    observation_count = np.zeros((n, num_vertices), dtype=np.int16)
    dispersion = np.full((n, num_vertices), np.nan)
    for raw_segment in sorted(int(s) for s in np.unique(segments) if s >= 0):
        frames = np.flatnonzero(segments == raw_segment)
        for vertex in range(num_vertices):
            valid_obs = candidate_mask[frames, vertex] & np.isfinite(
                observations_obj[frames, vertex]
            ).all(axis=1)
            points = observations_obj[frames[valid_obs], vertex]
            medoid = dominant_cluster_medoid(points, eps_m, min_samples)
            if medoid is None:
                continue
            stable_points[frames, vertex] = medoid
            stable_mask[frames, vertex] = True
            observation_count[frames, vertex] = len(points)
            dispersion[frames, vertex] = float(
                np.linalg.norm(points - medoid, axis=1).max()
            )
    return stable_points, stable_mask, observation_count, dispersion


def contact_support_mask(distance_m: np.ndarray, max_gap_m: float) -> np.ndarray:
    """Reject occlusion candidates that have no 3-D hand/object support."""
    return np.isfinite(distance_m) & (distance_m <= max_gap_m)


def project_vertices(vertices_cam: np.ndarray, intr: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    uv = np.full((len(vertices_cam), 2), np.nan)
    front = vertices_cam[:, 2] > 1e-6
    uv[front, 0] = intr["fx"] * vertices_cam[front, 0] / vertices_cam[front, 2] + intr["ppx"]
    uv[front, 1] = intr["fy"] * vertices_cam[front, 1] / vertices_cam[front, 2] + intr["ppy"]
    return uv, front


def render_hand_mask(
    vertices_cam: np.ndarray, faces: np.ndarray, intr: dict[str, float], shape: tuple[int, int]
) -> np.ndarray:
    width, height = shape
    uv, front = project_vertices(vertices_cam, intr)
    mask = np.zeros((height, width), dtype=np.uint8)
    polygons = []
    for face in faces:
        if not front[face].all():
            continue
        polygons.append(np.round(uv[face]).astype(np.int32))
    if polygons:
        cv2.fillPoly(mask, polygons, 255)
    return mask


def candidate_contacts_geometric(
    hand_vertices_cam: np.ndarray,
    hand_normals_cam: np.ndarray,
    object_vertices: np.ndarray,
    object_faces: np.ndarray,
    object_pose: np.ndarray,
    normal_cos: float,
    max_gap_m: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-geometry candidate contacts: no camera, mask, or ray needed.

    Transform hand vertices into the object canonical frame, find each
    vertex's nearest point on the object mesh, and accept when the distance
    is within max_gap_m and the hand/object normals are approximately opposite
    (C2Dex normal-consistency score > normal_cos).
    """
    # Hand vertices to object canonical frame.
    hand_obj = (hand_vertices_cam - object_pose[:3, 3]) @ object_pose[:3, :3]
    # Rotate hand normals to object frame (rotation only, no translation).
    hand_normals_obj = hand_normals_cam @ object_pose[:3, :3]

    signed_dist, closest_obj, tri_idx = sdf.closest_points_on_mesh(
        hand_obj, object_vertices, object_faces
    )
    # Object face normals in object frame.
    tri = object_vertices[object_faces[tri_idx]]
    obj_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    obj_normals /= np.maximum(np.linalg.norm(obj_normals, axis=1, keepdims=True), 1e-12)

    # C2Dex normal-consistency: -n_hand · n_obj > threshold (approximately opposite).
    scores = -np.sum(hand_normals_obj * obj_normals, axis=1)
    accepted = (scores > normal_cos) & contact_support_mask(np.abs(signed_dist), max_gap_m)

    candidate_mask = accepted
    points_obj = np.where(accepted[:, None], closest_obj, np.nan)
    return candidate_mask, points_obj


def candidate_contacts(
    hand_vertices_cam: np.ndarray,
    hand_normals_cam: np.ndarray,
    hand_faces: np.ndarray,
    object_vertices: np.ndarray,
    object_faces: np.ndarray,
    object_pose: np.ndarray,
    object_mask: np.ndarray,
    intr: dict[str, float],
    normal_cos: float,
    frame_size: tuple[int, int],
    frame_index: int,
    object_id: int,
    debug: dict | None = None,
    max_gap_m: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """C2Dex candidate contact observations for one frame (silhouette+ray)."""
    hand_mask = render_hand_mask(hand_vertices_cam, hand_faces, intr, frame_size)
    overlap = (hand_mask > 0) & (object_mask == object_id)
    uv, front = project_vertices(hand_vertices_cam, intr)
    if not front.any() or not overlap.any():
        if debug is not None:
            debug.update(frame=frame_index, overlap_pixels=int(overlap.sum()))
        return np.zeros(len(hand_vertices_cam), dtype=bool), np.full(
            (len(hand_vertices_cam), 3), np.nan
        )

    px = np.round(uv).astype(np.int64)
    inside = (
        front
        & (px[:, 0] >= 0)
        & (px[:, 0] < frame_size[0])
        & (px[:, 1] >= 0)
        & (px[:, 1] < frame_size[1])
    )
    inside[inside] &= overlap[px[inside, 1], px[inside, 0]]
    candidate_indices = np.flatnonzero(inside)

    object_vertices_cam = object_vertices @ object_pose[:3, :3].T + object_pose[:3, 3]
    directions = np.column_stack(
        [
            (uv[candidate_indices, 0] - intr["ppx"]) / intr["fx"],
            (uv[candidate_indices, 1] - intr["ppy"]) / intr["fy"],
            np.ones(len(candidate_indices)),
        ]
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances, tri_indices = ray_mesh_intersections(
        np.zeros_like(directions), directions, object_vertices_cam, object_faces
    )
    tri = object_vertices_cam[object_faces[tri_indices[tri_indices >= 0]]]
    hit_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    hit_normals /= np.maximum(np.linalg.norm(hit_normals, axis=1, keepdims=True), 1e-12)

    hit = tri_indices >= 0
    candidate_mask = np.zeros(len(hand_vertices_cam), dtype=bool)
    points_obj = np.full((len(hand_vertices_cam), 3), np.nan)
    if hit.any():
        hit_points = directions[hit] * distances[hit, None]
        scores = -np.sum(hand_normals_cam[candidate_indices[hit]] * hit_normals, axis=1)
        hit_hand_indices = candidate_indices[hit]
        hand_points_obj = (
            hand_vertices_cam[hit_hand_indices] - object_pose[:3, 3]
        ) @ object_pose[:3, :3]
        nearest_distance, _, _ = sdf.closest_points_on_mesh(
            hand_points_obj, object_vertices, object_faces
        )
        accepted = (scores > normal_cos) & contact_support_mask(nearest_distance, max_gap_m)
        accepted_indices = candidate_indices[hit][accepted]
        candidate_mask[accepted_indices] = True
        # Preserve C2Dex's ray/object contact in the canonical object frame.
        # The independent 3-D proximity gate only rejects occlusion candidates;
        # it does not substitute the nearest-point contact representation.
        points_obj[accepted_indices] = (
            (hit_points[accepted] - object_pose[:3, 3]) @ object_pose[:3, :3]
        )
    if debug is not None:
        debug.update(
            frame=frame_index,
            overlap_pixels=int(overlap.sum()),
            candidates=int(inside.sum()),
            hits=int(hit.sum()),
            accepted=int(candidate_mask.sum()),
            normal_scores=scores.round(3).tolist() if hit.any() else [],
        )
    return candidate_mask, points_obj


def load_records(
    thresholds: SegmentThresholds,
    eps_m: float,
    min_samples: int,
    normal_cos: float,
    max_gap_m: float = 0.004,
    debug: bool = False,
    goal_text: str = GOAL_TEXT,
    sequence_dir: Path = SEQ,
    camera: str = CAM,
    mesh_path: Path = MESH,
    intrinsics_path: Path = INTR_PATH,
    betas_path: Path = BETAS_YML,
    use_geometric_candidates: bool = True,
) -> tuple[ContactRecords, dict]:
    meta = sdf.yaml.safe_load((sequence_dir / "meta.yml").read_text(encoding="utf-8"))
    object_id = int(meta["ycb_ids"][meta["ycb_grasp_ind"]])
    files = base.frame_files(sequence_dir / camera)
    object_vertices, object_faces, _ = sdf.load_obj(mesh_path)
    betas = sdf.load_betas(betas_path)
    mano = sdf.load_mano(MANO_DIR)
    hand_faces = mano.th_faces.detach().cpu().numpy().astype(np.int32)
    intr = base.load_intrinsics(intrinsics_path)
    hand_faces = np.asarray(hand_faces, dtype=np.int32)

    n = len(files)
    frame_ids = np.asarray([int(p.stem.split("_")[-1]) for p in files], dtype=np.int32)
    object_pose = np.full((n, 4, 4), np.nan)
    hand_valid = np.zeros(n, dtype=bool)
    hand_vertices = np.full((n, 778, 3), np.nan)
    hand_normals = np.full((n, 778, 3), np.nan)
    hand_joints = np.full((n, 21, 3), np.nan)
    hand_global_transforms = np.full((n, 4, 4), np.nan)
    mano_rotations = np.full((n, 15, 3, 3), np.nan)
    candidate_mask = np.zeros((n, 778), dtype=bool)
    candidate_points = np.full((n, 778, 3), np.nan)
    seg_masks: list[np.ndarray] = []
    frame_size: tuple[int, int] | None = None
    diagnostics: list[dict] = []

    for i, path in enumerate(files):
        z = np.load(path)
        seg = np.asarray(z["seg"])
        seg_masks.append(seg)
        frame_size = (seg.shape[1], seg.shape[0])
        py = np.asarray(z["pose_y"], dtype=np.float64)
        pose = np.eye(4)
        pose[:3, :] = py[meta["ycb_grasp_ind"]]
        object_pose[i] = pose
        pose_m = np.asarray(z["pose_m"], dtype=np.float32)[0]
        joint_3d = np.asarray(z["joint_3d"], dtype=np.float64)[0]
        if np.all(pose_m == 0) or np.all(joint_3d == -1):
            diagnostics.append({"frame": int(frame_ids[i]), "hand": "missing"})
            continue
        hv, hj = sdf.hand_for_frame(mano, pose_m, betas)
        hand_vertices[i] = hv
        hand_joints[i] = hj
        hand_normals[i] = vertex_normals(hv, hand_faces)
        hand_global_transforms[i] = mano_global_transform(pose_m, hj)
        mano_rotations[i] = mano_articulation_rotations(pose_m, mano)
        hand_valid[i] = True
        hit_debug = {} if debug else None
        if use_geometric_candidates:
            candidate_mask[i], candidate_points[i] = candidate_contacts_geometric(
                hv,
                hand_normals[i],
                object_vertices,
                object_faces,
                pose,
                normal_cos,
                max_gap_m,
            )
        else:
            candidate_mask[i], candidate_points[i] = candidate_contacts(
                hv,
                hand_normals[i],
                hand_faces,
                object_vertices,
                object_faces,
                pose,
                seg,
                intr,
                normal_cos,
                frame_size,
                int(frame_ids[i]),
                object_id,
                hit_debug,
                max_gap_m,
            )
        if hit_debug:
            diagnostics.append(hit_debug)

    articulation = np.full(n, np.nan)
    relative_translation = np.full(n, np.nan)
    relative_rotation = np.full(n, np.nan)
    for t in range(1, n):
        if not (hand_valid[t] and hand_valid[t - 1]):
            continue
        articulation[t] = mano_articulation_change_deg(
            mano_rotations[t - 1], mano_rotations[t]
        )
        relative_translation[t], relative_rotation[t] = relative_global_hand_change(
            hand_global_transforms[t - 1],
            hand_global_transforms[t],
            object_pose[t - 1],
            object_pose[t],
        )
    segments = segment_frames(
        articulation, relative_translation, relative_rotation, hand_valid, thresholds
    )
    stable_points, stable_mask, stable_observation_count, stable_dispersion = stabilize_contacts(
        candidate_points, candidate_mask, segments, eps_m, min_samples
    )
    stable_finger = np.full((n, 778), -1, dtype=np.int8)
    for i in range(n):
        if hand_valid[i]:
            stable_finger[i] = sdf.assign_fingers(hand_vertices[i], hand_joints[i])

    return (
        ContactRecords(
            frame_ids,
            object_pose,
            hand_valid,
            hand_vertices,
            hand_normals,
            hand_joints,
            hand_faces,
            candidate_mask,
            candidate_points,
            stable_mask,
            stable_points,
            stable_finger,
            segments,
            stable_observation_count,
            stable_dispersion,
            seg_masks,
            sequence_dir,
            camera,
            goal_text,
        ),
        {
            "object_id": object_id,
            "intrinsics": intr,
            "object_vertices": object_vertices,
            "object_faces": object_faces,
            "diagnostics": diagnostics,
            "articulation_delta_deg": articulation,
            "relative_translation_delta_m": relative_translation,
            "relative_rotation_delta_deg": relative_rotation,
        },
    )


def _episode_count(on: np.ndarray) -> int:
    starts = np.flatnonzero(on & np.r_[True, ~on[:-1]])
    return int(len(starts))


def _transitions(on: np.ndarray) -> int:
    return int(np.abs(np.diff(on.astype(np.int8))).sum()) if len(on) else 0


def temporal_consistency_metrics(rec: ContactRecords) -> dict:
    """Measure canonical contact consistency within each assigned stable segment."""
    per_vertex_segment = []
    for segment in np.unique(rec.segment_id):
        if segment < 0:
            continue
        frames = np.flatnonzero(rec.segment_id == segment)
        mask = rec.stable_mask[frames]
        points = rec.stable_points_obj[frames]
        for vertex in range(mask.shape[1]):
            on = mask[:, vertex]
            if not on.any():
                continue
            p = points[on, vertex]
            differences = np.linalg.norm(p[1:] - p[:-1], axis=1)
            per_vertex_segment.append({
                "segment": int(segment),
                "hand_vertex": int(vertex),
                "frames": int(on.sum()),
                "canonical_range_mm": float(np.ptp(p, axis=0).max() * 1000),
                "max_step_mm": float(differences.max() * 1000) if len(differences) else 0.0,
                "candidate_observations": int(rec.stable_observation_count[frames[on], vertex][0]),
                "max_observation_offset_mm": float(rec.stable_dispersion_m[frames[on], vertex][0] * 1000),
            })
    return {
        "definition": "same hand vertex within one assigned stable segment; units mm",
        "vertex_segments": len(per_vertex_segment),
        "all_canonical_points_identical": all(x["canonical_range_mm"] < 1e-9 for x in per_vertex_segment),
        "max_canonical_range_mm": max((x["canonical_range_mm"] for x in per_vertex_segment), default=0.0),
        "max_canonical_step_mm": max((x["max_step_mm"] for x in per_vertex_segment), default=0.0),
        "observation_offset_percentiles_mm": (
            np.percentile([x["max_observation_offset_mm"] for x in per_vertex_segment], [0, 50, 90, 100]).tolist()
            if per_vertex_segment else []
        ),
    }


def summarize(rec: ContactRecords, info: dict, args: argparse.Namespace) -> dict:
    names = base.FINGER_NAMES
    candidate_frames = rec.candidate_mask.any(axis=1)
    stable_frames = rec.stable_mask.any(axis=1)
    per_finger = {}
    for fi, name in enumerate(names):
        raw = (rec.candidate_mask & (rec.stable_finger_id == fi)).any(axis=1)
        stable = (rec.stable_mask & (rec.stable_finger_id == fi)).any(axis=1)
        per_finger[name] = {
            "candidate_frames": int(raw.sum()),
            "candidate_transitions": _transitions(raw),
            "stable_frames": int(stable.sum()),
            "stable_episodes": _episode_count(stable),
            "stable_transitions": _transitions(stable),
            "stable_vertices_total": int((rec.stable_mask & (rec.stable_finger_id == fi)).sum()),
        }
    segments = []
    for segment in sorted(int(s) for s in np.unique(rec.segment_id) if s >= 0):
        frames = np.flatnonzero(rec.segment_id == segment)
        points = rec.stable_mask[frames].sum()
        segments.append(
            {
                "segment": segment,
                "start_frame": int(rec.frame_ids[frames[0]]),
                "end_frame": int(rec.frame_ids[frames[-1]]),
                "n_frames": int(len(frames)),
                "stable_vertices_total": int(points),
                "stable_vertices_unique": int(rec.stable_mask[frames].any(axis=0).sum()),
            }
        )
    forced = int((rec.stable_mask & ~rec.candidate_mask).sum())
    return {
        "sequence": rec.sequence_dir.name,
        "camera": rec.camera,
        "frames": int(len(rec.frame_ids)),
        "object_ycb_id": int(info["object_id"]),
        "object_name": base.YCB_NAMES.get(info["object_id"], str(info["object_id"])),
        "goal_text": rec.goal_text,
        "method": "C2Dex Sec. III-A-b contact candidate + cross-frame canonical stabilization",
        "data_adaptation": (
            "After the paper's silhouette/ray/normal candidate rule, require hand-to-object "
            "nearest-surface distance <= max_gap_mm. This rejects obvious 3-D occlusions in "
            "this DexYCB sequence; it is not a separately stated C2Dex paper step."
        ),
        "not_implemented": [
            "C2Dex Sec. III-A-c HOI optimization",
            "C2Dex Sec. III-B retargeting and residual RL",
        ],
        "assumptions": [
            "DexYCB supplies MANO and object poses; monocular HOI initialization is not rerun.",
            "Object mask is DexYCB official segmentation.",
            "Numeric segment thresholds are explicit local choices, not published C2Dex values.",
            "Articulation is measured by MANO local joint rotations; global hand-to-object "
            "pose change uses the MANO root transform, not an approximate palm frame.",
            "Stable points are segment-level targets; a stable vertex need not have an "
            "independent candidate observation in every frame.",
            "Geometric contact candidates are not force or tactile ground truth.",
        ],
        "thresholds": {
            "articulation_deg": args.articulation_deg,
            "relative_translation_mm": args.relative_translation_mm,
            "relative_rotation_deg": args.relative_rotation_deg,
            "dbscan_eps_mm": args.dbscan_eps_mm,
            "dbscan_min_samples": args.dbscan_min_samples,
            "normal_cos": args.normal_cos,
            "max_gap_mm": args.max_gap_mm,
        },
        "hand_valid_frames": int(rec.hand_valid.sum()),
        "hand_invalid_frames": np.flatnonzero(~rec.hand_valid).tolist(),
        "candidate_frames": int(candidate_frames.sum()),
        "candidate_vertices_total": int(rec.candidate_mask.sum()),
        "stable_frames": int(stable_frames.sum()),
        "stable_vertices_total": int(rec.stable_mask.sum()),
        "stable_vertices_unique": int(rec.stable_mask.any(axis=0).sum()),
        "stable_frame_candidate_absent_vertices": forced,
        "stable_inherited_ratio": float(forced / max(1, rec.stable_mask.sum())),
        "temporal_consistency": temporal_consistency_metrics(rec),
        "segments": segments,
        "per_finger": per_finger,
        "labels_file": str(args.out_dir / "labels_contact_c2dex_geometric.npz"),
        "video_file": str(args.video),
    }


def save_labels(path: Path, rec: ContactRecords) -> None:
    n = len(rec.frame_ids)
    max_points = max(1, int((rec.stable_mask & (rec.stable_finger_id >= 0)).sum(axis=1).max(initial=0)))
    points_by_finger = np.full((n, 5, max_points, 3), np.nan)
    hand_idx_by_finger = np.full((n, 5, max_points), -1, dtype=np.int32)
    counts = np.zeros((n, 5), dtype=np.int32)
    for i in range(n):
        for fi in range(5):
            indices = np.flatnonzero(rec.stable_mask[i] & (rec.stable_finger_id[i] == fi))
            counts[i, fi] = len(indices)
            if len(indices):
                points_by_finger[i, fi, :len(indices)] = rec.stable_points_obj[i, indices]
                hand_idx_by_finger[i, fi, :len(indices)] = indices
    np.savez_compressed(
        path,
        frame_ids=rec.frame_ids,
        object_pose_cam=rec.object_pose_cam,
        hand_valid=rec.hand_valid,
        hand_vertices_cam=rec.hand_vertices_cam,
        hand_normals_cam=rec.hand_normals_cam,
        hand_joints_cam=rec.hand_joints_cam,
        hand_faces=rec.hand_faces,
        candidate_mask=rec.candidate_mask,
        candidate_points_obj=rec.candidate_points_obj,
        stable_mask=rec.stable_mask,
        stable_points_obj=rec.stable_points_obj,
        stable_finger_id=rec.stable_finger_id,
        stable_observation_count=rec.stable_observation_count,
        stable_dispersion_m=rec.stable_dispersion_m,
        stable_points_by_finger=points_by_finger,
        stable_hand_idx_by_finger=hand_idx_by_finger,
        stable_counts=counts,
        segment_id=rec.segment_id,
        goal_text=np.asarray(rec.goal_text),
        finger_names=np.asarray(base.FINGER_NAMES),
    )


def render_frame(rec: ContactRecords, info: dict, i: int, image_path: Path) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    object_id = int(info["object_id"])
    seg = rec.seg_masks[i]
    ys, xs = np.where(seg == object_id)
    if len(xs):
        draw.rectangle(
            (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
            outline=(255, 190, 0, 220),
            width=2,
        )
    if rec.hand_valid[i]:
        uv, front = project_vertices(rec.hand_vertices_cam[i], info["intrinsics"])
        hand_region = render_hand_mask(
            rec.hand_vertices_cam[i], rec.hand_faces, info["intrinsics"], (w, h)
        )
        for v in np.flatnonzero(rec.candidate_mask[i]):
            if front[v] and hand_region[int(round(uv[v, 1])), int(round(uv[v, 0]))]:
                x, y = uv[v]
                if 0 <= x < w and 0 <= y < h:
                    draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(0, 180, 255, 100))
        for v in np.flatnonzero(rec.stable_mask[i]):
            if not front[v]:
                continue
            x, y = uv[v]
            if 0 <= x < w and 0 <= y < h:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 40, 40, 220))
            point_cam = canonical_to_camera(rec.stable_points_obj[i, v], rec.object_pose_cam[i])
            x2, y2 = base.project(point_cam, info["intrinsics"])
            if 0 <= x2 < w and 0 <= y2 < h:
                draw.ellipse((x2 - 3, y2 - 3, x2 + 3, y2 + 3), outline=(255, 230, 0, 240), width=2)
                if 0 <= x < w and 0 <= y < h:
                    draw.line((x, y, x2, y2), fill=(255, 230, 0, 80), width=1)

    segment = int(rec.segment_id[i])
    if segment >= 0:
        frames = np.flatnonzero(rec.segment_id == segment)
        segment_text = f"seg {segment}: frames {rec.frame_ids[frames[0]]}-{rec.frame_ids[frames[-1]]}"
    else:
        segment_text = "seg --: missing hand"
    lines = [
        f"{int(rec.frame_ids[i]):03d}  goal: {rec.goal_text}",
        f"object: {base.YCB_NAMES.get(object_id, object_id)}  {segment_text}",
        f"candidate hand verts: {int(rec.candidate_mask[i].sum())}   stable targets: {int(rec.stable_mask[i].sum())}",
        (
            f"delta: articulation {info['articulation_delta_deg'][i]:.1f} deg; "
            f"relative hand-object {info['relative_translation_delta_m'][i]*1000:.1f} mm / "
            f"{info['relative_rotation_delta_deg'][i]:.1f} deg"
            if np.isfinite(info['articulation_delta_deg'][i])
            else "delta: unavailable (first or missing-hand frame)"
        ),
        f"observed now: {int((rec.stable_mask[i] & rec.candidate_mask[i]).sum())}; inherited in segment: {int((rec.stable_mask[i] & ~rec.candidate_mask[i]).sum())}",
    ]
    for fi, finger in enumerate(base.FINGER_NAMES):
        count = int((rec.stable_mask[i] & (rec.stable_finger_id[i] == fi)).sum())
        lines.append(f"{finger:<6} stable_pts={count:3d}")
    lines.append("C2Dex candidate+canonical DBSCAN; geometric label, not force truth")
    panel_h = 12 + 12 * len(lines)
    draw.rectangle((8, 8, min(w - 8, 610), 8 + panel_h), fill=(0, 0, 0, 180))
    for k, line in enumerate(lines):
        draw.text((14, 12 + 12 * k), line, fill=(255, 255, 255, 255), font=FONT)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--video", type=Path, default=VIDEO)
    ap.add_argument("--sequence-dir", type=Path, default=SEQ)
    ap.add_argument("--camera", default=CAM)
    ap.add_argument("--mesh", type=Path, default=MESH)
    ap.add_argument("--intrinsics", type=Path, default=INTR_PATH)
    ap.add_argument("--betas", type=Path, default=BETAS_YML)
    ap.add_argument("--goal-text", default=GOAL_TEXT)
    ap.add_argument("--articulation-deg", type=float, default=20.0)
    ap.add_argument("--relative-translation-mm", type=float, default=20.0)
    ap.add_argument("--relative-rotation-deg", type=float, default=15.0)
    ap.add_argument("--dbscan-eps-mm", type=float, default=5.0)
    ap.add_argument("--dbscan-min-samples", type=int, default=3)
    ap.add_argument("--normal-cos", type=float, default=0.0)
    ap.add_argument("--max-gap-mm", type=float, default=4.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--debug-candidates", action="store_true")
    args = ap.parse_args()

    thresholds = SegmentThresholds(
        args.articulation_deg,
        args.relative_translation_mm / 1000.0,
        args.relative_rotation_deg,
    )
    rec, info = load_records(
        thresholds,
        args.dbscan_eps_mm / 1000.0,
        args.dbscan_min_samples,
        args.normal_cos,
        args.max_gap_mm / 1000.0,
        args.debug_candidates,
        args.goal_text,
        args.sequence_dir,
        args.camera,
        args.mesh,
        args.intrinsics,
        args.betas,
    )
    if args.max_frames:
        cut = min(args.max_frames, len(rec.frame_ids))
        rec = ContactRecords(
            rec.frame_ids[:cut], rec.object_pose_cam[:cut], rec.hand_valid[:cut],
            rec.hand_vertices_cam[:cut], rec.hand_normals_cam[:cut], rec.hand_joints_cam[:cut],
            rec.hand_faces, rec.candidate_mask[:cut], rec.candidate_points_obj[:cut],
            rec.stable_mask[:cut], rec.stable_points_obj[:cut], rec.stable_finger_id[:cut],
            rec.segment_id[:cut], rec.stable_observation_count[:cut],
            rec.stable_dispersion_m[:cut], rec.seg_masks[:cut], rec.sequence_dir, rec.camera, rec.goal_text,
        )
    summary = summarize(rec, info, args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.video.parent.mkdir(parents=True, exist_ok=True)
    labels_path = args.out_dir / "labels_contact_c2dex_geometric.npz"
    save_labels(labels_path, rec)
    summary_path = args.out_dir / "summary_contact_c2dex_geometric.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    frame_dir = ROOT / "data/_tmp/frames" / rec.sequence_dir.name
    frame_dir.mkdir(parents=True, exist_ok=True)
    for i, frame_id in enumerate(rec.frame_ids):
        rgb = rec.sequence_dir / rec.camera / f"color_{int(frame_id):06d}.jpg"
        render_frame(rec, info, int(i), rgb).save(frame_dir / f"frame_{int(i):04d}.png")
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", "10", "-i", str(frame_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(args.video),
        ],
        check=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
