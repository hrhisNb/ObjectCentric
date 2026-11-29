"""Object surface geometry shared by contact feasibility and PPO.

These functions contain no IK dependency.  They are the same definitions used
by the frozen mink feasibility stage.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def object_pose(reference):
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (7,):
        raise ValueError("Expected object XYZ and quaternion wxyz")
    return Rotation.from_quat(np.r_[reference[4:], reference[3]]).as_matrix(), reference[:3]


@dataclass
class SurfaceRegion:
    mesh: trimesh.Trimesh
    center_local: np.ndarray
    normal_local: np.ndarray
    radius: float
    faces: np.ndarray
    patch: trimesh.Trimesh
    points_local: np.ndarray

    @classmethod
    def from_points(cls, mesh, points, radius, normal_hint=None):
        points = np.asarray(points, dtype=float)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            raise ValueError("No finite contact points")
        if radius <= 0:
            raise ValueError("Region radius must be positive")
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        seed = points[int(np.argmin(distances.sum(axis=1)))]
        closest, _, face = trimesh.proximity.closest_point(mesh, seed[None, :])
        center = np.asarray(closest[0], dtype=float)
        face_index = int(face[0])
        raw_normal = np.array(mesh.face_normals[face_index], dtype=float, copy=True)
        raw_normal /= np.linalg.norm(raw_normal)
        normal = raw_normal.copy()
        flipped = False
        if normal_hint is not None:
            hint = np.asarray(normal_hint, dtype=float)
            hint /= np.linalg.norm(hint)
            if np.dot(normal, hint) < 0:
                normal = -normal
                flipped = True

        vertices = np.asarray(mesh.vertices)
        mesh_faces = np.asarray(mesh.faces)
        face_normals = np.asarray(mesh.face_normals, dtype=float)
        face_normals = face_normals / np.maximum(
            np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12
        )
        all_inside = np.all(
            np.linalg.norm(vertices[mesh_faces] - center, axis=2) <= radius,
            axis=1,
        )
        same_side = (face_normals @ raw_normal) > 0.3
        candidate_ids = set(np.where(all_inside & same_side)[0].tolist())
        if not candidate_ids:
            raise ValueError(f"No same-side object faces inside the {radius * 1000:g} mm region")

        start_face = (
            face_index
            if face_index in candidate_ids
            else min(
                candidate_ids,
                key=lambda idx: float(np.linalg.norm(mesh.triangles_center[idx] - center)),
            )
        )
        adjacency = {}
        for left, right in mesh.face_adjacency:
            left_i, right_i = int(left), int(right)
            if left_i in candidate_ids and right_i in candidate_ids:
                adjacency.setdefault(left_i, []).append(right_i)
                adjacency.setdefault(right_i, []).append(left_i)
        visited = {start_face}
        queue = deque([start_face])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency.get(current, ()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        selected_ids = np.array(sorted(visited), dtype=int)

        patch_faces = mesh_faces[selected_ids][:, ::-1] if flipped else mesh_faces[selected_ids]
        patch = trimesh.Trimesh(vertices=vertices, faces=patch_faces, process=False)
        region_points = points[np.linalg.norm(points - center, axis=1) <= radius]
        return cls(
            mesh=mesh,
            center_local=center,
            normal_local=normal,
            radius=float(radius),
            faces=selected_ids,
            patch=patch,
            points_local=region_points,
        )