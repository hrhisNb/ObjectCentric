"""Acceptance tests for the C2Dex-style temporal contact stabilization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_contact_c2dex as m


class TemporalContactTests(unittest.TestCase):
    def test_default_object_mesh_uses_dexycb_official_coordinate_convention(self) -> None:
        self.assertEqual(m.MESH.name, "textured_simple.obj")
        self.assertEqual(m.MESH.parent.name, "024_bowl")
        self.assertTrue(m.MESH.is_file())

    def test_dominant_cluster_medoid_rejects_spatial_outlier(self) -> None:
        points = np.array(
            [[0.000, 0, 0], [0.001, 0, 0], [0.002, 0, 0], [0.020, 0, 0]],
            dtype=float,
        )
        medoid = m.dominant_cluster_medoid(points, eps_m=0.005, min_samples=3)
        self.assertIsNotNone(medoid)
        self.assertLess(float(np.linalg.norm(medoid)), 0.003)

    def test_segment_frames_splits_on_articulation_change(self) -> None:
        articulation = np.array([0.0, 2.0, 25.0, 1.0])
        translation = np.zeros(4)
        rotation = np.zeros(4)
        valid = np.ones(4, dtype=bool)
        segments = m.segment_frames(
            articulation,
            translation,
            rotation,
            valid,
            m.SegmentThresholds(articulation_deg=10.0),
        )
        np.testing.assert_array_equal(segments, [0, 0, 1, 1])

    def test_segment_frames_marks_missing_hand_as_unassigned(self) -> None:
        valid = np.array([False, True, True, False, True])
        segments = m.segment_frames(
            np.zeros(5), np.zeros(5), np.zeros(5), valid, m.SegmentThresholds()
        )
        np.testing.assert_array_equal(segments, [-1, 0, 0, -1, 1])

    def test_mano_local_rotation_change_is_not_inferred_from_joint_points(self) -> None:
        from scipy.spatial.transform import Rotation
        r0 = np.eye(3)
        r1 = Rotation.from_rotvec([0.0, 0.0, np.pi / 2]).as_matrix()
        joints = np.repeat(np.eye(3)[None, None], 15, axis=1).repeat(2, axis=0)
        joints[0, 4] = r0
        joints[1, 4] = r1
        angle = m.mano_articulation_change_deg(joints[0], joints[1])
        self.assertAlmostEqual(angle, 90.0, places=5)

    def test_global_transform_matches_mano_root_and_center(self) -> None:
        mano = m.sdf.load_mano(m.MANO_DIR)
        betas = m.sdf.load_betas(m.BETAS_YML)
        z = np.load(m.SEQ / m.CAM / "labels_000035.npz")
        pose = z["pose_m"][0].astype(np.float32)
        _, decoded_joints = m.sdf.hand_for_frame(mano, pose, betas)
        transform = m.mano_global_transform(pose, decoded_joints)
        from scipy.spatial.transform import Rotation
        expected_rotation = Rotation.from_rotvec(pose[:3]).as_matrix()
        np.testing.assert_allclose(transform[:3, :3], expected_rotation, atol=1e-6)
        np.testing.assert_allclose(transform[:3, 3], decoded_joints[0], atol=1e-6)

    def test_relative_global_hand_transform_cancels_common_translation(self) -> None:
        hand = np.eye(4)
        obj0 = np.eye(4)
        obj1 = np.eye(4)
        obj1[:3, 3] = [0.02, 0.0, 0.0]
        translation, rotation = m.relative_global_hand_change(hand, hand, obj0, obj1)
        self.assertAlmostEqual(translation, 0.02, places=6)
        self.assertAlmostEqual(rotation, 0.0, places=6)

    def test_stabilize_contacts_returns_evidence_count_and_dispersion(self) -> None:
        observations = np.zeros((3, 1, 3))
        observations[:, 0] = [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.003, 0.0, 0.0]]
        _, mask, counts, spread = m.stabilize_contacts(
            observations, np.ones((3, 1), dtype=bool), np.zeros(3, dtype=int),
            eps_m=0.005, min_samples=3,
        )
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(counts, 3)
        np.testing.assert_allclose(spread, 0.002, atol=1e-12)

    def test_stabilize_contacts_persists_one_segment_medoid(self) -> None:
        observations = np.full((3, 2, 3), np.nan)
        observations[:, 0, :] = [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.020, 0.0, 0.0]]
        observations[:, 1, :] = [[0.0, 0.1, 0.0], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]]
        candidate = np.isfinite(observations).all(axis=2)
        segments = np.array([0, 0, 0])
        # 单点可以形成 min_samples=1 的簇；不能凭空要求它满足 2 次观测。
        stable_points, stable_mask, _, _ = m.stabilize_contacts(
            observations, candidate, segments, eps_m=0.005, min_samples=1
        )
        np.testing.assert_array_equal(stable_mask[:, 0], [True, True, True])
        np.testing.assert_allclose(
            stable_points[:, 0, :], stable_points[0, 0, :][None, :].repeat(3, axis=0)
        )
        np.testing.assert_array_equal(stable_mask[:, 1], [True, True, True])
        self.assertLess(float(np.linalg.norm(stable_points[0, 0] - observations[0, 0])), 0.003)

    def test_stabilize_contacts_does_not_label_vertex_without_cluster(self) -> None:
        observations = np.zeros((2, 1, 3))
        observations[:, 0, :] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        stable_points, stable_mask, _, _ = m.stabilize_contacts(
            observations,
            np.ones((2, 1), dtype=bool),
            np.array([0, 0]),
            eps_m=0.005,
            min_samples=3,
        )
        self.assertFalse(bool(stable_mask.any()))
        self.assertTrue(np.isnan(stable_points).all())

    def test_vertex_normals_preserve_native_winding_not_centroid_direction(self) -> None:
        # The centroid lies at the origin; flipping on its dot product would
        # reverse valid native face normals on this asymmetric hand topology.
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        faces = np.array([[0, 1, 2]])
        normals = m.vertex_normals(vertices, faces)
        np.testing.assert_allclose(normals, np.array([[0.0, 0.0, 1.0]] * 3 + [[0.0, 0.0, 0.0]]))

    def test_candidate_requires_three_dimensional_surface_support(self) -> None:
        # At a 50 mm gap the point is an occlusion candidate, not contact.
        gap = np.array([0.050, 0.001, 0.002])
        nearest = np.array([[0.0, 0.0, 1.05], [1.0, 0.0, 1.001], [0.0, 1.0, 1.002]])
        supported = m.contact_support_mask(gap, max_gap_m=0.004)
        np.testing.assert_array_equal(supported, [False, True, True])

    def test_mano_raw_faces_have_outward_signed_volume(self) -> None:
        # Native MANO winding must not be flipped by a non-convex centroid heuristic.
        mano = m.sdf.load_mano(m.MANO_DIR)
        faces = mano.th_faces.detach().cpu().numpy().astype(np.int32)
        z = np.load(m.SEQ / m.CAM / "labels_000035.npz")
        vertices, _ = m.sdf.hand_for_frame(mano, z["pose_m"][0].astype(np.float32), m.sdf.load_betas(m.BETAS_YML))
        tri = vertices[faces]
        volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
        self.assertGreater(float(volume), 0.0)
        normals = m.vertex_normals(vertices, faces)
        face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12)
        # Every vertex normal is an average of its native incident face normals.
        face_id = 0
        for v in faces[face_id]:
            self.assertGreater(float(normals[v] @ face_normals[face_id]), 0.0)

    def test_hand_mask_uses_width_height_frame_size(self) -> None:
        # A point behind the triangle plane projects onto pixel (5, 3).
        vertices = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
        faces = np.array([[0, 1, 2]])
        intr = {"fx": 1.0, "fy": 1.0, "ppx": 5.0, "ppy": 3.0}
        mask = m.render_hand_mask(vertices, faces, intr, (640, 480))
        self.assertEqual(mask.shape, (480, 640))
        self.assertEqual(int(mask[3, 5]), 255)

    def test_ray_mesh_intersection_returns_nearest_surface(self) -> None:
        # Unit cube occupying z in [1, 2]; a camera ray along +z must hit z=1.
        v = np.array(
            [
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                [-1, -1, 2], [1, -1, 2], [1, 1, 2], [-1, 1, 2],
            ],
            dtype=float,
        )
        f = np.array(
            [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            ],
            dtype=int,
        )
        t, tri = m.ray_mesh_intersections(
            np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), v, f
        )
        self.assertAlmostEqual(float(t[0]), 1.0, places=6)
        self.assertGreaterEqual(int(tri[0]), 0)

    def test_canonical_to_camera_round_trip(self) -> None:
        pose = np.eye(4)
        pose[:3, 3] = [0.1, -0.2, 0.8]
        point = np.array([0.01, 0.02, 0.03])
        camera_point = m.canonical_to_camera(point, pose)
        recovered = m.camera_to_canonical(camera_point, pose)
        np.testing.assert_allclose(recovered, point, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
