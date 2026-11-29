"""Acceptance tests for the MANO-object SDF pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_contact_sdf_video as m


def cube() -> tuple[np.ndarray, np.ndarray]:
    v = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=float)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return v, f


class SDFTests(unittest.TestCase):
    def test_signed_distance_sign_and_closest_point(self) -> None:
        v, f = cube()
        points = np.array([[0, 0, 0], [3, 0, 0]], dtype=float)
        sdf, q, tri = m.closest_points_on_mesh(points, v, f)
        self.assertLess(sdf[0], 0.0)
        self.assertGreater(sdf[1], 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(points[1] - q[1])), 2.0, places=6)
        self.assertEqual(q.shape, (2, 3))
        self.assertEqual(tri.shape, (2,))

    def test_bowl_closest_points_are_on_mesh(self) -> None:
        v, f, _ = m.load_obj(m.MESH)
        points = np.array([[0, 0, 0.03], [0, 0, 0.5]], dtype=float)
        sdf, q, tri = m.closest_points_on_mesh(points, v, f)
        # Every returned point must lie on an actual triangle.
        tri_pts = v[f[tri]]
        edge_d = np.linalg.norm(np.cross(tri_pts[:, 1] - tri_pts[:, 0], q - tri_pts[:, 0]), axis=1)
        self.assertTrue(np.all(edge_d < 1e-5), edge_d)
        self.assertTrue(np.all(np.isfinite(sdf)))


if __name__ == "__main__":
    unittest.main()
