import unittest
from pathlib import Path

import mink
import mujoco
import numpy as np
import trimesh

from sim.solve_object_contact import (
    CollisionStepLimit,
    PadNormalTask,
    SurfaceRegion,
    object_pose,
    partition_collision_pairs,
    project_to_region,
)


def grid_mesh(slope=0.0, step=0.01):
    coordinates = np.arange(-0.03, 0.031, step)
    vertices = []
    for x in coordinates:
        for y in coordinates:
            vertices.append([x, y, slope * x])
    vertices = np.asarray(vertices)
    row = len(coordinates)
    faces = []
    for i in range(row - 1):
        for j in range(row - 1):
            a = i * row + j
            b = (i + 1) * row + j
            faces.append([a, b, b + 1])
            faces.append([a, b + 1, a + 1])
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)


class PadNormalTaskTest(unittest.TestCase):
    def test_aligned_normal_has_zero_error_and_leaves_twist_unconstrained(self):
        xml = """
        <mujoco>
          <worldbody>
            <body name="b">
              <freejoint/>
              <inertial mass="1" pos="0 0 0" diaginertia="0.1 0.1 0.1"/>
              <site name="pad" size="0.001"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[:] = [0, 0, 0, 1, 0, 0, 0]
        mujoco.mj_forward(model, data)
        configuration = mink.Configuration(model)
        task = PadNormalTask(model, "pad", cost=1.0)
        task.update_target(np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(task.compute_error(configuration), 0.0, atol=1e-12)
        jacobian = task.compute_jacobian(configuration)
        angular = jacobian[:, 3:6]
        self.assertEqual(np.linalg.matrix_rank(angular, tol=1e-9), 2)
        np.testing.assert_allclose(angular @ np.array([0.0, 0.0, 1.0]), 0.0, atol=1e-12)

    def test_near_opposite_normal_has_a_large_error_instead_of_stalling(self):
        import mink
        import mujoco
        angle = np.pi - 0.01
        xml = f"""
        <mujoco>
          <worldbody>
            <body name="b">
              <freejoint/>
              <inertial mass="1" pos="0 0 0" diaginertia="0.1 0.1 0.1"/>
              <site name="pad" size="0.001" quat="{np.cos(angle/2):.12f} {np.sin(angle/2):.12f} 0 0"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[:] = [0, 0, 0, 1, 0, 0, 0]
        mujoco.mj_forward(model, data)
        task = PadNormalTask(model, "pad", cost=1.0)
        task.update_target(np.array([0.0, 0.0, 1.0]))
        error = task.compute_error(mink.Configuration(model))
        self.assertGreater(float(np.linalg.norm(error)), 3.0)

    def test_misaligned_normal_produces_two_tangent_error_components(self):
        xml = """
        <mujoco>
          <worldbody>
            <body name="b">
              <freejoint/>
              <inertial mass="1" pos="0 0 0" diaginertia="0.1 0.1 0.1"/>
              <site name="pad" size="0.001"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[:] = [0, 0, 0, 1, 0, 0, 0]
        mujoco.mj_forward(model, data)
        task = PadNormalTask(model, "pad", cost=1.0)
        task.update_target(np.array([1.0, 0.0, 0.0]))
        error = task.compute_error(mink.Configuration(model))
        self.assertAlmostEqual(float(np.linalg.norm(error)), np.pi / 2, delta=1e-9)


class SurfaceRegionTest(unittest.TestCase):
    def setUp(self):
        self.mesh = grid_mesh()
        rng = np.random.default_rng(0)
        points = rng.uniform(-0.005, 0.005, size=(20, 3))
        points[:, 2] = 0.0
        self.region = SurfaceRegion.from_points(self.mesh, points, radius=0.01)

    def test_exact_target_stays_on_region_center(self):
        target = project_to_region(
            self.region,
            pad_local=np.array([0.006, 0.0, 0.003]),
            mode="exact-point",
            clearance=0.0005,
        )
        np.testing.assert_allclose(target.surface_point, self.region.center_local, atol=1e-12)
        np.testing.assert_allclose(target.pad_point, self.region.center_local + [0, 0, 0.0005])
        np.testing.assert_allclose(target.normal, [0, 0, 1], atol=1e-12)
        self.assertAlmostEqual(
            target.center_distance,
            np.linalg.norm(np.array([0.006, 0.0, 0.003]) - self.region.center_local),
            delta=1e-12,
        )

    def test_soft_target_projects_to_true_surface_without_pulling_to_center(self):
        pad_local = np.array([0.006, 0.0, 0.003])
        target = project_to_region(self.region, pad_local, mode="soft-region", clearance=0.0005)
        np.testing.assert_allclose(target.surface_point, [0.006, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(target.pad_point, [0.006, 0.0, 0.0005], atol=1e-9)
        self.assertAlmostEqual(
            target.center_distance,
            np.linalg.norm(pad_local - self.region.center_local),
            delta=1e-12,
        )
        self.assertGreater(np.linalg.norm(target.surface_point - self.region.center_local), 0.001)

    def test_soft_target_clamps_projection_inside_radius(self):
        target = project_to_region(
            self.region,
            pad_local=np.array([0.03, 0.0, 0.003]),
            mode="soft-region",
            clearance=0.0,
        )
        self.assertLessEqual(
            float(np.linalg.norm(target.surface_point - self.region.center_local)),
            self.region.radius + 1e-9,
        )

    def test_projected_target_uses_the_true_local_face_normal(self):
        slope = 0.5
        mesh = grid_mesh(slope=slope, step=0.005)
        points = np.array([[-0.002, 0.0, -0.001], [0.0, 0.0, 0.0], [0.002, 0.0, 0.001]])
        region = SurfaceRegion.from_points(mesh, points, radius=0.01)
        target = project_to_region(
            region,
            pad_local=np.array([0.006, 0.0, 0.004]),
            mode="soft-region",
            clearance=0.0,
        )
        expected = np.array([-slope, 0.0, 1.0])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(target.normal, expected, atol=1e-6)

    def test_region_normal_hint_keeps_face_normal_on_the_hand_side(self):
        mesh = grid_mesh(step=0.005)
        points = np.array([[-0.002, 0.0, 0.0], [0.0, 0.0, 0.0], [0.002, 0.0, 0.0]])
        region = SurfaceRegion.from_points(mesh, points, radius=0.01, normal_hint=[0.0, 0.0, -1.0])
        np.testing.assert_allclose(region.normal_local, [0.0, 0.0, -1.0], atol=1e-12)
        target = project_to_region(region, np.array([0.0, 0.0, 0.004]), "soft-region", 0.0)
        np.testing.assert_allclose(target.normal, [0.0, 0.0, -1.0], atol=1e-12)

    def test_region_center_is_on_mesh(self):
        closest, distance, _ = trimesh.proximity.closest_point(
            self.mesh, self.region.center_local[None, :]
        )
        self.assertLess(float(distance[0]), 1e-9)
        np.testing.assert_allclose(closest[0], self.region.center_local, atol=1e-9)


class PoseTest(unittest.TestCase):
    def test_object_pose_round_trip_uses_wxyz_quaternion(self):
        reference = np.array([0.02, -0.03, 0.15, 0.5, 0.5, -0.5, 0.5])
        point = np.array([0.03, 0.01, -0.02])
        rotation, translation = object_pose(reference)
        local = rotation.T @ (rotation @ point + translation - translation)
        np.testing.assert_allclose(local, point, atol=1e-12)


class CollisionPartitionTest(unittest.TestCase):
    def test_target_fingertips_are_excluded_from_non_target_limits(self):
        pairs = [
            (1, 9, "collision_hand_right_thumb_0", "right_object_5"),
            (2, 9, "collision_hand_right_thumb_1", "right_object_5"),
            (3, 9, "collision_hand_right_palm_0", "right_object_5"),
        ]
        target, other = partition_collision_pairs(
            pairs,
            {
                "collision_hand_right_thumb_0",
                "collision_hand_right_index_0",
                "collision_hand_right_middle_0",
            },
        )
        self.assertEqual(target, [pairs[0]])
        self.assertEqual(other, pairs[1:])


class CollisionNormalTest(unittest.TestCase):
    def test_penetrated_palm_normal_still_pushes_toward_separation(self):
        from tools.check_collision_limit_palm import make_setup

        model, data, q, _, palm, object_geom, target, _ = make_setup()
        configuration = mink.Configuration(model, q=q)
        data = configuration.data
        task = mink.FrameTask(
            "right_palm", "site", position_cost=10.0, orientation_cost=100.0
        )
        task.set_target(
            mink.SE3.from_rotation_and_translation(
                mink.SO3.from_matrix(data.site("right_palm").xmat.reshape(3, 3)),
                target,
            )
        )
        velocity = mink.solve_ik(
            configuration, [task], 0.001, "daqp", damping=1e-5, limits=[]
        )
        object_qpos = data.qpos[model.jnt_qposadr[model.joint("right_object_joint").id]:].copy()
        object_dof = model.jnt_dofadr[model.joint("right_object_joint").id]
        velocity[object_dof:object_dof + 6] = 0.0
        configuration.integrate_inplace(velocity, 0.001)
        data.qpos[model.jnt_qposadr[model.joint("right_object_joint").id]:] = object_qpos
        mujoco.mj_forward(model, data)
        fromto = np.empty(6)
        distance = mujoco.mj_geomDistance(model, data, palm, object_geom, 0.1, fromto)
        self.assertLess(distance, 0.0)
        separated_normal = (fromto[:3] - fromto[3:]) / np.linalg.norm(fromto[:3] - fromto[3:])
        limit = CollisionStepLimit(
            model, [(palm, object_geom, "", "")], 0.002, 0.1
        )
        constraint = limit.compute_qp_inequalities(configuration, 0.001)
        measured_normal = constraint.G[0, :3] / np.linalg.norm(constraint.G[0, :3])
        self.assertGreater(float(measured_normal @ separated_normal), 0.99)


class CollisionTangentTest(unittest.TestCase):
    def test_tangent_state_keeps_the_last_separating_normal(self):
        from tools.check_collision_limit_palm import make_setup

        model, data, q, _, palm, object_geom, target, _ = make_setup()
        configuration = mink.Configuration(model, q=q)
        data = configuration.data
        task = mink.FrameTask(
            "right_palm", "site", position_cost=10.0, orientation_cost=100.0
        )
        task.set_target(
            mink.SE3.from_rotation_and_translation(
                mink.SO3.from_matrix(data.site("right_palm").xmat.reshape(3, 3)),
                target,
            )
        )
        limit = CollisionStepLimit(model, [(palm, object_geom, "", "")], 0.002, 0.1)
        object_qpos = data.qpos[model.jnt_qposadr[model.joint("right_object_joint").id]:].copy()
        object_dof = model.jnt_dofadr[model.joint("right_object_joint").id]
        fromto = np.empty(6)
        prior_normal = None
        for _ in range(12):
            distance = mujoco.mj_geomDistance(
                model, data, palm, object_geom, 0.1, fromto
            )
            constraint = limit.compute_qp_inequalities(configuration, 0.001)
            current_normal = constraint.G[0, :3] / np.linalg.norm(
                constraint.G[0, :3]
            )
            if distance <= 0.0 and prior_normal is not None:
                self.assertGreater(float(current_normal @ prior_normal), 0.99)
                return
            prior_normal = current_normal
            velocity = mink.solve_ik(
                configuration, [task], 0.001, "daqp", damping=1e-5, limits=[limit]
            )
            velocity[object_dof:object_dof + 6] = 0.0
            configuration.integrate_inplace(velocity, 0.001)
            data.qpos[model.jnt_qposadr[model.joint("right_object_joint").id]:] = object_qpos
            mujoco.mj_forward(model, data)
        self.fail("the palm never reached the tangent state")


class CollisionPairNormalIsolationTest(unittest.TestCase):
    def test_two_pairs_keep_independent_last_normals(self):
        xml = """
        <mujoco>
          <worldbody>
            <body name="palm_a">
              <freejoint name="palm_a_joint"/>
              <inertial mass="1" pos="0 0 0" diaginertia="0.1 0.1 0.1"/>
              <geom name="palm_a" type="box" size="0.01 0.01 0.01" pos="0 0 0.05"/>
            </body>
            <body name="palm_b">
              <freejoint name="palm_b_joint"/>
              <inertial mass="1" pos="0 0 0" diaginertia="0.1 0.1 0.1"/>
              <geom name="palm_b" type="box" size="0.01 0.01 0.01"
                    pos="0.05 0 0" quat="0.70710678 0.70710678 0 0"/>
            </body>
            <body name="right_object">
              <freejoint name="right_object_joint"/>
              <inertial mass="1" pos="0 0 0" diaginertia="0.1 0.1 0.1"/>
              <geom name="object_a" type="box" size="0.01 0.01 0.01"/>
              <geom name="object_b" type="box" size="0.01 0.01 0.01"
                    quat="0.70710678 0.70710678 0 0"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        model.geom_contype[:] = 1
        model.geom_conaffinity[:] = 1
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        configuration = mink.Configuration(model, q=data.qpos)
        pairs = [
            (
                model.geom("palm_a").id,
                model.geom("object_a").id,
                "palm_a",
                "object_a",
            ),
            (
                model.geom("palm_b").id,
                model.geom("object_b").id,
                "palm_b",
                "object_b",
            ),
        ]
        limit = CollisionStepLimit(model, pairs, 0.002, 0.1)
        separated = limit.compute_qp_inequalities(configuration, 0.001)
        prior = separated.G / np.linalg.norm(separated.G, axis=1, keepdims=True)
        probe = np.empty(6)
        witness_normals = []
        for g1, g2, _, _ in pairs:
            mujoco.mj_geomDistance(model, data, g1, g2, 0.1, probe)
            normal = (probe[3:] - probe[:3]) / np.linalg.norm(probe[3:] - probe[:3])
            witness_normals.append(normal)
        self.assertLess(float(witness_normals[0] @ witness_normals[1]), 0.9)

        joint_b = model.joint("palm_b_joint")
        data.qpos[joint_b.qposadr] = -0.045
        configuration.update(q=data.qpos)
        mujoco.mj_forward(model, configuration.data)
        fromto = np.empty(6)
        distance_b = mujoco.mj_geomDistance(
            model, configuration.data, pairs[1][0], pairs[1][1], 0.1, fromto
        )
        self.assertLess(distance_b, 0.0)
        penetrating = limit.compute_qp_inequalities(configuration, 0.001)
        current = penetrating.G / np.linalg.norm(
            penetrating.G, axis=1, keepdims=True
        )
        self.assertGreater(float(current[0] @ prior[0]), 0.99)
        self.assertGreater(float(current[1] @ prior[1]), 0.99)


if __name__ == "__main__":
    unittest.main()