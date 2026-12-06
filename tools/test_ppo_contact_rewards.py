"""Tests for the physics-contact PPO reward and observation contracts."""

import unittest

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim.ppo_contact_rewards import (
    StableLiftSuccessTracker,
    action_smoothness_reward,
    build_observation,
    contact_reward,
    contact_terms,
    contact_track_gate,
    object_follow_reward,
    sample_patch,
)


def flat_patch(radius=0.01, sample_step=0.001):
    axis = np.arange(-radius, radius + 0.5 * sample_step, sample_step)
    vertices = np.array([[x, y, 0.0] for x in axis for y in axis])
    row = len(axis)
    faces = []
    for i in range(row - 1):
        for j in range(row - 1):
            a = i * row + j
            b = (i + 1) * row + j
            faces.append([a, b, b + 1])
            faces.append([a, b + 1, a + 1])
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)
    return mesh


class ContactRewardTest(unittest.TestCase):
    def setUp(self):
        self.mesh = flat_patch()
        points = np.array([[-0.002, 0.0, 0.0], [0.0, 0.0, 0.0], [0.002, 0.0, 0.0]])
        from sim.contact_geometry import SurfaceRegion

        self.region = SurfaceRegion.from_points(self.mesh, points, radius=0.01)
        self.patch = sample_patch(self.region, n_points=96, seed=0)
        self.objects = np.repeat(self.patch.points[None], 3, axis=0)
        self.obj_normals = np.repeat(self.patch.normals[None], 3, axis=0)

    def evaluate(self, points, normals):
        return contact_reward(
            np.asarray(points, dtype=float),
            np.asarray(normals, dtype=float),
            self.objects,
            self.obj_normals,
        )

    def test_hovering_50mm_above_patch_keeps_a_broad_but_smaller_reward(self):
        result = self.evaluate(
            [[0.0, 0.0, 0.05], [0.0, 0.0, 0.05], [0.0, 0.0, 0.05]],
            [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]],
        )
        self.assertAlmostEqual(float(result.distances[0]), 0.05, delta=1e-4)
        self.assertAlmostEqual(float(result.reward), 0.5537, delta=0.02)
        self.assertLess(float(result.reward), 0.65)

    def test_100mm_hover_has_no_far_distance_dead_zone(self):
        result = self.evaluate(
            [[0.0, 0.0, 0.10]] * 3,
            [[0.0, 0.0, -1.0]] * 3,
        )
        self.assertAlmostEqual(float(result.reward), 0.3227, delta=0.02)
        self.assertGreater(float(result.reward), 0.25)

    def test_surface_contact_inside_patch_is_near_two(self):
        result = self.evaluate(
            [[0.005, 0.003, 0.0005], [0.0, 0.0, 0.0005], [-0.004, -0.002, 0.0005]],
            [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]],
        )
        self.assertTrue(np.all(result.distances < 0.002))
        self.assertGreater(float(result.reward), 1.9)
        self.assertLessEqual(float(result.reward), 2.0 + 1e-9)

    def test_tangent_inside_patch_has_no_extra_distance_penalty(self):
        center = self.evaluate(
            [[0.0, 0.0, 0.0005]] * 3,
            [[0.0, 0.0, -1.0]] * 3,
        )
        off_center = self.evaluate(
            [[0.006, 0.003, 0.0005]] * 3,
            [[0.0, 0.0, -1.0]] * 3,
        )
        self.assertAlmostEqual(
            float(center.reward), float(off_center.reward), delta=0.02
        )

    def test_wrong_pad_normal_keeps_only_the_broad_distance_term(self):
        result = self.evaluate(
            [[0.0, 0.0, 0.0005]] * 3,
            [[0.0, 0.0, 1.0]] * 3,
        )
        self.assertAlmostEqual(float(result.reward), 0.4716, delta=0.02)
        aligned = self.evaluate(
            [[0.0, 0.0, 0.0005]] * 3,
            [[0.0, 0.0, -1.0]] * 3,
        )
        self.assertGreater(float(aligned.reward), float(result.reward) + 1.4)

    def test_sampled_patch_is_inside_region_and_unit_normals(self):
        self.assertEqual(self.patch.points.shape, (96, 3))
        self.assertLessEqual(
            float(np.max(np.linalg.norm(self.patch.points - self.region.center_local, axis=1))),
            self.region.radius + 1e-6,
        )
        np.testing.assert_allclose(
            np.linalg.norm(self.patch.normals, axis=1), 1.0, atol=1e-9
        )

    def test_synergy_kernel_strongly_prefers_opposed_inner_and_outer_contact(self):
        far = [0.0, 0.0, 0.20]
        mid = [0.0, 0.0, 0.035]
        near = [0.0, 0.0, 0.0005]
        good_n = [0.0, 0.0, -1.0]
        bad_n = [0.0, 0.0, 1.0]
        both = self.evaluate([near, near, near], [good_n, good_n, good_n]).reward
        outer_only = self.evaluate([far, near, near], [bad_n, good_n, good_n]).reward
        inner_only = self.evaluate([near, far, far], [good_n, bad_n, bad_n]).reward
        thumb_hover_outer_touch = self.evaluate([mid, near, near], [good_n, good_n, good_n]).reward
        index_only = self.evaluate([far, near, far], [bad_n, good_n, bad_n]).reward
        middle_only = self.evaluate([far, far, near], [bad_n, bad_n, good_n]).reward
        self.assertAlmostEqual(index_only, middle_only, delta=1e-6)
        self.assertAlmostEqual(inner_only, outer_only, delta=1e-6)
        self.assertLess(outer_only, 0.85)
        self.assertLess(thumb_hover_outer_touch, 1.35)
        self.assertGreater(both, outer_only + 1.1)
        self.assertGreater(both, thumb_hover_outer_touch + 0.6)


class ContactTermsTest(unittest.TestCase):
    def test_only_paper_uses_follow_reward_and_all_contact_modes_keep_binary(self):
        geometry, binary = contact_terms("paper-Rf", 1.75, True)
        self.assertEqual(geometry, 0.0)
        self.assertEqual(binary, 1.0)
        for mode in ("exact-point", "soft-region"):
            geometry, binary = contact_terms(mode, 1.75, True)
            self.assertEqual(geometry, 1.75)
            self.assertEqual(binary, 1.0)
        geometry, binary = contact_terms("no-contact-control", 1.75, True)
        self.assertEqual(geometry, 0.0)
        self.assertEqual(binary, 0.0)

    def test_binary_contact_requires_thumb_and_another_finger(self):
        geometry, binary = contact_terms("soft-region", 1.2, False)
        self.assertEqual(geometry, 1.2)
        self.assertEqual(binary, 0.0)


class ObjectFollowRewardTest(unittest.TestCase):
    def setUp(self):
        self.identity = np.eye(3)
        self.origin = np.zeros(3)

    def test_aligned_object_receives_full_two(self):
        reward = object_follow_reward(
            self.origin, self.identity, self.origin, self.identity
        )
        self.assertAlmostEqual(reward, 2.0, delta=1e-9)

    def test_position_error_of_ten_centimetres_uses_base_kernel(self):
        reward = object_follow_reward(
            np.array([0.1, 0.0, 0.0]),
            self.identity,
            self.origin,
            self.identity,
        )
        expected = 1.5 * np.exp(-0.4) + 0.5
        self.assertAlmostEqual(reward, expected, delta=1e-9)

    def test_orientation_term_is_additive_and_bounded(self):
        angle = 0.5
        rotation = Rotation.from_rotvec([0.0, 0.0, angle]).as_matrix()
        reward = object_follow_reward(
            self.origin, rotation, self.origin, self.identity
        )
        self.assertAlmostEqual(reward, 1.5 + 0.5 * np.exp(-1.0), delta=1e-9)

    def test_net_gain_is_zero_when_static_and_positive_when_tracking(self):
        target = np.array([0.0, 0.0, 0.30])
        static_r = object_follow_reward(
            self.origin,
            self.identity,
            target,
            self.identity,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertEqual(static_r, 0.0)

        worse_r = object_follow_reward(
            np.array([0.0, 0.0, -0.02]),
            self.identity,
            target,
            self.identity,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertEqual(worse_r, 0.0)

        lifted_r = object_follow_reward(
            np.array([0.0, 0.0, 0.15]),
            self.identity,
            target,
            self.identity,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertGreater(lifted_r, 0.5)
        self.assertLessEqual(lifted_r, 2.0)

        oracle_r = object_follow_reward(
            target,
            self.identity,
            target,
            self.identity,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertGreater(oracle_r, lifted_r)
        self.assertAlmostEqual(oracle_r, 2.0, delta=1e-9)

    def test_multiplicative_ro_blocks_in_place_tilt_arbitrage_and_rewards_real_lift(self):
        target_pos = np.array([0.0, 0.0, 0.30])
        target_rot = Rotation.from_euler("x", np.radians(26.0)).as_matrix()

        in_place_tilt = object_follow_reward(
            np.array([0.0, 0.0, 0.015]),
            target_rot,
            target_pos,
            target_rot,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertLess(in_place_tilt, 0.15)

        tilted_lift_rot = target_rot @ Rotation.from_euler("y", np.radians(70.0)).as_matrix()
        lifted_tilted = object_follow_reward(
            np.array([0.0, 0.0, 0.10]),
            tilted_lift_rot,
            target_pos,
            target_rot,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        lifted_upright = object_follow_reward(
            np.array([0.0, 0.0, 0.10]),
            target_rot,
            target_pos,
            target_rot,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertGreater(lifted_tilted, 0.25)
        self.assertGreater(lifted_tilted, in_place_tilt)
        self.assertGreater(lifted_upright, 2.0 * lifted_tilted)

    def test_multiplicative_ro_supports_flat_zero_rotation_tasks(self):
        target_pos = np.array([0.0, 0.0, 0.20])
        level_r = object_follow_reward(
            target_pos,
            self.identity,
            target_pos,
            self.identity,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertAlmostEqual(level_r, 2.0, delta=1e-9)

        tipped_rot = Rotation.from_euler("x", np.radians(90.0)).as_matrix()
        tipped_r = object_follow_reward(
            target_pos,
            tipped_rot,
            target_pos,
            self.identity,
            origin_position=self.origin,
            origin_rotation=self.identity,
        )
        self.assertAlmostEqual(tipped_r, 0.6, delta=1e-9)


class ContactTrackGateTest(unittest.TestCase):
    def test_near_origin_grasp_stays_unity_while_early_catapult_or_flip_decays(self):
        self.assertAlmostEqual(contact_track_gate(0.0, 0.02, 0.30), 1.0, delta=1e-12)
        self.assertLess(contact_track_gate(0.0, 0.24, 0.0), 0.20)
        self.assertLess(contact_track_gate(0.20, 0.01, np.pi), 0.02)

    def test_lift_phase_uses_3d_error_with_3cm_deadband_and_zero_floor(self):
        self.assertAlmostEqual(contact_track_gate(0.10, 0.0), 1.0, delta=1e-12)
        self.assertAlmostEqual(contact_track_gate(0.10, 0.03), 1.0, delta=1e-12)
        expected = np.exp(-8.0 * (0.30 - 0.03))
        self.assertAlmostEqual(contact_track_gate(0.30, 0.30), expected, delta=1e-12)
        self.assertLess(contact_track_gate(0.30, 0.30), 0.15)


class ActionSmoothnessTest(unittest.TestCase):
    def test_shape_magnitude_and_change_penalty(self):
        action = np.full(4, 0.5)
        previous = np.zeros(4)
        first = action_smoothness_reward(action, previous)
        self.assertAlmostEqual(first, -0.05 * 0.25 - 0.05 * 0.25, delta=1e-12)
        second = action_smoothness_reward(action, action)
        self.assertAlmostEqual(second, -0.05 * 0.25, delta=1e-12)

    def test_formula_is_not_mode_dependent(self):
        action = np.array([1.0, -1.0, 0.0, 0.5])
        previous = np.array([0.5, -0.5, 0.0, 0.0])
        expected = -0.05 * np.mean(action**2) - 0.05 * np.mean(
            (action - previous) ** 2
        )
        self.assertAlmostEqual(
            action_smoothness_reward(action, previous), expected, delta=1e-12
        )


class SuccessHoldTest(unittest.TestCase):
    def test_requires_30_consecutive_contact_steps_above_10cm(self):
        tracker = StableLiftSuccessTracker(lift_threshold_m=0.10, hold_seconds=0.3)
        for step in range(29):
            self.assertFalse(tracker.update(0.11, True, 0.01), msg=f"early step {step}")
        self.assertTrue(tracker.update(0.11, True, 0.01))

    def test_no_contact_cannot_succeed_even_if_object_flies(self):
        tracker = StableLiftSuccessTracker(lift_threshold_m=0.10, hold_seconds=0.3)
        for _ in range(100):
            self.assertFalse(tracker.update(0.50, False, 0.01))

    def test_drop_or_contact_loss_resets_hold(self):
        tracker = StableLiftSuccessTracker(lift_threshold_m=0.10, hold_seconds=0.3)
        for _ in range(20):
            tracker.update(0.11, True, 0.01)
        self.assertFalse(tracker.update(0.09, True, 0.01))
        for _ in range(29):
            self.assertFalse(tracker.update(0.11, True, 0.01))
        self.assertTrue(tracker.update(0.11, True, 0.01))

    def test_contact_loss_after_partial_hold_resets(self):
        tracker = StableLiftSuccessTracker(lift_threshold_m=0.10, hold_seconds=0.3)
        for _ in range(20):
            tracker.update(0.11, True, 0.01)
        self.assertFalse(tracker.update(0.11, False, 0.01))
        for _ in range(29):
            self.assertFalse(tracker.update(0.11, True, 0.01))
        self.assertTrue(tracker.update(0.11, True, 0.01))


class ObservationTest(unittest.TestCase):
    def test_observation_dimension_velocity_and_hand_object_relative_geometry(self):
        low = np.array([-1.0, -0.5] + [0.0] * 4)
        high = np.array([1.0, 0.5] + [1.0] * 4)
        q = np.array([0.5, -0.25] + [0.5] * 4)
        qvel = np.array([0.25, -0.5, 0.0, 1.0, -1.0, 2.0])
        qvel_scale = np.array([0.5, 0.5, 0.5, 2.0, 2.0, 2.0])
        ctrl_targets = q + np.array([0.0175, -0.035, 0.0, 0.125, -0.25, 0.05])
        ctrl_lag_scale = np.array([0.035, 0.035, 0.035, 0.25, 0.25, 0.10])
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        pads_obj = np.array(
            [[0.05, 0.0, 0.02], [-0.05, 0.01, 0.01], [-0.05, -0.01, 0.01]]
        )
        obs0 = build_observation(
            q,
            low,
            high,
            joint_velocities=qvel,
            joint_vel_scale=qvel_scale,
            ctrl_targets=ctrl_targets,
            ctrl_lag_scale=ctrl_lag_scale,
            object_position=[0.1, 0.2, 0.3],
            object_quaternion_wxyz=identity,
            episode_origin_position=[0.1, 0.2, 0.3],
            episode_origin_quaternion_wxyz=identity,
            target_position=[0.1, 0.2, 0.4],
            target_quaternion_wxyz=identity,
            palm_position=[0.1, 0.2, 0.35],
            palm_quaternion_wxyz=identity,
            pad_positions_in_object=pads_obj,
            progress=0.0,
        )
        obs1 = build_observation(
            q,
            low,
            high,
            joint_velocities=qvel,
            joint_vel_scale=qvel_scale,
            ctrl_targets=q,
            ctrl_lag_scale=ctrl_lag_scale,
            object_position=[0.1, 0.2, 0.3],
            object_quaternion_wxyz=identity,
            episode_origin_position=[0.1, 0.2, 0.3],
            episode_origin_quaternion_wxyz=identity,
            target_position=[0.1, 0.2, 0.5],
            target_quaternion_wxyz=identity,
            palm_position=[0.12, 0.2, 0.35],
            palm_quaternion_wxyz=identity,
            pad_positions_in_object=pads_obj + 0.01,
            progress=0.5,
        )
        self.assertEqual(obs0.shape, (3 * len(q) + 28,))
        self.assertFalse(np.allclose(obs0, obs1))
        # Normalized qvel sits immediately after joint_norm
        np.testing.assert_allclose(obs0[len(q) : 2 * len(q)], qvel / qvel_scale, atol=1e-6)
        # Normalized ctrl lag sits immediately after joint_vel_norm
        np.testing.assert_allclose(
            obs0[2 * len(q) : 3 * len(q)],
            np.clip((ctrl_targets - q) / ctrl_lag_scale, -1.0, 1.0),
            atol=1e-6,
        )
        np.testing.assert_allclose(obs1[2 * len(q) : 3 * len(q)], np.zeros_like(q), atol=1e-6)
        # Progress index
        self.assertAlmostEqual(float(obs1[3 * len(q) + 6]), 0.5, delta=1e-6)
        # Palm relative position in object frame (/ 0.1)
        np.testing.assert_allclose(obs0[-15:-12], [0.0, 0.0, 0.5], atol=1e-6)
        np.testing.assert_allclose(obs1[-15:-12], [0.2, 0.0, 0.5], atol=1e-6)
        # Three pad positions in object frame (/ 0.1)
        np.testing.assert_allclose(obs0[-9:], pads_obj.reshape(-1) / 0.1, atol=1e-6)

    def test_observation_hand_object_relative_block_is_se2_invariant(self):
        low = np.full(6, -1.0)
        high = np.full(6, 1.0)
        q = np.zeros(6)
        qvel = np.zeros(6)
        scale = np.ones(6)
        yaw = Rotation.from_euler("z", 0.45)
        obj_p0 = np.array([0.1, -0.2, 0.05])
        palm_p0 = np.array([0.15, -0.18, 0.12])
        obj_R0 = Rotation.from_euler("xyz", [0.1, -0.2, 0.3])
        palm_R0 = Rotation.from_euler("xyz", [-0.2, 0.1, 0.4])
        pads_obj = np.array([[0.04, 0.01, 0.02], [-0.04, 0.02, 0.01], [-0.04, -0.02, 0.01]])

        def to_wxyz(rot):
            xyzw = rot.as_quat()
            return np.r_[xyzw[3], xyzw[:3]]

        obs0 = build_observation(
            q, low, high, qvel, scale, q, scale,
            obj_p0, to_wxyz(obj_R0), obj_p0, to_wxyz(obj_R0),
            obj_p0 + [0.0, 0.0, 0.1], to_wxyz(obj_R0),
            palm_p0, to_wxyz(palm_R0), pads_obj, 0.0,
        )
        shift = np.array([0.04, -0.03, 0.0])
        obj_p1 = obj_p0 + shift
        palm_p1 = obj_p1 + yaw.apply(palm_p0 - obj_p0)
        obs1 = build_observation(
            q, low, high, qvel, scale, q, scale,
            obj_p1, to_wxyz(yaw * obj_R0), obj_p1, to_wxyz(yaw * obj_R0),
            obj_p1 + [0.0, 0.0, 0.1], to_wxyz(yaw * obj_R0),
            palm_p1, to_wxyz(yaw * palm_R0), pads_obj, 0.0,
        )
        np.testing.assert_allclose(obs0[-15:], obs1[-15:], atol=1e-6)


class ThinWallAndBowlPatchGeometryTest(unittest.TestCase):
    @staticmethod
    def _thin_wall_mesh(thickness=0.004, radius=0.015, step=0.002):
        top = flat_patch(radius=radius, sample_step=step)
        top_v = top.vertices.copy()
        top_v[:, 2] = 0.5 * thickness
        top_f = top.faces.copy()

        bottom_v = top.vertices.copy()
        bottom_v[:, 2] = -0.5 * thickness
        bottom_f = top.faces[:, ::-1] + len(top_v)

        vertices = np.vstack([top_v, bottom_v])
        faces = np.vstack([top_f, bottom_f])
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    def test_concave_native_normal_is_not_flipped_by_centroid_heuristic(self):
        # Single sheet at z=0 with native normal +z, plus distant anchor vertex at z=+0.1
        # so mesh centroid lies in +z direction: dot(+z, center - centroid) < 0.
        sheet = flat_patch(radius=0.012, sample_step=0.002)
        anchor = np.array([[0.0, 0.0, 0.1], [0.005, 0.0, 0.1], [0.0, 0.005, 0.1]])
        vertices = np.vstack([sheet.vertices, anchor])
        anchor_face = np.array([[len(sheet.vertices), len(sheet.vertices) + 1, len(sheet.vertices) + 2]])
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=np.vstack([sheet.faces, anchor_face]),
            process=False,
        )
        points = np.array([[-0.002, 0.0, 0.0], [0.0, 0.0, 0.0], [0.002, 0.0, 0.0]])
        from sim.contact_geometry import SurfaceRegion

        region = SurfaceRegion.from_points(mesh, points, radius=0.01)
        np.testing.assert_allclose(region.normal_local, [0.0, 0.0, 1.0], atol=1e-9)

    def test_thin_wall_mesh_keeps_only_same_side_connected_faces(self):
        mesh = self._thin_wall_mesh(thickness=0.004)
        points = np.array([[-0.002, 0.0, 0.002], [0.0, 0.0, 0.002], [0.002, 0.0, 0.002]])
        from sim.contact_geometry import SurfaceRegion

        region = SurfaceRegion.from_points(
            mesh, points, radius=0.01, normal_hint=[0.0, 0.0, 1.0]
        )
        face_normals = np.asarray(region.patch.face_normals, dtype=float)
        dots = face_normals @ region.normal_local
        self.assertEqual(int(np.sum(dots <= 0.3)), 0)
        self.assertTrue(np.all(region.patch.triangles_center[:, 2] > 0.0))

        patch = sample_patch(region, n_points=96, seed=0)
        self.assertTrue(np.all(patch.points[:, 2] > 0.0))
        self.assertTrue(np.all(patch.normals @ region.normal_local > 0.3))

    def test_sample_patch_rejects_opposite_face_normals_without_silent_flip(self):
        mesh = self._thin_wall_mesh(thickness=0.004)
        from sim.contact_geometry import SurfaceRegion

        # Construct a corrupted region whose patch mixes both walls.
        corrupted = SurfaceRegion(
            mesh=mesh,
            center_local=np.array([0.0, 0.0, 0.002]),
            normal_local=np.array([0.0, 0.0, 1.0]),
            radius=0.025,
            faces=np.arange(len(mesh.faces)),
            patch=mesh,
            points_local=np.array([[0.0, 0.0, 0.002]]),
        )
        with self.assertRaises((AssertionError, ValueError)):
            sample_patch(corrupted, n_points=96, seed=0)

    def test_bowl_patches_have_zero_opposite_wall_and_inward_thumb_normal(self):
        from sim.contact_geometry import SurfaceRegion
        from sim.ppo_contact_env import CONTACT_LABELS, OBJECT_MESH, BowlContactEnv

        mesh = trimesh.load(OBJECT_MESH, process=False)
        mesh = mesh.to_mesh() if isinstance(mesh, trimesh.Scene) else mesh
        bowl_center_xy = np.asarray(mesh.vertices)[:, :2].mean(axis=0)

        env = BowlContactEnv(hand="allegro", reward_mode="soft-region", seed=0)
        try:
            with np.load(CONTACT_LABELS) as labels:
                pose = np.asarray(labels["object_pose_cam"][32], dtype=float)
                for finger, patch in enumerate(env.patches):
                    points = np.asarray(
                        labels["stable_points_by_finger"][32, finger], dtype=float
                    )
                    points = points[np.isfinite(points).all(axis=1)]
                    hand_idx = labels["stable_hand_idx_by_finger"][32, finger]
                    hand_idx = hand_idx[hand_idx >= 0]
                    hand_normals_obj = (
                        np.asarray(labels["hand_normals_cam"][32, hand_idx], dtype=float)
                        @ pose[:3, :3]
                    )
                    mean_hand = hand_normals_obj.mean(axis=0)
                    mean_hand /= np.linalg.norm(mean_hand)

                    region = SurfaceRegion.from_points(
                        mesh, points, 0.01, normal_hint=-mean_hand
                    )
                    face_normals = np.array(
                        region.patch.face_normals, dtype=float, copy=True
                    )
                    face_normals /= np.maximum(
                        np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12
                    )
                    opposite_ratio = float(
                        np.mean((face_normals @ region.normal_local) <= 0.3)
                    )
                    self.assertEqual(opposite_ratio, 0.0, msg=f"finger={finger}")

                    self.assertGreater(
                        float(-np.dot(mean_hand, patch.center_normal)),
                        0.5,
                        msg=f"finger={finger}",
                    )
                    self.assertTrue(
                        np.all(patch.normals @ patch.center_normal > 0.0),
                        msg=f"finger={finger}",
                    )

                    # Radial check: thumb is on inner wall (points toward bowl axis),
                    # index/middle are on outer wall (point away from bowl axis).
                    radial_out = patch.center[:2] - bowl_center_xy
                    radial_out /= np.linalg.norm(radial_out)
                    radial_dot = float(np.dot(patch.center_normal[:2], radial_out))
                    if finger == 0:
                        self.assertLess(radial_dot, -0.3, msg="thumb normal must point inward")
                    else:
                        self.assertGreater(radial_dot, 0.3, msg=f"finger {finger} normal must point outward")
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()