"""Integration tests for the MuJoCo contact PPO environment."""

import unittest
from unittest.mock import patch

import numpy as np
import mujoco

from sim.ppo_contact_env import REWARD_MODES, BowlContactEnv


class ContactEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = BowlContactEnv(hand="inspire", reward_mode="soft-region", seed=0)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_spaces_and_reset_has_no_hand_contact_but_supports_bowl(self):
        obs, info = self.env.reset(seed=0)
        self.assertEqual(self.env.action_space.shape, (self.env.model.nu,))
        self.assertEqual(obs.shape, self.env.observation_space.shape)
        self.assertEqual(int(info["hand_object_contacts"]), 0)
        self.assertGreater(int(info["floor_object_contacts"]), 0)
        self.assertGreater(float(info["soft_contact_reward"]), 0.0)
        self.assertAlmostEqual(float(info["progress"]), 0.0, delta=1e-6)

    def test_static_hold_stays_stable_and_non_contacting_for_three_seconds(self):
        self.env.reset(seed=0)
        origin = np.array(self.env.data.xpos[self.env.object_body_id], copy=True)
        hand_contacts = 0
        for _ in range(self.env.max_control_steps):
            _, _, terminated, truncated, info = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
            hand_contacts += int(info["hand_object_contacts"])
            if terminated or truncated:
                break
        drift = float(np.linalg.norm(self.env.data.xpos[self.env.object_body_id] - origin))
        self.assertLess(drift, 0.01)
        self.assertEqual(hand_contacts, 0)

    def test_action_maps_to_clipped_position_targets(self):
        self.env.reset(seed=0)
        self.env.step(np.ones(self.env.action_space.shape, dtype=np.float32))
        self.assertTrue(
            np.all(self.env._ctrl_target <= self.env.ctrl_high + 1e-9)
        )
        self.assertTrue(
            np.all(self.env._ctrl_target >= self.env.ctrl_low - 1e-9)
        )
        np.testing.assert_allclose(self.env.data.ctrl, self.env._ctrl_target)

    def test_all_reward_modes_return_finite_rewards_and_same_spaces(self):
        smooth_values = []
        for mode in REWARD_MODES:
            env = BowlContactEnv(hand="allegro", reward_mode=mode, seed=1)
            try:
                obs, _ = env.reset(seed=1)
                result = env.step(
                    np.full(env.action_space.shape, 0.5, dtype=np.float32)
                )
                self.assertEqual(obs.shape, env.observation_space.shape)
                self.assertTrue(np.isfinite(result[1]))
                self.assertIn("reward_smooth", result[4])
                smooth_values.append(float(result[4]["reward_smooth"]))
            finally:
                env.close()
        np.testing.assert_allclose(smooth_values, [0.0] * len(REWARD_MODES))

    def test_action_smoothness_is_disabled_in_env_reward(self):
        self.env.reset(seed=0)
        action = np.full(self.env.action_space.shape, 0.5, dtype=np.float32)
        _, reward_1, _, _, first = self.env.step(action)
        _, reward_2, _, _, second = self.env.step(action)
        self.assertEqual(float(first["reward_smooth"]), 0.0)
        self.assertEqual(float(second["reward_smooth"]), 0.0)
        expected_1 = (
            first["reward_follow"]
            + first["reward_object"]
            + first["reward_contact"]
            + first["reward_success"]
        )
        self.assertAlmostEqual(float(reward_1), float(expected_1), delta=1e-9)
        self.assertAlmostEqual(float(reward_2), float(second["reward_follow"] + second["reward_object"] + second["reward_contact"] + second["reward_success"]), delta=1e-9)
        self.env.reset(seed=0)
        np.testing.assert_allclose(self.env._prev_action, 0.0)

    def test_success_awards_ten_once_then_half_per_sustained_hold_step(self):
        self.env.reset(seed=0)
        object_adr = self.env.object_qpos_adr
        self.env.data.qpos[object_adr + 2] += 0.15
        self.env.data.qvel[:] = 0.0
        self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
        with patch.object(self.env, "_hand_object_contacts", return_value=(4, True)):
            _, _, terminated_1, _, first = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
            # Keep bowl above 10 cm for the second control step
            self.env.data.qpos[object_adr + 2] = self.env._episode_origin_position[2] + 0.15
            self.env.data.qvel[:] = 0.0
            _, _, terminated_2, _, second = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
        # Losing contact removes sustained hold bonus
        self.env.data.qpos[object_adr + 2] = self.env._episode_origin_position[2] + 0.15
        self.env.data.qvel[:] = 0.0
        with patch.object(self.env, "_hand_object_contacts", return_value=(0, False)):
            _, _, terminated_3, _, third = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
        # Dropping below 10 cm even with contact removes sustained hold bonus
        self.env.data.qpos[object_adr + 2] = self.env._episode_origin_position[2] + 0.02
        self.env.data.qvel[:] = 0.0
        with patch.object(self.env, "_hand_object_contacts", return_value=(4, True)):
            _, _, terminated_4, _, fourth = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )

        self.assertTrue(first["success_event"])
        self.assertTrue(first["success"])
        self.assertFalse(terminated_1)
        self.assertAlmostEqual(float(first["reward_success"]), 10.0)

        self.assertFalse(second["success_event"])
        self.assertTrue(second["success"])
        self.assertFalse(terminated_2)
        self.assertAlmostEqual(float(second["reward_success"]), 0.5)

        self.assertFalse(third["success_event"])
        self.assertTrue(third["success"])
        self.assertFalse(terminated_3)
        self.assertEqual(float(third["reward_success"]), 0.0)

        self.assertFalse(fourth["success_event"])
        self.assertTrue(fourth["success"])
        self.assertFalse(terminated_4)
        self.assertEqual(float(fourth["reward_success"]), 0.0)

    def test_reset_uses_nearby_clean_pregrasp_and_pregrasp_time_origin(self):
        _, info = self.env.reset(seed=0)
        position, rotation = self.env._current_object_pose()
        pad_points, pad_normals = self.env._pad_local(position, rotation)
        from sim.ppo_contact_rewards import contact_reward

        distances = contact_reward(
            pad_points,
            pad_normals,
            self.env._soft_patch_points,
            self.env._soft_patch_normals,
        ).distances
        self.assertLess(float(np.mean(distances)), 0.08)
        self.assertEqual(self.env._reference_index(), self.env.pregrasp_frame)
        self.assertEqual(int(info["hand_object_contacts"]), 0)
        self.assertGreater(int(info["floor_object_contacts"]), 0)

    def test_contact_terms_are_exposed_for_all_modes(self):
        for mode in REWARD_MODES:
            env = BowlContactEnv(hand="inspire", reward_mode=mode, seed=2)
            try:
                env.reset(seed=2)
                _, _, _, _, info = env.step(
                    np.zeros(env.action_space.shape, dtype=np.float32)
                )
                self.assertIn("reward_contact_binary", info)
                self.assertIn("reward_contact_geometry", info)
                self.assertEqual(float(info["reward_contact_binary"]), 0.0)
                if mode in ("exact-point", "soft-region"):
                    self.assertGreater(float(info["reward_contact_geometry"]), 0.0)
                else:
                    self.assertEqual(float(info["reward_contact_geometry"]), 0.0)
            finally:
                env.close()

    def test_planar_reset_is_se2_equivariant_for_both_hands_over_20_seeds(self):
        for hand in ("inspire", "allegro"):
            env = BowlContactEnv(
                hand=hand, reward_mode="paper-Rf", seed=0, randomize_reset=False
            )
            try:
                obs_canon, _ = env.reset(seed=0)
                pos0, rot0 = env._current_object_pose()
                pads_canon, _ = env._pad_local(pos0, rot0)

                env.randomize_reset = True
                max_pad_err_mm = 0.0
                rf_values = []
                rel_obs_errors = []
                for seed in range(20):
                    obs, info = env.reset(seed=seed)
                    self.assertEqual(int(info["hand_object_contacts"]), 0, msg=f"{hand} seed={seed}")
                    self.assertGreater(int(info["floor_object_contacts"]), 0, msg=f"{hand} seed={seed}")
                    pos, rot = env._current_object_pose()
                    pads, _ = env._pad_local(pos, rot)
                    err_mm = float(np.max(np.linalg.norm(pads - pads_canon, axis=1)) * 1000.0)
                    max_pad_err_mm = max(max_pad_err_mm, err_mm)
                    rf_values.append(float(env._robot_follow_reward()))
                    rel_obs_errors.append(float(np.max(np.abs(obs[-15:] - obs_canon[-15:]))))

                rf_spread = float(max(rf_values) - min(rf_values))
                self.assertLess(
                    max_pad_err_mm,
                    0.1,
                    msg=f"{hand}: max_pad_err_mm={max_pad_err_mm:.4f} >= 0.1 mm",
                )
                self.assertLess(
                    rf_spread,
                    1e-5,
                    msg=f"{hand}: R_f spread={rf_spread:.6e} >= 1e-5",
                )
                self.assertLess(
                    max(rel_obs_errors),
                    1e-3,
                    msg=f"{hand}: relative obs block drifted under SE(2) reset",
                )
            finally:
                env.close()

    def test_all_reward_modes_share_identical_expanded_observation_at_reset(self):
        observations = []
        for mode in REWARD_MODES:
            env = BowlContactEnv(hand="allegro", reward_mode=mode, seed=7)
            try:
                obs, _ = env.reset(seed=7)
                self.assertEqual(obs.shape, (2 * env.model.nu + 28,))
                self.assertEqual(env.observation_space.shape, (2 * env.model.nu + 28,))
                observations.append(obs)
            finally:
                env.close()
        for obs in observations[1:]:
            np.testing.assert_allclose(obs, observations[0], atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()