"""Integration tests for the MuJoCo contact PPO environment."""

import unittest
from unittest.mock import patch

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from sim.ppo_contact_env import REWARD_MODES, BowlContactEnv, _wxyz_from_matrix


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
        self.env._sim_step = 180
        object_adr = self.env.object_qpos_adr
        target_pos, target_rot, _ = self.env._reference_pose()
        self.env.data.qpos[object_adr : object_adr + 3] = target_pos
        self.env.data.qpos[object_adr + 3 : object_adr + 7] = _wxyz_from_matrix(target_rot)
        self.env.data.qvel[:] = 0.0
        self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
        with patch.object(self.env, "_hand_object_contacts", return_value=(4, True)):
            _, _, terminated_1, _, first = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
            # Keep bowl aligned with reference pose for the second control step
            target_pos2, target_rot2, _ = self.env._reference_pose()
            self.env.data.qpos[object_adr : object_adr + 3] = target_pos2
            self.env.data.qpos[object_adr + 3 : object_adr + 7] = _wxyz_from_matrix(target_rot2)
            self.env.data.qvel[:] = 0.0
            _, _, terminated_2, _, second = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
        # Losing contact removes sustained hold bonus
        self.env.data.qpos[object_adr : object_adr + 3] = target_pos2
        self.env.data.qpos[object_adr + 3 : object_adr + 7] = _wxyz_from_matrix(target_rot2)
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
        self.assertAlmostEqual(float(first["reward_success"]), 15.0)

        self.assertFalse(second["success_event"])
        self.assertTrue(second["success"])
        self.assertFalse(terminated_2)
        self.assertAlmostEqual(float(second["reward_success"]), 4.0, delta=0.05)

        self.assertFalse(third["success_event"])
        self.assertTrue(third["success"])
        self.assertFalse(terminated_3)
        self.assertEqual(float(third["reward_success"]), 0.0)

        self.assertFalse(fourth["success_event"])
        self.assertTrue(fourth["success"])
        self.assertFalse(terminated_4)
        self.assertEqual(float(fourth["reward_success"]), 0.0)

    def test_success_blocked_when_object_still_touches_floor(self):
        self.env.reset(seed=0)
        object_adr = self.env.object_qpos_adr
        self.env.data.qpos[object_adr + 2] += 0.15
        self.env.data.qvel[:] = 0.0
        self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
        with patch.object(self.env, "_hand_object_contacts", return_value=(4, True)), \
             patch.object(self.env, "_floor_object_contacts", return_value=1):
            _, _, _, _, info = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
        self.assertFalse(info["success"])
        self.assertFalse(info["success_event"])
        self.assertEqual(float(info["reward_success"]), 0.0)

    def test_success_blocked_without_opposed_thumb_and_other_contact(self):
        self.env.reset(seed=0)
        object_adr = self.env.object_qpos_adr
        self.env.data.qpos[object_adr + 2] += 0.15
        self.env.data.qvel[:] = 0.0
        self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
        with patch.object(self.env, "_hand_object_contacts", return_value=(2, False)), \
             patch.object(self.env, "_floor_object_contacts", return_value=0):
            _, _, _, _, info = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
        self.assertFalse(info["success"])
        self.assertFalse(info["success_event"])
        self.assertEqual(float(info["reward_success"]), 0.0)

    def test_approach_buffer_holds_reference_and_interpolates_palm_for_paper_rf(self):
        env = BowlContactEnv(
            hand="allegro", reward_mode="paper-Rf", seed=0, randomize_reset=False
        )
        try:
            env.reset(seed=0)
            self.assertEqual(env.approach_control_steps, 30)
            self.assertEqual(env.approach_sim_steps, 90)
            # During first 30 control steps (90 sim steps), reference stays at pregrasp_frame
            for ctrl_step in range(30):
                env._sim_step = 3 * ctrl_step
                self.assertEqual(env._reference_index(), env.pregrasp_frame)
            env._sim_step = 90
            self.assertEqual(env._reference_index(), env.pregrasp_frame)
            env._sim_step = 93
            self.assertEqual(env._reference_index(), env.pregrasp_frame + 3)

            # At t=0, interpolated palm target equals reset pregrasp palm position
            env._sim_step = 0
            rf_t0 = env._robot_follow_reward()
            self.assertGreater(rf_t0, 2.08)
            # At end of approach buffer (alpha=1.0), palm target matches raw reference_start_frame palm
            env._sim_step = env.approach_sim_steps
            rf_end = env._robot_follow_reward()
            self.assertLess(rf_end, rf_t0 - 0.05)
        finally:
            env.close()

    def test_track_gate_is_one_during_approach_and_decays_all_guidance_terms_including_paper_rf(self):
        for mode in ("soft-region", "paper-Rf"):
            env = BowlContactEnv(
                hand="allegro", reward_mode=mode, seed=0, randomize_reset=False
            )
            try:
                env.reset(seed=0)
                _, _, _, _, info_early = env.step(
                    np.zeros(env.action_space.shape, dtype=np.float32)
                )
                self.assertAlmostEqual(float(info_early["reward_track_gate"]), 1.0, delta=1e-9)
                self.assertLess(float(info_early["reward_object"]), 1e-4)

                # Jump to late phase where reference bowl is lifted ~31 cm while real bowl sits on floor
                env._sim_step = 240
                with patch.object(env, "_hand_object_contacts", return_value=(4, True)):
                    _, _, _, _, info_late = env.step(
                        np.zeros(env.action_space.shape, dtype=np.float32)
                    )
                gate = float(info_late["reward_track_gate"])
                self.assertLess(gate, 0.15)
                self.assertAlmostEqual(float(info_late["reward_contact_binary"]), gate, delta=1e-6)
                self.assertLess(float(info_late["reward_object"]), 1e-3)
                if mode == "paper-Rf":
                    expected_follow = env._robot_follow_reward() * gate
                    self.assertAlmostEqual(float(info_late["reward_follow"]), expected_follow, delta=1e-6)
            finally:
                env.close()

    def test_step_exposes_object_tilt_deg(self):
        self.env.reset(seed=0)
        _, _, _, _, info_flat = self.env.step(
            np.zeros(self.env.action_space.shape, dtype=np.float32)
        )
        self.assertIn("object_tilt_deg", info_flat)
        self.assertLess(float(info_flat["object_tilt_deg"]), 5.0)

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
                nu = env.model.nu
                self.assertEqual(obs.shape, (3 * nu + 28,))
                self.assertEqual(env.observation_space.shape, (3 * nu + 28,))
                np.testing.assert_allclose(obs[2 * nu : 3 * nu], 0.0, atol=1e-9)
                observations.append(obs)
            finally:
                env.close()
        for obs in observations[1:]:
            np.testing.assert_allclose(obs, observations[0], atol=0.0, rtol=0.0)

    def test_compiled_physics_has_force_limits_armature_and_zero_self_penetration_on_reset(self):
        for hand in ("inspire", "allegro"):
            env = BowlContactEnv(hand=hand, reward_mode="soft-region", seed=0, randomize_reset=True)
            try:
                m = env.model
                np.testing.assert_array_equal(m.actuator_forcelimited[6:], np.ones(m.nu - 6, dtype=int))
                np.testing.assert_allclose(m.actuator_forcerange[6:, 0], -3.0, atol=1e-9)
                np.testing.assert_allclose(m.actuator_forcerange[6:, 1], 3.0, atol=1e-9)
                for jid in range(m.njnt):
                    jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
                    if any(tok in jname for tok in ("pos_", "rot_", "object")):
                        continue
                    dof = int(m.jnt_dofadr[jid])
                    self.assertAlmostEqual(float(m.dof_armature[dof]), 0.02, delta=1e-9, msg=f"{hand}:{jname}")
                for seed in range(20):
                    _, info = env.reset(seed=seed)
                    self.assertEqual(
                        float(info["hand_self_penetration_mm"]),
                        0.0,
                        msg=f"{hand} seed={seed} has self penetration on reset",
                    )
            finally:
                env.close()

    def test_finger_ctrl_target_enforces_anti_windup_lag_bound(self):
        env = BowlContactEnv(hand="allegro", reward_mode="soft-region", seed=0, randomize_reset=False)
        try:
            env.reset(seed=0)
            ones = np.ones(env.action_space.shape, dtype=np.float32)
            for step in range(30):
                env.step(ones)
                q_cur = env.data.qpos[env.actuator_joint_qpos[6:]]
                lag = np.max(np.abs(env._ctrl_target[6:] - q_cur))
                self.assertLessEqual(float(lag), 0.10 + 1e-6, msg=f"step={step} lag={lag}")
        finally:
            env.close()

    def test_wrist_and_finger_ctrl_target_enforce_anti_windup_bounds(self):
        env = BowlContactEnv(
            hand="allegro",
            reward_mode="soft-region",
            seed=0,
            randomize_reset=False,
            pregrasp_mode="contact-prior",
        )
        try:
            for sign in (-1.0, 1.0):
                env.reset(seed=0)
                act = np.full(env.action_space.shape, sign, dtype=np.float32)
                for step in range(30):
                    _, _, _, _, info = env.step(act)
                    q_cur = env.data.qpos[env.actuator_joint_qpos]
                    lag = np.abs(env._ctrl_target - q_cur)
                    self.assertLessEqual(float(np.max(lag[:3])), 0.035 + 1e-6, msg=f"sign={sign} step={step}")
                    self.assertLessEqual(float(np.max(lag[3:6])), 0.25 + 1e-6, msg=f"sign={sign} step={step}")
                    self.assertLessEqual(float(np.max(lag[6:])), 0.10 + 1e-6, msg=f"sign={sign} step={step}")
                    self.assertIn("wrist_lag_z_mm", info)
                    self.assertTrue(np.isfinite(float(info["wrist_lag_z_mm"])))

            # Smash wrist down along world -z into table for 30 steps, then reverse full-speed upward:
            # palm real world Z must rise (dz > 0) within 4 steps.
            env.reset(seed=0)
            world_down_q = env._wrist_body_rot.T @ np.array([0.0, 0.0, -1.0])
            press_act = np.zeros(env.action_space.shape, dtype=np.float32)
            press_act[:3] = np.clip(world_down_q, -1.0, 1.0)
            for step in range(30):
                env.step(press_act)
                q_cur = env.data.qpos[env.actuator_joint_qpos]
                lag = np.abs(env._ctrl_target - q_cur)
                self.assertLessEqual(float(np.max(lag[:3])), 0.035 + 1e-6, msg=f"press step={step}")
            palm_z_before = float(env.data.site_xpos[env.palm_site_id, 2])
            lift_act = -press_act
            rose_within_4 = False
            for _ in range(4):
                env.step(lift_act)
                if float(env.data.site_xpos[env.palm_site_id, 2]) - palm_z_before > 0.0:
                    rose_within_4 = True
                    break
            self.assertTrue(rose_within_4, msg="Palm world Z failed to rise within 4 steps after table press")
        finally:
            env.close()

    def test_success_blocked_when_penetration_exceeds_clean_threshold(self):
        for pen_tuple in ((4.5, 0.0, 0.0), (0.0, 4.5, 0.0)):
            self.env.reset(seed=0)
            object_adr = self.env.object_qpos_adr
            self.env.data.qpos[object_adr + 2] += 0.15
            self.env.data.qvel[:] = 0.0
            self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
            with patch.object(self.env, "_hand_object_contacts", return_value=(4, True)), \
                 patch.object(self.env, "_floor_object_contacts", return_value=0), \
                 patch.object(self.env, "_contact_penetrations_mm", return_value=pen_tuple):
                _, _, _, _, info = self.env.step(
                    np.zeros(self.env.action_space.shape, dtype=np.float32)
                )
            self.assertFalse(info["success"], msg=f"pen_tuple={pen_tuple}")
            self.assertFalse(info["success_event"], msg=f"pen_tuple={pen_tuple}")
            self.assertEqual(float(info["reward_success"]), 0.0, msg=f"pen_tuple={pen_tuple}")

    def test_render_returns_dual_view_1280x480_rgb_frame(self):
        env = BowlContactEnv(hand="allegro", reward_mode="soft-region", seed=0, render_mode="rgb_array")
        try:
            env.reset(seed=0)
            frame = env.render()
            self.assertEqual(frame.shape, (480, 1280, 3))
            self.assertEqual(frame.dtype, np.uint8)
        finally:
            env.close()

    def test_thumb_and_other_excludes_palm_base_and_proximal_links(self):
        env = BowlContactEnv(hand="allegro", reward_mode="soft-region", seed=0, randomize_reset=False)
        try:
            env.reset(seed=0)
            obj_geom = int(np.flatnonzero(env._object_geom)[0])
            thumb_tip = env.model.geom("collision_hand_right_thumb_0").id
            index_tip = env.model.geom("collision_hand_right_index_0").id
            palm_geom = env.model.geom("collision_hand_right_palm_0").id
            index_prox = env.model.geom("collision_hand_right_index_2").id
            index_base = env.model.geom("collision_hand_right_index_base").id
            thumb_base = env.model.geom("collision_hand_right_thumb_3").id

            def eval_pairs(pairs):
                class _FakeContact:
                    geom = np.asarray(pairs, dtype=int)

                class _FakeData:
                    ncon = len(pairs)
                    contact = _FakeContact()

                with patch.object(env, "data", _FakeData()):
                    return env._hand_object_contacts()

            # Palm / base / proximal links count toward hand_object, but NEVER trigger thumb_and_other
            self.assertEqual(eval_pairs([[thumb_tip, obj_geom], [palm_geom, obj_geom]]), (2, False))
            self.assertEqual(eval_pairs([[thumb_tip, obj_geom], [index_prox, obj_geom]]), (2, False))
            self.assertEqual(eval_pairs([[thumb_tip, obj_geom], [index_base, obj_geom]]), (2, False))
            self.assertEqual(eval_pairs([[thumb_base, obj_geom], [index_tip, obj_geom]]), (2, False))
            # True distal/middle links trigger thumb_and_other
            self.assertEqual(eval_pairs([[thumb_tip, obj_geom], [index_tip, obj_geom]]), (2, True))
        finally:
            env.close()

    def test_step_exposes_readonly_closure_telemetry_without_changing_binary_reward(self):
        env = BowlContactEnv(hand="allegro", reward_mode="soft-region", seed=0, randomize_reset=False)
        try:
            env.reset(seed=0)
            self.assertAlmostEqual(float(env.action_scale[3]), 0.10, delta=1e-9)
            self.assertAlmostEqual(float(env.action_scale[4]), 0.10, delta=1e-9)
            self.assertAlmostEqual(float(env.action_scale[5]), 0.10, delta=1e-9)
            with patch.object(env, "_hand_object_contacts", return_value=(2, True)), \
                 patch.object(
                     env,
                     "_grasp_closure_telemetry",
                     return_value={
                         "thumb_force_n": 0.2,
                         "other_finger_force_n": 0.1,
                         "opposition_cos": 0.0,
                         "opposed_closure": False,
                     },
                 ):
                _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            self.assertAlmostEqual(float(info["reward_contact_binary"]), 1.0, delta=1e-9)
            self.assertAlmostEqual(float(info["thumb_force_n"]), 0.2, delta=1e-9)
            self.assertAlmostEqual(float(info["other_finger_force_n"]), 0.1, delta=1e-9)
            self.assertAlmostEqual(float(info["opposition_cos"]), 0.0, delta=1e-9)
            self.assertFalse(bool(info["opposed_closure"]))
        finally:
            env.close()

    def test_contact_prior_pregrasp_passes_stability_se2_and_same_obs_for_both_hands(self):
        with self.assertRaises(ValueError):
            BowlContactEnv(hand="allegro", reward_mode="soft-region", pregrasp_mode="invalid")

        for hand in ("allegro", "inspire"):
            env = BowlContactEnv(
                hand=hand,
                reward_mode="paper-Rf",
                seed=0,
                randomize_reset=False,
                pregrasp_mode="contact-prior",
            )
            try:
                obs_canon, info0 = env.reset(seed=0)
                self.assertEqual(int(info0["hand_object_contacts"]), 0, msg=hand)
                self.assertGreater(int(info0["floor_object_contacts"]), 0, msg=hand)
                self.assertGreater(float(env._robot_follow_reward()), 2.08, msg=hand)

                # 3 s static stability
                origin = env.data.xpos[env.object_body_id].copy()
                hand_contacts = 0
                for _ in range(env.max_control_steps):
                    _, _, terminated, truncated, info = env.step(
                        np.zeros(env.action_space.shape, dtype=np.float32)
                    )
                    hand_contacts += int(info["hand_object_contacts"])
                    if terminated or truncated:
                        break
                drift = float(np.linalg.norm(env.data.xpos[env.object_body_id] - origin))
                self.assertLess(drift, 0.01, msg=f"{hand} drift={drift}")
                self.assertEqual(hand_contacts, 0, msg=hand)

                # 20-seed SE(2) equivariance
                env.reset(seed=0)
                pos0, rot0 = env._current_object_pose()
                pads_canon, _ = env._pad_local(pos0, rot0)
                env.randomize_reset = True
                max_pad_err_mm = 0.0
                rf_values = []
                for seed in range(20):
                    obs, info = env.reset(seed=seed)
                    self.assertEqual(int(info["hand_object_contacts"]), 0, msg=f"{hand} seed={seed}")
                    self.assertGreater(int(info["floor_object_contacts"]), 0, msg=f"{hand} seed={seed}")
                    pos, rot = env._current_object_pose()
                    pads, _ = env._pad_local(pos, rot)
                    err_mm = float(np.max(np.linalg.norm(pads - pads_canon, axis=1)) * 1000.0)
                    max_pad_err_mm = max(max_pad_err_mm, err_mm)
                    rf_values.append(float(env._robot_follow_reward()))
                    self.assertLess(
                        float(np.max(np.abs(obs[-15:] - obs_canon[-15:]))),
                        1e-3,
                        msg=f"{hand} seed={seed}",
                    )
                self.assertLess(max_pad_err_mm, 0.1, msg=f"{hand} pad_err={max_pad_err_mm}")
                self.assertLess(max(rf_values) - min(rf_values), 1e-5, msg=hand)
            finally:
                env.close()

            # All four reward modes share identical initial observation under contact-prior
            mode_obs = []
            for mode in REWARD_MODES:
                m_env = BowlContactEnv(
                    hand=hand,
                    reward_mode=mode,
                    seed=7,
                    pregrasp_mode="contact-prior",
                )
                try:
                    obs, _ = m_env.reset(seed=7)
                    mode_obs.append(obs)
                finally:
                    m_env.close()
            for obs in mode_obs[1:]:
                np.testing.assert_allclose(obs, mode_obs[0], atol=0.0, rtol=0.0)

    def test_success_blocked_during_static_approach_buffer_and_when_flipped_over_90_deg(self):
        # 1) During static approach buffer (_sim_step=0 -> ref_disp==0), airborne lift cannot succeed
        self.env.reset(seed=0)
        object_adr = self.env.object_qpos_adr
        self.env.data.qpos[object_adr + 2] += 0.15
        self.env.data.qvel[:] = 0.0
        self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
        with patch.object(self.env, "_hand_object_contacts", return_value=(4, True)), \
             patch.object(self.env, "_floor_object_contacts", return_value=0):
            _, _, _, _, info_buf = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
        self.assertFalse(info_buf["success"])
        self.assertEqual(float(info_buf["reward_success"]), 0.0)
        self.assertIn("rot_error_deg", info_buf)

        # 2) During lift phase (_sim_step=180), flipping > 90 deg relative to target_rotation blocks success
        self.env.reset(seed=0)
        self.env._sim_step = 180
        target_pos, target_rot, _ = self.env._reference_pose()
        flipped_rot = target_rot @ Rotation.from_euler("x", np.radians(120.0)).as_matrix()
        self.env.data.qpos[object_adr : object_adr + 3] = target_pos
        self.env.data.qpos[object_adr + 3 : object_adr + 7] = _wxyz_from_matrix(flipped_rot)
        self.env.data.qvel[:] = 0.0
        self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
        with patch.object(self.env, "_hand_object_contacts", return_value=(4, True)), \
             patch.object(self.env, "_floor_object_contacts", return_value=0):
            _, _, _, _, info_flip = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
        self.assertFalse(info_flip["success"])
        self.assertEqual(float(info_flip["reward_success"]), 0.0)
        self.assertGreater(float(info_flip["rot_error_deg"]), 110.0)

    def test_sustained_hold_reward_supports_arbitrary_tilted_reference_without_world_z_hack(self):
        self.env.reset(seed=0)
        object_adr = self.env.object_qpos_adr
        origin = self.env._episode_origin_position.copy()
        tilted_rot = Rotation.from_euler("x", np.radians(120.0)).as_matrix()
        tilted_quat = _wxyz_from_matrix(tilted_rot)
        target_pos = origin + np.array([0.0, 0.0, 0.20])

        self.env._success_tracker._hold_time = self.env._success_tracker.hold_seconds - 0.01
        with patch.object(self.env, "_reference_pose", return_value=(target_pos, tilted_rot, 180)), \
             patch.object(self.env, "_hand_object_contacts", return_value=(4, True)), \
             patch.object(self.env, "_floor_object_contacts", return_value=0):
            # Step 1: exact 120-deg tilted pouring pose triggers full 15.0 success bonus
            self.env.data.qpos[object_adr : object_adr + 3] = target_pos
            self.env.data.qpos[object_adr + 3 : object_adr + 7] = tilted_quat
            self.env.data.qvel[:] = 0.0
            _, _, _, _, first = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
            # Step 2: aligned pouring pose earns ~4.0 sustained hold bonus
            self.env.data.qpos[object_adr : object_adr + 3] = target_pos
            self.env.data.qpos[object_adr + 3 : object_adr + 7] = tilted_quat
            self.env.data.qvel[:] = 0.0
            _, _, _, _, second = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
            # Step 3: moderate overshoot (+0.30 m -> overshoot=0.10 m) decays with k=12
            self.env.data.qpos[object_adr : object_adr + 3] = origin + np.array([0.0, 0.0, 0.30])
            self.env.data.qpos[object_adr + 3 : object_adr + 7] = tilted_quat
            self.env.data.qvel[:] = 0.0
            _, _, _, _, third = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )
            # Step 4: severe overshoot (+0.45 m -> overshoot=0.25 m) strongly decays hold bonus < 0.5
            self.env.data.qpos[object_adr : object_adr + 3] = origin + np.array([0.0, 0.0, 0.45])
            self.env.data.qpos[object_adr + 3 : object_adr + 7] = tilted_quat
            self.env.data.qvel[:] = 0.0
            _, _, _, _, fourth = self.env.step(
                np.zeros(self.env.action_space.shape, dtype=np.float32)
            )

        self.assertTrue(first["success_event"])
        self.assertAlmostEqual(float(first["reward_success"]), 15.0, delta=1e-9)
        self.assertGreater(float(first["object_tilt_deg"]), 110.0)
        self.assertLess(float(first["rot_error_deg"]), 5.0)
        self.assertAlmostEqual(float(second["reward_success"]), 4.0, delta=0.05)
        self.assertGreater(float(third["reward_success"]), 2.0)
        self.assertLess(float(third["reward_success"]), 2.75)
        self.assertLess(float(fourth["reward_success"]), 0.5)

    def test_summarize_evaluation_tracks_max_tilt_rot_error_and_selects_highest_reward_video(self):
        from tools.train_ppo_contact import select_video_episode_index, summarize_evaluation

        def _row(seed, lift_mm, reward, max_tilt, rot_err):
            return {
                "seed": seed,
                "success": True,
                "success_then_dropped": False,
                "max_lift_m": lift_mm / 1000.0,
                "final_lift_m": lift_mm / 1000.0,
                "airborne_steps": 80,
                "max_airborne_lift_mm": lift_mm,
                "final_tilt_deg": max_tilt - 5.0,
                "max_tilt_deg": max_tilt,
                "mean_airborne_rot_error_deg": rot_err,
                "max_ho_penetration_mm": 0.5,
                "p95_ho_penetration_mm": 0.0,
                "max_self_penetration_mm": 0.5,
                "max_floor_penetration_mm": 0.0,
                "max_finger_torque_nm": 3.0,
                "opposed_closure_steps": 80,
                "mean_opposition_cos": 0.9,
                "mean_pinch_force_n": 60.0,
                "episode_reward": reward,
                "mean_reward_object": 1.0,
                "mean_reward_follow": 0.0,
                "mean_reward_contact_geometry": 1.0,
                "mean_reward_contact_binary": 0.5,
                "mean_reward_success": 1.5,
                "mean_reward_total": reward / 100.0,
            }

        ep_a = _row(10000, lift_mm=495.0, reward=300.0, max_tilt=85.0, rot_err=62.0)
        ep_b = _row(10001, lift_mm=290.0, reward=430.0, max_tilt=25.0, rot_err=18.0)
        agg = summarize_evaluation([ep_a, ep_b])
        self.assertAlmostEqual(agg["max_tilt_deg_median"], 55.0, delta=1e-9)
        self.assertAlmostEqual(agg["max_tilt_deg_max"], 85.0, delta=1e-9)
        self.assertAlmostEqual(agg["mean_airborne_rot_error_deg_median"], 40.0, delta=1e-9)
        self.assertAlmostEqual(agg["mean_airborne_rot_error_deg_max"], 62.0, delta=1e-9)
        self.assertEqual(select_video_episode_index([ep_a, ep_b]), 1)


if __name__ == "__main__":
    unittest.main()