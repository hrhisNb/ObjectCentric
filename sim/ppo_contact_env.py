"""MuJoCo bowl-lift environment for reward ablation with contact priors."""

import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import trimesh
from gymnasium import spaces
from scipy.spatial.transform import Rotation, Slerp

from sim.contact_geometry import SurfaceRegion
from sim.pad_contact import build_pad_model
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
SPIDER_ROOT = DATA_ROOT / "external" / "spider" / "processed" / "dexycb_lifted"
OBJECT_MESH = DATA_ROOT / "raw" / "models" / "024_bowl" / "textured_simple.obj"
CONTACT_LABELS = (
    DATA_ROOT
    / "processed"
    / "dexycb_20200709_150906_geometric"
    / "labels_contact_c2dex_geometric.npz"
)
SCENE_TEMPLATE = (
    SPIDER_ROOT
    / "{hand}"
    / "right"
    / "dexycb_01_right_024_bowl_20200709_150906_00"
    / "scene.xml"
)
REWARD_MODES = ("paper-Rf", "exact-point", "soft-region", "no-contact-control")
PREGRASP_MODES = ("spider", "contact-prior")
FINGERS = ("thumb", "index", "middle")
PREGRASP_FRAME_BY_HAND = {"inspire": 29, "allegro": 46}
PREGRASP_CLEARANCE_BY_HAND = {"inspire": 0.0, "allegro": 0.075}
MAX_WRIST_POS_LAG_M = 0.035
MAX_WRIST_ROT_LAG_RAD = 0.25
MAX_FINGER_CTRL_LAG_RAD = 0.10
MAX_CLEAN_PENETRATION_MM = 4.0
MIN_LIFT_PHASE_REF_DISP_M = 0.02
MAX_SUCCESS_ROT_ERROR_RAD = 0.5 * np.pi
HOLD_OVERSHOOT_DEADBAND_M = 0.06
HOLD_OVERSHOOT_DECAY_RATE = 12.0


def _matrix_from_wxyz(quaternion):
    quaternion = np.asarray(quaternion, dtype=float)
    quaternion /= np.linalg.norm(quaternion)
    return Rotation.from_quat(np.r_[quaternion[1:], quaternion[0]]).as_matrix()


def _wxyz_from_matrix(matrix):
    xyzw = Rotation.from_matrix(matrix).as_quat()
    return np.r_[xyzw[3], xyzw[:3]]


def _quat_multiply_wxyz(left, right):
    lw, lx, ly, lz = np.asarray(left, dtype=float)
    rw, rx, ry, rz = np.asarray(right, dtype=float)
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ]
    )


def _yaw_matrix(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _geodesic_angle(left, right):
    relative = np.asarray(left).T @ np.asarray(right)
    return float(np.linalg.norm(Rotation.from_matrix(relative).as_rotvec()))


def _matrix_from_wxyz_numpy(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


class BowlContactEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        hand="inspire",
        reward_mode="soft-region",
        seed=0,
        episode_seconds=3.0,
        control_repeat=3,
        patch_points=96,
        randomize_reset=True,
        render_mode=None,
        approach_control_steps=30,
        pregrasp_mode="spider",
    ):
        super().__init__()
        if hand not in ("inspire", "allegro"):
            raise ValueError(f"Unknown hand: {hand}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"Unknown reward mode: {reward_mode}")
        if pregrasp_mode not in PREGRASP_MODES:
            raise ValueError(f"Unknown pregrasp mode: {pregrasp_mode}")
        self.hand = hand
        self.reward_mode = reward_mode
        self.pregrasp_mode = pregrasp_mode
        self.seed_value = int(seed)
        self.randomize_reset = bool(randomize_reset)
        self.render_mode = render_mode
        self.control_repeat = int(control_repeat)
        self.episode_seconds = float(episode_seconds)
        self.approach_control_steps = int(approach_control_steps)
        self.approach_sim_steps = self.approach_control_steps * self.control_repeat

        built = build_pad_model(SCENE_TEMPLATE.as_posix().format(hand=hand), hand)
        self.scene_path = Path(SCENE_TEMPLATE.as_posix().format(hand=hand))
        self.reference_path = self.scene_path.parent / "0" / "trajectory_mjwp.npz"
        self.model = built.model
        self.pads = built.contacts
        self._pad_site_ids = np.array(
            [self.model.site(pad.site_name).id for pad in built.contacts], dtype=int
        )
        self.data = mujoco.MjData(self.model)
        self.data_ref = mujoco.MjData(self.model)
        self.sim_dt = float(self.model.opt.timestep)
        if not np.isclose(float(control_repeat) * self.sim_dt, 0.03):
            raise ValueError("The approved policy rate is 30 Hz (3 steps x 0.01 s)")
        self.max_sim_steps = int(round(self.episode_seconds / self.sim_dt))
        self.max_control_steps = self.max_sim_steps // self.control_repeat
        self.control_dt = self.control_repeat * self.sim_dt

        self.object_joint_id = self.model.joint("right_object_joint").id
        self.object_qpos_adr = int(self.model.jnt_qposadr[self.object_joint_id])
        self.object_body_id = self.model.body("right_object").id
        self.palm_site_id = self.model.site("right_palm").id

        self.actuator_joint_qpos = np.array(
            [int(self.model.jnt_qposadr[int(self.model.actuator_trnid[i, 0])]) for i in range(self.model.nu)]
        )
        self.actuator_joint_dof = np.array(
            [int(self.model.jnt_dofadr[int(self.model.actuator_trnid[i, 0])]) for i in range(self.model.nu)]
        )
        self.ctrl_low = np.asarray(self.model.actuator_ctrlrange[:, 0], dtype=float)
        self.ctrl_high = np.asarray(self.model.actuator_ctrlrange[:, 1], dtype=float)
        self.qvel_scale = np.array(
            [0.5, 0.5, 0.5, 2.0, 2.0, 2.0] + [4.0] * (self.model.nu - 6),
            dtype=float,
        )
        action_scale = np.array([0.01, 0.01, 0.01, 0.10, 0.10, 0.10] + [0.08] * (self.model.nu - 6))
        self.action_scale = action_scale
        self.max_ctrl_lag = np.array(
            [MAX_WRIST_POS_LAG_M] * 3
            + [MAX_WRIST_ROT_LAG_RAD] * 3
            + [MAX_FINGER_CTRL_LAG_RAD] * (self.model.nu - 6),
            dtype=float,
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.model.nu,), dtype=np.float32)
        self._obs_dim = 3 * self.model.nu + 28
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self._obs_dim,), dtype=np.float32
        )

        self.geom_names = tuple(
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            for i in range(self.model.ngeom)
        )
        self._hand_geom = np.array([name.startswith("collision_hand_") for name in self.geom_names])
        self._object_geom = np.array(
            [
                name.startswith("right_object_") and name != "right_object_visual"
                for name in self.geom_names
            ]
        )
        self._floor_geom = np.array([name == "floor" for name in self.geom_names])

        reference = np.load(self.reference_path)["qpos"]
        if reference.ndim == 3:
            reference = reference.reshape(-1, self.model.nq)
        self.reference_q = np.asarray(reference, dtype=float)
        if self.reference_q.shape[1] != self.model.nq:
            raise ValueError("Reference trajectory dimension does not match the model")
        self.pregrasp_frame = int(PREGRASP_FRAME_BY_HAND[hand])
        self.pregrasp_clearance = float(PREGRASP_CLEARANCE_BY_HAND[hand])
        self.reference_start_frame = self.pregrasp_frame

        self.patches = self._build_patch_cache(patch_points)
        self._soft_patch_points = np.stack([patch.points for patch in self.patches])
        self._soft_patch_normals = np.stack([patch.normals for patch in self.patches])
        self._exact_patch_points = np.stack(
            [patch.center for patch in self.patches]
        )[:, None, :]
        self._exact_patch_normals = np.stack(
            [patch.center_normal for patch in self.patches]
        )[:, None, :]
        palm_reference = []
        for q in self.reference_q:
            self.data_ref.qpos[:] = q
            mujoco.mj_forward(self.model, self.data_ref)
            palm_reference.append(
                (
                    self.data_ref.site_xpos[self.palm_site_id].copy(),
                    self.data_ref.site_xmat[self.palm_site_id].reshape(3, 3).copy(),
                )
            )
        self.palm_reference_position = np.array([item[0] for item in palm_reference])
        self.palm_reference_rotation = np.array([item[1] for item in palm_reference])

        self._build_canonical_reset()
        self._success_tracker = StableLiftSuccessTracker(0.10, 0.3)
        self._prev_action = np.zeros(self.action_space.shape, dtype=float)
        self._success_awarded = False
        self._rng = np.random.default_rng(self.seed_value)
        self._renderer = None

    def _reference_path(self):
        return SCENE_TEMPLATE.with_name("0").parent / "0" / "trajectory_mjwp.npz"

    def _build_patch_cache(self, n_points):
        mesh = trimesh.load(OBJECT_MESH, process=False)
        mesh = mesh.to_mesh() if isinstance(mesh, trimesh.Scene) else mesh
        patches = []
        with np.load(CONTACT_LABELS) as labels:
            object_pose_cam = np.asarray(labels["object_pose_cam"][32], dtype=float)
            for finger in range(3):
                points = np.asarray(labels["stable_points_by_finger"][32, finger], dtype=float)
                points = points[np.isfinite(points).all(axis=1)]
                hand_indices = np.asarray(
                    labels["stable_hand_idx_by_finger"][32, finger], dtype=int
                )
                hand_indices = hand_indices[hand_indices >= 0]
                if not len(hand_indices):
                    raise ValueError(f"No hand normal indices for finger {finger}")
                hand_normals_obj = (
                    np.asarray(labels["hand_normals_cam"][32, hand_indices], dtype=float)
                    @ object_pose_cam[:3, :3]
                )
                mean_hand_normal = hand_normals_obj.mean(axis=0)
                mean_hand_normal /= np.linalg.norm(mean_hand_normal)
                region = SurfaceRegion.from_points(
                    mesh, points, 0.01, normal_hint=-mean_hand_normal
                )
                opposition = float(-np.dot(mean_hand_normal, region.normal_local))
                if opposition <= 0.5:
                    raise ValueError(
                        f"Finger {finger} patch normal disagrees with hand normal (-dot={opposition:.4f})"
                    )
                patches.append(sample_patch(region, n_points=n_points, seed=finger))
        return tuple(patches)

    def _joint_address(self, name):
        joint_id = self.model.joint(name).id
        return int(self.model.jnt_qposadr[joint_id])

    @staticmethod
    def _is_finger_distal_or_mid(geom_name):
        return ("palm" not in geom_name) and (
            geom_name.endswith("_0") or geom_name.endswith("_1")
        )

    def _hand_object_contacts(self):
        hand_object = 0
        thumb = False
        other = False
        for idx in range(self.data.ncon):
            g1, g2 = (int(value) for value in self.data.contact.geom[idx])
            hand_pair = (self._hand_geom[g1] and self._object_geom[g2]) or (
                self._hand_geom[g2] and self._object_geom[g1]
            )
            if not hand_pair:
                continue
            hand_id = g1 if self._hand_geom[g1] else g2
            hname = self.geom_names[hand_id]
            hand_object += 1
            if not self._is_finger_distal_or_mid(hname):
                continue
            if "_thumb_" in hname:
                thumb = True
            else:
                other = True
        return hand_object, thumb and other

    def _grasp_closure_telemetry(self):
        f_thumb_w = np.zeros(3, dtype=float)
        f_other_w = np.zeros(3, dtype=float)
        c_force = np.zeros(6, dtype=float)
        for idx in range(self.data.ncon):
            g1, g2 = (int(value) for value in self.data.contact.geom[idx])
            hand_is_g1 = bool(self._hand_geom[g1] and self._object_geom[g2])
            hand_is_g2 = bool(self._hand_geom[g2] and self._object_geom[g1])
            if not (hand_is_g1 or hand_is_g2):
                continue
            hand_id = g1 if hand_is_g1 else g2
            hname = self.geom_names[hand_id]
            if not self._is_finger_distal_or_mid(hname):
                continue
            mujoco.mj_contactForce(self.model, self.data, idx, c_force)
            frame = self.data.contact.frame[idx].reshape(3, 3)
            f_world = frame.T @ c_force[:3]
            f_on_obj = f_world if hand_is_g1 else -f_world
            if "_thumb_" in hname:
                f_thumb_w += f_on_obj
            else:
                f_other_w += f_on_obj
        ft = float(np.linalg.norm(f_thumb_w))
        fo = float(np.linalg.norm(f_other_w))
        if ft >= 1.5 and fo >= 1.5:
            opp_cos = float(-np.dot(f_thumb_w, f_other_w) / (ft * fo))
        else:
            opp_cos = 0.0
        return {
            "thumb_force_n": ft,
            "other_finger_force_n": fo,
            "opposition_cos": opp_cos,
            "opposed_closure": bool(ft >= 1.5 and fo >= 1.5 and opp_cos >= 0.5),
        }

    def _floor_object_contacts(self):
        count = 0
        for idx in range(self.data.ncon):
            g1, g2 = (int(value) for value in self.data.contact.geom[idx])
            if (self._floor_geom[g1] and self._object_geom[g2]) or (
                self._floor_geom[g2] and self._object_geom[g1]
            ):
                count += 1
        return count

    def _contact_penetrations_mm(self):
        ho_pen = 0.0
        self_pen = 0.0
        floor_pen = 0.0
        for idx in range(self.data.ncon):
            dist = float(self.data.contact.dist[idx])
            if dist >= 0.0:
                continue
            pen_mm = -dist * 1000.0
            g1, g2 = (int(value) for value in self.data.contact.geom[idx])
            h1, h2 = bool(self._hand_geom[g1]), bool(self._hand_geom[g2])
            if h1 and h2:
                if pen_mm > self_pen:
                    self_pen = pen_mm
            elif (h1 and self._object_geom[g2]) or (h2 and self._object_geom[g1]):
                if pen_mm > ho_pen:
                    ho_pen = pen_mm
            elif (h1 and self._floor_geom[g2]) or (h2 and self._floor_geom[g1]):
                if pen_mm > floor_pen:
                    floor_pen = pen_mm
        return ho_pen, self_pen, floor_pen

    def _init_wrist_metadata(self):
        wrist_pos_names = ("right_pos_x", "right_pos_y", "right_pos_z")
        wrist_rot_names = ("right_rot_x", "right_rot_y", "right_rot_z")
        wrist_ids = [self.model.joint(name).id for name in wrist_pos_names + wrist_rot_names]
        wrist_bodies = {int(self.model.jnt_bodyid[jid]) for jid in wrist_ids}
        if len(wrist_bodies) != 1:
            raise RuntimeError("Expected all 6 wrist root joints on one base body")
        wrist_body_id = next(iter(wrist_bodies))
        if int(self.model.body_parentid[wrist_body_id]) != 0:
            raise RuntimeError("Expected wrist base body to be a direct child of world")
        expected_axes = np.vstack([np.eye(3), np.eye(3)])
        for idx, jid in enumerate(wrist_ids):
            if not np.allclose(self.model.jnt_axis[jid], expected_axes[idx], atol=1e-6):
                raise RuntimeError(f"Unexpected wrist joint axis for joint id {jid}")
        self._wrist_pos_adrs = np.array(
            [int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in wrist_pos_names],
            dtype=int,
        )
        self._wrist_rot_adrs = np.array(
            [int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in wrist_rot_names],
            dtype=int,
        )
        self._wrist_body_pos = np.array(self.model.body_pos[wrist_body_id], dtype=float, copy=True)
        self._wrist_body_rot = _matrix_from_wxyz(self.model.body_quat[wrist_body_id])
        self._wrist_rot_low = np.array(
            [self.model.jnt_range[self.model.joint(name).id, 0] for name in wrist_rot_names],
            dtype=float,
        )
        self._wrist_rot_high = np.array(
            [self.model.jnt_range[self.model.joint(name).id, 1] for name in wrist_rot_names],
            dtype=float,
        )

    def _compute_analytic_pregrasp_q(self, frame):
        # 1. Lift hand +0.25 m in world z and settle the object for 2.0 s
        settle_q = self.reference_q[frame].copy()
        settle_q[self._wrist_pos_adrs] += self._wrist_body_rot.T @ np.array([0.0, 0.0, 0.25])
        self.data.qpos[:] = settle_q
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = settle_q[self.actuator_joint_qpos]
        settle_steps = int(round(2.0 / self.sim_dt))
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        if self._floor_object_contacts() == 0:
            raise RuntimeError("Bowl did not settle on the support surface")
        if self._hand_object_contacts()[0] != 0:
            raise RuntimeError("Bowl contacted the raised hand while settling")
        self._rest_object_position = self.data.qpos[
            self.object_qpos_adr:self.object_qpos_adr + 3
        ].copy()
        self._rest_object_quaternion = self.data.qpos[
            self.object_qpos_adr + 3:self.object_qpos_adr + 7
        ].copy()
        self._rest_object_quaternion /= np.linalg.norm(self._rest_object_quaternion)

        # 2. Robot-intrinsic open-hand configuration
        ctrl_range = self.ctrl_high - self.ctrl_low
        if self.hand == "allegro":
            q_open = self.ctrl_low + 0.15 * ctrl_range
            q_open[[6, 10, 14]] = 0.0
            q_open[18] = self.ctrl_low[18] + 0.90 * ctrl_range[18]
            q_open[19] = self.ctrl_low[19] + 0.25 * ctrl_range[19]
            clearance_z = 0.080
        else:
            q_open = self.ctrl_low + 0.10 * ctrl_range
            q_open[6] = self.ctrl_low[6] + 0.85 * ctrl_range[6]
            clearance_z = 0.070

        # 3. Intrinsic hand frame R_hand_0 at wrist zero + q_open
        work_q = self.data.qpos.copy()
        work_q[self._wrist_pos_adrs] = 0.0
        work_q[self._wrist_rot_adrs] = 0.0
        work_q[self.actuator_joint_qpos[6:]] = q_open[6:]
        self.data.qpos[:] = work_q
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        p_palm_w = self.data.site_xpos[self.palm_site_id].copy()
        p_pads_w = self.data.site_xpos[self._pad_site_ids].copy()
        p_gc_w = 0.5 * (p_pads_w[0] + 0.5 * (p_pads_w[1] + p_pads_w[2]))
        u_opp_h = 0.5 * (p_pads_w[1] + p_pads_w[2]) - p_pads_w[0]
        u_opp_h /= np.linalg.norm(u_opp_h)
        reach_raw_h = p_gc_w - p_palm_w
        u_reach_h = reach_raw_h - np.dot(reach_raw_h, u_opp_h) * u_opp_h
        u_reach_h /= np.linalg.norm(u_reach_h)
        R_hand_0 = np.column_stack([u_opp_h, u_reach_h, np.cross(u_opp_h, u_reach_h)])

        # 4. Target frame R_target from t=0 object contact patch centers & normals
        rest_rotation = _matrix_from_wxyz(self._rest_object_quaternion)
        c_w = np.array(
            [self._rest_object_position + rest_rotation @ patch.center for patch in self.patches]
        )
        n_w = np.array([rest_rotation @ patch.center_normal for patch in self.patches])
        u_opp_t = 0.5 * (n_w[1] + n_w[2]) - n_w[0]
        u_opp_t[2] = 0.0
        u_opp_t /= np.linalg.norm(u_opp_t)
        u_reach_t = np.array([0.0, 0.0, -1.0]) + 0.35 * u_opp_t
        u_reach_t /= np.linalg.norm(u_reach_t)
        u_opp_t = u_opp_t - np.dot(u_opp_t, u_reach_t) * u_reach_t
        u_opp_t /= np.linalg.norm(u_opp_t)
        R_target = np.column_stack([u_opp_t, u_reach_t, np.cross(u_opp_t, u_reach_t)])
        c_mid_w = 0.5 * (c_w[0] + 0.5 * (c_w[1] + c_w[2]))

        # 5. Closed-form wrist Euler angles + translation
        R_B = self._wrist_body_rot
        euler_xyz = Rotation.from_matrix(R_B.T @ (R_target @ R_hand_0.T) @ R_B).as_euler("XYZ")
        euler_xyz = self._unwrap_wrist_euler(euler_xyz, np.zeros(3, dtype=float))
        work_q[self._wrist_pos_adrs] = 0.0
        work_q[self._wrist_rot_adrs] = euler_xyz
        self.data.qpos[:] = work_q
        mujoco.mj_forward(self.model, self.data)
        p_pads_rot = self.data.site_xpos[self._pad_site_ids].copy()
        p_gc_rot = 0.5 * (p_pads_rot[0] + 0.5 * (p_pads_rot[1] + p_pads_rot[2]))
        q_pos = R_B.T @ (c_mid_w + np.array([0.0, 0.0, clearance_z]) - p_gc_rot)

        # 6. Apply analytic hand pose + settled bowl pose and settle 50 steps
        work_q[self._wrist_pos_adrs] = q_pos
        work_q[self._wrist_rot_adrs] = euler_xyz
        work_q[self.actuator_joint_qpos[6:]] = q_open[6:]
        work_q[self.object_qpos_adr:self.object_qpos_adr + 3] = self._rest_object_position
        work_q[self.object_qpos_adr + 3:self.object_qpos_adr + 7] = self._rest_object_quaternion
        self.data.qpos[:] = work_q
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = work_q[self.actuator_joint_qpos]
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        if self._floor_object_contacts() == 0:
            raise RuntimeError("Bowl did not remain supported under contact-prior pregrasp")
        if self._hand_object_contacts()[0] != 0:
            raise RuntimeError("Bowl contacted the contact-prior pregrasp hand while settling")
        self._pre_grasp_q = self.data.qpos.copy()
        self._canonical_pregrasp_palm_position = self.data.site_xpos[self.palm_site_id].copy()
        self._canonical_pregrasp_palm_rotation = (
            self.data.site_xmat[self.palm_site_id].reshape(3, 3).copy()
        )
        self._pre_grasp_lift = float(clearance_z)

    def _build_canonical_reset(self):
        self._init_wrist_metadata()
        frame = self.pregrasp_frame
        if self.pregrasp_mode == "contact-prior":
            self._compute_analytic_pregrasp_q(frame)
        else:
            pre_grasp_q = self.reference_q[frame].copy()
            self.data.qpos[:] = pre_grasp_q
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = pre_grasp_q[self.actuator_joint_qpos]
            mujoco.mj_forward(self.model, self.data)
            if self.pregrasp_clearance > 0.0:
                palm_before = self.data.site_xpos[self.palm_site_id].copy()
                jacobian = np.zeros((3, 3))
                epsilon = 1e-5
                for column, address in enumerate(self.actuator_joint_qpos[:3]):
                    self.data.qpos[address] += epsilon
                    mujoco.mj_forward(self.model, self.data)
                    jacobian[:, column] = (
                        self.data.site_xpos[self.palm_site_id] - palm_before
                    ) / epsilon
                    self.data.qpos[address] -= epsilon
                mujoco.mj_forward(self.model, self.data)
                delta = np.linalg.solve(
                    jacobian, np.array([0.0, 0.0, self.pregrasp_clearance])
                )
                for joint, address in enumerate(self.actuator_joint_qpos[:3]):
                    pre_grasp_q[address] += delta[joint]
                self.data.qpos[:] = pre_grasp_q
                self.data.qvel[:] = 0.0
                self.data.ctrl[:] = pre_grasp_q[self.actuator_joint_qpos]
            for actuator in range(self.model.nu):
                self.data.ctrl[actuator] = self.data.qpos[self.actuator_joint_qpos[actuator]]
            settle = int(round(2.0 / self.sim_dt))
            for _ in range(settle):
                mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            if self._floor_object_contacts() == 0:
                raise RuntimeError("Bowl did not settle on the support surface")
            if self._hand_object_contacts()[0] != 0:
                raise RuntimeError("Bowl contacted the pre-grasp hand while settling")
            self._pre_grasp_q = self.data.qpos.copy()
            self._canonical_pregrasp_palm_position = self.data.site_xpos[self.palm_site_id].copy()
            self._canonical_pregrasp_palm_rotation = (
                self.data.site_xmat[self.palm_site_id].reshape(3, 3).copy()
            )
            self._pre_grasp_lift = self.pregrasp_clearance
            self._rest_object_position = self.data.qpos[
                self.object_qpos_adr:self.object_qpos_adr + 3
            ].copy()
            self._rest_object_quaternion = self.data.qpos[
                self.object_qpos_adr + 3:self.object_qpos_adr + 7
            ].copy()
            self._rest_object_quaternion /= np.linalg.norm(self._rest_object_quaternion)

        raw_position = self.reference_q[:, self.object_qpos_adr:self.object_qpos_adr + 3]
        raw_quaternion = self.reference_q[:, self.object_qpos_adr + 3:self.object_qpos_adr + 7]
        raw_rotation = np.array([_matrix_from_wxyz(q) for q in raw_quaternion])
        initial_rotation = raw_rotation[frame]
        rest_rotation = _matrix_from_wxyz(self._rest_object_quaternion)
        alignment = rest_rotation @ initial_rotation.T
        canonical_position = (
            self._rest_object_position
            + (alignment @ (raw_position - raw_position[frame]).T).T
        )
        canonical_rotation = np.array([alignment @ rotation for rotation in raw_rotation])
        self._canonical_reference_position = canonical_position
        self._canonical_reference_rotation = canonical_rotation

    def _unwrap_wrist_euler(self, angles, reference):
        unwrapped = np.empty(3, dtype=float)
        for axis in range(3):
            candidates = [angles[axis] + 2.0 * np.pi * k for k in (-2, -1, 0, 1, 2)]
            in_range = [
                value
                for value in candidates
                if self._wrist_rot_low[axis] - 1e-9 <= value <= self._wrist_rot_high[axis] + 1e-9
            ]
            pool = in_range if in_range else candidates
            unwrapped[axis] = min(pool, key=lambda value: abs(value - reference[axis]))
        return unwrapped

    def _apply_planar_hand(self, q, dx, dy, dyaw):
        q = np.asarray(q, dtype=float).copy()
        q_pos = q[self._wrist_pos_adrs]
        q_rot = q[self._wrist_rot_adrs]
        body_pos = self._wrist_body_pos + self._wrist_body_rot @ q_pos
        body_rot = self._wrist_body_rot @ Rotation.from_euler("XYZ", q_rot).as_matrix()

        yaw = _yaw_matrix(dyaw)
        new_body_pos = (
            self._rest_object_position
            + np.array([dx, dy, 0.0], dtype=float)
            + yaw @ (body_pos - self._rest_object_position)
        )
        new_body_rot = yaw @ body_rot

        q[self._wrist_pos_adrs] = self._wrist_body_rot.T @ (new_body_pos - self._wrist_body_pos)
        euler = Rotation.from_matrix(self._wrist_body_rot.T @ new_body_rot).as_euler("XYZ")
        q[self._wrist_rot_adrs] = self._unwrap_wrist_euler(euler, q_rot)
        return q

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        attempts = 0
        for attempts in range(1, 51):
            if self.randomize_reset:
                dx = float(self._rng.uniform(-0.05, 0.05))
                dy = float(self._rng.uniform(-0.05, 0.05))
                dyaw = float(self._rng.uniform(-np.pi / 6.0, np.pi / 6.0))
            else:
                dx = dy = dyaw = 0.0
            yaw = _yaw_matrix(dyaw)
            rest_rotation = _matrix_from_wxyz(self._rest_object_quaternion)
            object_position = self._rest_object_position + np.array([dx, dy, 0.0])
            object_rotation = yaw @ rest_rotation
            object_quaternion = _wxyz_from_matrix(object_rotation)

            q = self._apply_planar_hand(self._pre_grasp_q, dx, dy, dyaw)
            self.data.qpos[:] = q
            self.data.qpos[self.object_qpos_adr:self.object_qpos_adr + 3] = object_position
            self.data.qpos[self.object_qpos_adr + 3:self.object_qpos_adr + 7] = object_quaternion
            self.data.qvel[:] = 0.0
            self._ctrl_target = np.array(
                [self.data.qpos[address] for address in self.actuator_joint_qpos],
                dtype=float,
            )
            self.data.ctrl[:] = self._ctrl_target
            mujoco.mj_forward(self.model, self.data)
            hand_contacts, _ = self._hand_object_contacts()
            if hand_contacts == 0 and self._floor_object_contacts() > 0:
                break
        else:
            raise RuntimeError(
                f"Reset failed after {attempts} re-sampling attempts for seed={seed}"
            )

        self._sim_step = 0
        self._control_step = 0
        self._episode_origin_position = object_position.copy()
        self._episode_origin_quaternion = object_quaternion.copy()
        self._episode_origin_rotation = _matrix_from_wxyz(self._episode_origin_quaternion)
        self._episode_yaw = dyaw
        self._episode_initial_z = float(self.data.xpos[self.object_body_id, 2])
        self._episode_pregrasp_act_q = self.data.qpos[self.actuator_joint_qpos].copy()
        self._success_tracker.reset()
        self._success = False
        self._success_awarded = False
        self._prev_action[:] = 0.0
        self._ref_q_episode = np.array(
            [self._apply_planar_hand(q_ref, dx, dy, dyaw) for q_ref in self.reference_q]
        )
        self._ref_object_position = (
            object_position
            + (yaw @ (self._canonical_reference_position - self._rest_object_position).T).T
        )
        self._ref_object_rotation = np.array(
            [yaw @ rotation for rotation in self._canonical_reference_rotation]
        )
        info = self._episode_info(hand_contacts)
        info["reset_attempts"] = int(attempts)
        return self._observation(), info

    def _reference_index(self):
        effective_sim_step = max(0, self._sim_step - self.approach_sim_steps)
        return min(
            self.reference_start_frame + effective_sim_step,
            len(self._ref_q_episode) - 1,
        )

    def _reference_pose(self):
        idx = self._reference_index()
        return self._ref_object_position[idx], self._ref_object_rotation[idx], idx

    def _current_object_pose(self):
        return (
            self.data.xpos[self.object_body_id].copy(),
            self.data.xmat[self.object_body_id].reshape(3, 3).copy(),
        )

    def _pad_local(self, position, rotation):
        world_points = self.data.site_xpos[self._pad_site_ids]
        world_normals = self.data.site_xmat[self._pad_site_ids].reshape(-1, 3, 3)[:, :, 2]
        points = (world_points - position) @ rotation
        normals = world_normals @ rotation
        return points, normals

    def _contact_reward(self, position=None, rotation=None):
        if position is None or rotation is None:
            position, rotation = self._current_object_pose()
        pad_points, pad_normals = self._pad_local(position, rotation)
        if self.reward_mode == "exact-point":
            patch_points = self._exact_patch_points
            patch_normals = self._exact_patch_normals
        else:
            patch_points = self._soft_patch_points
            patch_normals = self._soft_patch_normals
        return contact_reward(
            pad_points, pad_normals, patch_points, patch_normals
        )

    def _object_follow_reward(self, current_position=None, current_rotation=None):
        if current_position is None or current_rotation is None:
            current_position, current_rotation = self._current_object_pose()
        target_position, target_rotation, _ = self._reference_pose()
        return object_follow_reward(
            current_position,
            current_rotation,
            target_position,
            target_rotation,
            origin_position=self._episode_origin_position,
            origin_rotation=self._episode_origin_rotation,
        )

    def _robot_follow_reward(self):
        idx = self._reference_index()
        q = self.data.qpos[self.actuator_joint_qpos]
        q_ref = self._ref_q_episode[idx][self.actuator_joint_qpos]
        current_position = self.data.site_xpos[self.palm_site_id]
        current_rotation = self.data.site_xmat[self.palm_site_id].reshape(3, 3)
        raw_ref_position = self.palm_reference_position[idx]
        raw_ref_rotation = self.palm_reference_rotation[idx]
        if self._sim_step < self.approach_sim_steps:
            alpha = min(
                1.0, float(self._sim_step) / float(max(1, self.approach_sim_steps))
            )
            q_ref = (1.0 - alpha) * self._episode_pregrasp_act_q + alpha * q_ref
            canonical_ref_position = (
                (1.0 - alpha) * self._canonical_pregrasp_palm_position
                + alpha * raw_ref_position
            )
            slerp = Slerp(
                [0.0, 1.0],
                Rotation.from_matrix(
                    np.stack([self._canonical_pregrasp_palm_rotation, raw_ref_rotation])
                ),
            )
            canonical_ref_rotation = slerp(alpha).as_matrix()
        else:
            canonical_ref_position = raw_ref_position
            canonical_ref_rotation = raw_ref_rotation
        joint_term = 1.0 - np.tanh(np.linalg.norm(q - q_ref))
        ref_position = (
            self._episode_origin_position
            + (_yaw_matrix(self._episode_yaw) @ (canonical_ref_position - self._rest_object_position))
        )
        ref_rotation = _yaw_matrix(self._episode_yaw) @ canonical_ref_rotation
        position_term = 1.0 - np.tanh(np.linalg.norm(current_position - ref_position))
        rotation_term = 1.0 - np.tanh(_geodesic_angle(current_rotation, ref_rotation))
        return float(0.1 * joint_term + position_term + rotation_term)

    def _observation(self):
        idx = self._reference_index()
        target_position = self._ref_object_position[idx]
        target_quaternion = _wxyz_from_matrix(self._ref_object_rotation[idx])
        object_position, object_rotation = self._current_object_pose()
        palm_position = self.data.site_xpos[self.palm_site_id]
        palm_rotation = self.data.site_xmat[self.palm_site_id].reshape(3, 3)
        pad_points_local, _ = self._pad_local(object_position, object_rotation)
        return build_observation(
            self.data.qpos[self.actuator_joint_qpos],
            self.ctrl_low,
            self.ctrl_high,
            self.data.qvel[self.actuator_joint_dof],
            self.qvel_scale,
            self._ctrl_target,
            self.max_ctrl_lag,
            object_position,
            _wxyz_from_matrix(object_rotation),
            self._episode_origin_position,
            self._episode_origin_quaternion,
            target_position,
            target_quaternion,
            palm_position,
            _wxyz_from_matrix(palm_rotation),
            pad_points_local,
            self._sim_step / max(1, self.max_sim_steps - 1),
        )

    def _episode_info(
        self,
        hand_contacts=None,
        soft_reward=None,
        floor_contacts=None,
        object_rotation=None,
        penetrations_mm=None,
    ):
        if hand_contacts is None:
            hand_contacts, _ = self._hand_object_contacts()
        if floor_contacts is None:
            floor_contacts = self._floor_object_contacts()
        if soft_reward is None:
            soft_reward = self._contact_reward().reward
        if object_rotation is None:
            object_rotation = self.data.xmat[self.object_body_id].reshape(3, 3)
        if penetrations_mm is None:
            penetrations_mm = self._contact_penetrations_mm()
        ho_pen_mm, self_pen_mm, floor_pen_mm = penetrations_mm
        lift = float(self.data.xpos[self.object_body_id, 2] - self._episode_initial_z)
        tilt_deg = float(np.degrees(np.arccos(np.clip(object_rotation[2, 2], -1.0, 1.0))))
        return {
            "hand_object_contacts": int(hand_contacts),
            "floor_object_contacts": int(floor_contacts),
            "hand_object_penetration_mm": float(ho_pen_mm),
            "hand_self_penetration_mm": float(self_pen_mm),
            "hand_floor_penetration_mm": float(floor_pen_mm),
            "lift_m": lift,
            "object_tilt_deg": tilt_deg,
            "progress": self._sim_step / max(1, self.max_sim_steps - 1),
            "soft_contact_reward": float(soft_reward),
            "success": bool(self._success),
        }

    def step(self, action):
        action = np.nan_to_num(np.asarray(action, dtype=np.float32))
        action = np.clip(action, -1.0, 1.0)
        smooth_term = 0.0
        self._ctrl_target = np.clip(
            self._ctrl_target + self.action_scale * action,
            self.ctrl_low,
            self.ctrl_high,
        )
        q_all = self.data.qpos[self.actuator_joint_qpos]
        self._ctrl_target = np.clip(
            self._ctrl_target,
            np.maximum(self.ctrl_low, q_all - self.max_ctrl_lag),
            np.minimum(self.ctrl_high, q_all + self.max_ctrl_lag),
        )
        self.data.ctrl[:] = self._ctrl_target
        for _ in range(self.control_repeat):
            mujoco.mj_step(self.model, self.data)
            self._sim_step += 1
        self._control_step += 1
        q_all_post = self.data.qpos[self.actuator_joint_qpos]
        self._ctrl_target = np.clip(
            self._ctrl_target,
            np.maximum(self.ctrl_low, q_all_post - self.max_ctrl_lag),
            np.minimum(self.ctrl_high, q_all_post + self.max_ctrl_lag),
        )
        self.data.ctrl[:] = self._ctrl_target
        wrist_lag_z_mm = float(
            (self._wrist_body_rot @ (self._ctrl_target[:3] - q_all_post[:3]))[2] * 1000.0
        )

        object_position, object_rotation = self._current_object_pose()
        target_position, target_rotation, _ = self._reference_pose()
        odom = object_follow_reward(
            object_position,
            object_rotation,
            target_position,
            target_rotation,
            origin_position=self._episode_origin_position,
            origin_rotation=self._episode_origin_rotation,
        )
        hand_contacts, thumb_and_other = self._hand_object_contacts()
        closure_telemetry = self._grasp_closure_telemetry()
        floor_contacts = self._floor_object_contacts()
        ho_pen_mm, self_pen_mm, floor_pen_mm = self._contact_penetrations_mm()
        max_finger_torque_nm = float(np.max(np.abs(self.data.actuator_force[6:])))
        contact_result = self._contact_reward(object_position, object_rotation)
        lift = float(self.data.xpos[self.object_body_id, 2] - self._episode_initial_z)

        ref_disp = float(np.linalg.norm(target_position - self._episode_origin_position))
        obj_disp = float(np.linalg.norm(object_position - self._episode_origin_position))
        overshoot_m = max(0.0, obj_disp - ref_disp)
        pos_err = float(np.linalg.norm(target_position - object_position))
        rot_err = float(_geodesic_angle(target_rotation, object_rotation))
        track_gate = contact_track_gate(ref_disp, pos_err, rot_err)

        geometry_term, binary_term = contact_terms(
            self.reward_mode, contact_result.reward, thumb_and_other
        )
        geometry_term *= track_gate
        binary_term *= track_gate
        contact_term = geometry_term + binary_term
        follow_term = (
            self._robot_follow_reward() * track_gate
            if self.reward_mode == "paper-Rf"
            else 0.0
        )

        pose_valid_for_success = (
            (ref_disp > MIN_LIFT_PHASE_REF_DISP_M)
            and (rot_err <= MAX_SUCCESS_ROT_ERROR_RAD)
        )
        airborne_clean_opposed = (
            bool(thumb_and_other)
            and (floor_contacts == 0)
            and (ho_pen_mm <= MAX_CLEAN_PENETRATION_MM)
            and (self_pen_mm <= MAX_CLEAN_PENETRATION_MM)
            and pose_valid_for_success
        )
        self._success = self._success_tracker.update(
            lift, airborne_clean_opposed, self.control_dt
        )
        success_event = bool(self._success and not self._success_awarded)
        if success_event:
            self._success_awarded = True
            success_reward = 15.0
        elif (
            self._success
            and lift >= self._success_tracker.lift_threshold_m
            and airborne_clean_opposed
        ):
            hold_rot_scale = max(0.0, math.cos(rot_err))
            hold_overshoot_scale = math.exp(
                -HOLD_OVERSHOOT_DECAY_RATE
                * max(0.0, overshoot_m - HOLD_OVERSHOOT_DEADBAND_M)
            )
            success_reward = 4.0 * hold_rot_scale * hold_overshoot_scale
        else:
            success_reward = 0.0
        reward = follow_term + odom + contact_term + success_reward

        terminated = False
        truncated = bool(self._control_step >= self.max_control_steps)
        info = self._episode_info(
            hand_contacts,
            geometry_term,
            floor_contacts=floor_contacts,
            object_rotation=object_rotation,
            penetrations_mm=(ho_pen_mm, self_pen_mm, floor_pen_mm),
        )
        info.update(
            {
                "max_finger_torque_nm": max_finger_torque_nm,
                "wrist_lag_z_mm": wrist_lag_z_mm,
                "rot_error_deg": float(np.degrees(rot_err)),
                "thumb_force_n": float(closure_telemetry["thumb_force_n"]),
                "other_finger_force_n": float(closure_telemetry["other_finger_force_n"]),
                "opposition_cos": float(closure_telemetry["opposition_cos"]),
                "opposed_closure": bool(closure_telemetry["opposed_closure"]),
                "reward_follow": float(follow_term),
                "reward_object": float(odom),
                "reward_contact": float(contact_term),
                "reward_contact_geometry": float(geometry_term),
                "reward_contact_binary": float(binary_term),
                "reward_track_gate": float(track_gate),
                "reward_smooth": float(smooth_term),
                "reward_success": float(success_reward),
                "reward_total": float(reward),
                "success_event": success_event,
                "contact_distance_mm": (1000.0 * contact_result.distances).tolist(),
                "contact_alignment": contact_result.alignments.tolist(),
            }
        )
        self._prev_action[:] = action
        return self._observation(), float(reward), terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            cam_outer = mujoco.MjvCamera()
            cam_outer.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam_outer.trackbodyid = self.object_body_id
            cam_outer.distance = 0.55
            cam_outer.azimuth = 140
            cam_outer.elevation = -22
            cam_inner = mujoco.MjvCamera()
            cam_inner.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam_inner.trackbodyid = self.object_body_id
            cam_inner.distance = 0.50
            cam_inner.azimuth = -40
            cam_inner.elevation = -35
            self._render_camera_outer = cam_outer
            self._render_camera_inner = cam_inner
        self._renderer.update_scene(self.data, camera=self._render_camera_outer)
        img_outer = self._renderer.render()
        self._renderer.update_scene(self.data, camera=self._render_camera_inner)
        img_inner = self._renderer.render()
        return np.hstack([img_outer, img_inner])

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None