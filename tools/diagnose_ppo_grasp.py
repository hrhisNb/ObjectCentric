"""Reproduce the MuJoCo graspability diagnostics for 024_bowl."""

import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim.ppo_contact_env import REWARD_MODES, BowlContactEnv
from sim.ppo_contact_rewards import (
    StableLiftSuccessTracker,
    contact_track_gate,
    object_follow_reward,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def output_dir():
    return PROJECT_ROOT / "data" / "experiments" / "ppo_contact_diagnostics"


def physics_summary(hand):
    env = BowlContactEnv(hand, "soft-region", seed=0)
    model = env.model
    object_body = model.body("right_object").id
    object_pairs = []
    for index in range(model.npair):
        name1 = model.geom(model.pair_geom1[index]).name
        name2 = model.geom(model.pair_geom2[index]).name
        hand_object = (
            name1.startswith("right_object_") and name2.startswith("collision_hand_")
        ) or (
            name2.startswith("right_object_") and name1.startswith("collision_hand_")
        )
        if hand_object:
            object_pairs.append(
                {
                    "dim": int(model.pair_dim[index]),
                    "friction": model.pair_friction[index].tolist(),
                }
            )
    summary = {
        "object_mass_kg": float(model.body_mass[object_body]),
        "hand_object_pair_count": len(object_pairs),
        "pair_dims": sorted({item["dim"] for item in object_pairs}),
        "pair_frictions": sorted({tuple(item["friction"]) for item in object_pairs}),
    }
    env.close()
    return summary


def official_forward(hand, video_path=None):
    env = BowlContactEnv(
        hand,
        "paper-Rf",
        seed=0,
        randomize_reset=False,
        render_mode="rgb_array" if video_path else None,
    )
    trajectory = np.load(env.reference_path)
    qpos = trajectory["qpos"].reshape(-1, env.model.nq)
    ctrl = trajectory["ctrl"].reshape(-1, env.model.nu)
    env.data.qpos[:] = qpos[0]
    env.data.qvel[:] = 0.0
    env.data.ctrl[:] = ctrl[0]
    mujoco.mj_forward(env.model, env.data)
    start_z = float(env.data.xpos[env.object_body_id, 2])
    frames = [env.render()] if video_path else None
    max_z = start_z
    for frame in range(len(qpos)):
        env.data.ctrl[:] = ctrl[frame]
        mujoco.mj_step(env.model, env.data)
        max_z = max(max_z, float(env.data.xpos[env.object_body_id, 2]))
        if video_path:
            frames.append(env.render())
    final_z = float(env.data.xpos[env.object_body_id, 2])
    contacts = env._hand_object_contacts()
    env.close()
    if video_path and frames:
        imageio.mimsave(video_path, frames, fps=100)
    return {
        "start_z_m": start_z,
        "max_lift_mm": (max_z - start_z) * 1000.0,
        "final_lift_mm": (final_z - start_z) * 1000.0,
        "final_hand_object_contacts": int(contacts[0]),
        "final_thumb_and_other": bool(contacts[1]),
        "success_10cm": bool((max_z - start_z) >= 0.10),
    }


def open_loop_trial(hand, frame, closure_fraction, video_path=None):
    env = BowlContactEnv(
        hand,
        "soft-region",
        seed=0,
        randomize_reset=False,
        render_mode="rgb_array" if video_path else None,
    )
    start_qpos = env.reference_q[frame].copy()
    env.data.qpos[:] = start_qpos
    env.data.qvel[:] = 0.0
    env.data.ctrl[:] = start_qpos[env.actuator_joint_qpos]
    mujoco.mj_forward(env.model, env.data)

    palm_before = env.data.site_xpos[env.palm_site_id].copy()
    translation_jacobian = np.zeros((3, 3))
    epsilon = 1e-5
    for column, address in enumerate(env.actuator_joint_qpos[:3]):
        env.data.qpos[address] += epsilon
        mujoco.mj_forward(env.model, env.data)
        translation_jacobian[:, column] = (
            env.data.site_xpos[env.palm_site_id] - palm_before
        ) / epsilon
        env.data.qpos[address] -= epsilon
    mujoco.mj_forward(env.model, env.data)
    lift_delta = np.linalg.solve(translation_jacobian, np.array([0.0, 0.0, 0.15]))

    start_z = float(env.data.xpos[env.object_body_id, 2])
    max_z = start_z
    max_contacts = 0
    ever_thumb_and_other = False
    frames = [env.render()] if video_path else None

    def drive(target, steps):
        nonlocal max_z, max_contacts, ever_thumb_and_other
        start = env.data.qpos[env.actuator_joint_qpos].copy()
        for step in range(steps):
            env.data.ctrl[:] = start + (target - start) * (step + 1) / steps
            mujoco.mj_step(env.model, env.data)
            max_z = max(max_z, float(env.data.xpos[env.object_body_id, 2]))
            contacts = env._hand_object_contacts()
            max_contacts = max(max_contacts, contacts[0])
            ever_thumb_and_other = ever_thumb_and_other or contacts[1]
            if video_path:
                frames.append(env.render())

    drive(start_qpos[env.actuator_joint_qpos], 20)
    closed_qpos = start_qpos.copy()
    for actuator in range(6, env.model.nu):
        address = env.actuator_joint_qpos[actuator]
        closed_qpos[address] = start_qpos[address] + closure_fraction * (
            env.ctrl_high[actuator] - start_qpos[address]
        )
    drive(closed_qpos[env.actuator_joint_qpos], 50)

    lifted_qpos = closed_qpos.copy()
    for joint in range(3):
        lifted_qpos[env.actuator_joint_qpos[joint]] += lift_delta[joint]
    drive(lifted_qpos[env.actuator_joint_qpos], 50)
    drive(lifted_qpos[env.actuator_joint_qpos], 70)
    final_z = float(env.data.xpos[env.object_body_id, 2])
    env.close()
    if video_path and frames:
        imageio.mimsave(video_path, frames, fps=100)
    return {
        "frame": int(frame),
        "closure_fraction": float(closure_fraction),
        "max_lift_mm": float((max_z - start_z) * 1000.0),
        "final_lift_mm": float((final_z - start_z) * 1000.0),
        "max_hand_object_contacts": int(max_contacts),
        "ever_thumb_and_other": bool(ever_thumb_and_other),
        "success_10cm": bool((max_z - start_z) >= 0.10),
    }


def reward_landscape(hand="allegro", rounds=100):
    env = BowlContactEnv(hand, "soft-region", seed=0, randomize_reset=False)
    env.reset(seed=0)
    control_dt = env.control_dt
    rest_pos = env._rest_object_position.copy()
    rest_rot = Rotation.from_quat(
        np.r_[env._rest_object_quaternion[1:], env._rest_object_quaternion[0]]
    ).as_matrix()

    target_positions = []
    target_rotations = []
    for step in range(1, rounds + 1):
        env._sim_step = step * env.control_repeat
        pos, rot, _ = env._reference_pose()
        target_positions.append(pos.copy())
        target_rotations.append(rot.copy())
    target_positions = np.asarray(target_positions, dtype=float)
    target_rotations = np.asarray(target_rotations, dtype=float)
    ref_lifts = target_positions[:, 2] - rest_pos[2]

    def evaluate_scenario(name, pos_fn, rot_fn, airborne_fn, rf_scale_fn):
        tracker = StableLiftSuccessTracker(0.10, 0.3)
        awarded = False
        ro_sum = 0.0
        rf_sum = 0.0
        geom_sum = 0.0
        bin_sum = 0.0
        succ_sum = 0.0
        gate_sum = 0.0
        for step in range(rounds):
            t_pos = target_positions[step]
            t_rot = target_rotations[step]
            obj_pos = pos_fn(step, t_pos)
            obj_rot = rot_fn(step, t_rot)
            ro = object_follow_reward(obj_pos, obj_rot, t_pos, t_rot)
            z_lag = max(0.0, float(t_pos[2] - obj_pos[2]))
            gate = contact_track_gate(float(ref_lifts[step]), z_lag)
            lift = float(obj_pos[2] - rest_pos[2])
            airborne_opposed = bool(airborne_fn(step, lift))
            success = tracker.update(lift, airborne_opposed, control_dt)
            if success and not awarded:
                awarded = True
                r_succ = 10.0
            elif success and lift >= tracker.lift_threshold_m and airborne_opposed:
                r_succ = 0.5
            else:
                r_succ = 0.0
            ro_sum += ro
            rf_sum += float(rf_scale_fn(step, t_pos, obj_pos))
            geom_sum += 2.0 * gate
            bin_sum += 1.0 * gate
            succ_sum += r_succ
            gate_sum += gate

        totals_by_mode = {}
        for mode in REWARD_MODES:
            r_f = rf_sum if mode == "paper-Rf" else 0.0
            r_g = geom_sum if mode in ("exact-point", "soft-region") else 0.0
            r_b = bin_sum if mode != "no-contact-control" else 0.0
            total = ro_sum + r_f + r_g + r_b + succ_sum
            totals_by_mode[mode] = {
                "R_o_sum": float(ro_sum),
                "R_f_sum": float(r_f),
                "R_geom_sum": float(r_g),
                "R_bin_sum": float(r_b),
                "R_succ_sum": float(succ_sum),
                "total": float(total),
            }
        return {
            "scenario": name,
            "mean_track_gate": float(gate_sum / rounds),
            "by_mode": totals_by_mode,
        }

    # Tier 1: Static bowl pinned on the table (full local contact, hand stays at table)
    # For paper-Rf, palm stays near table instead of following lifted reference palm.
    tier1 = evaluate_scenario(
        "tier1_static_table_pin",
        pos_fn=lambda step, t_pos: rest_pos,
        rot_fn=lambda step, t_rot: rest_rot,
        airborne_fn=lambda step, lift: False,
        rf_scale_fn=lambda step, t_pos, obj_pos: 0.1 + (1.0 - np.tanh(float(np.linalg.norm(t_pos - obj_pos)))) + 1.0,
    )
    # Tier 2: Half-lift (follows reference XY/Z up to +10 cm and holds airborne opposed grasp)
    tier2 = evaluate_scenario(
        "tier2_half_lift_10cm_hold",
        pos_fn=lambda step, t_pos: np.array(
            [t_pos[0], t_pos[1], min(float(t_pos[2]), float(rest_pos[2] + 0.10))]
        ),
        rot_fn=lambda step, t_rot: t_rot,
        airborne_fn=lambda step, lift: lift >= 0.02,
        rf_scale_fn=lambda step, t_pos, obj_pos: 0.1 + (1.0 - np.tanh(float(np.linalg.norm(t_pos - obj_pos)))) + 1.0,
    )
    # Tier 3: Oracle full reference tracking
    tier3 = evaluate_scenario(
        "tier3_oracle_full_track",
        pos_fn=lambda step, t_pos: t_pos,
        rot_fn=lambda step, t_rot: t_rot,
        airborne_fn=lambda step, lift: lift >= 0.02,
        rf_scale_fn=lambda step, t_pos, obj_pos: 2.1,
    )

    result = {
        "hand": hand,
        "rounds": int(rounds),
        "approach_control_steps": int(env.approach_control_steps),
        "reference_lift_mm": {
            "step_1": float(1000.0 * ref_lifts[0]),
            "step_15": float(1000.0 * ref_lifts[14]),
            "step_25": float(1000.0 * ref_lifts[24]),
            "step_58": float(1000.0 * ref_lifts[57]),
            "max": float(1000.0 * ref_lifts.max()),
            "final": float(1000.0 * ref_lifts[-1]),
        },
        "scenarios": {
            "tier1_static_table_pin": tier1,
            "tier2_half_lift_10cm_hold": tier2,
            "tier3_oracle_full_track": tier3,
        },
        "gaps_by_mode": {
            mode: {
                "tier2_minus_tier1": float(
                    tier2["by_mode"][mode]["total"] - tier1["by_mode"][mode]["total"]
                ),
                "tier3_minus_tier1": float(
                    tier3["by_mode"][mode]["total"] - tier1["by_mode"][mode]["total"]
                ),
                "tier3_minus_tier2": float(
                    tier3["by_mode"][mode]["total"] - tier2["by_mode"][mode]["total"]
                ),
            }
            for mode in REWARD_MODES
        },
    }
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--landscape-only", action="store_true")
    parser.add_argument("--hand", choices=["inspire", "allegro"], default="allegro")
    args = parser.parse_args()
    if args.landscape_only:
        print(json.dumps(reward_landscape(hand=args.hand), indent=2))
        return
    output = output_dir()
    output.mkdir(parents=True, exist_ok=True)

    report = {
        "physics": {},
        "official_forward": {},
        "open_loop": {},
        "reward_landscape": reward_landscape(hand=args.hand),
    }
    for hand in ("inspire", "allegro"):
        report["physics"][hand] = physics_summary(hand)
        report["official_forward"][hand] = official_forward(
            hand,
            None if args.no_video else output / f"official_{hand}.mp4",
        )
        report["open_loop"][hand] = {
            "clean_pregrasp": {},
            "contact_start": {},
        }
        for frame in (29, 46, 79, 68):
            if hand == "inspire" and frame in (29, 79):
                group = "clean_pregrasp" if frame == 29 else "contact_start"
            elif hand == "allegro" and frame in (46, 68):
                group = "clean_pregrasp" if frame == 46 else "contact_start"
            else:
                continue
            for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
                report["open_loop"][hand][group][str(fraction)] = open_loop_trial(
                    hand, frame, fraction
                )
    selected_videos = {
        ("inspire", "clean_pregrasp", 0.6),
        ("allegro", "clean_pregrasp", 0.8),
        ("inspire", "contact_start", 0.8),
    }
    if not args.no_video:
        for hand, group, fraction in selected_videos:
            frame = 29 if group == "clean_pregrasp" else 79
            if hand == "allegro":
                frame = 46 if group == "clean_pregrasp" else 68
            report["open_loop"][hand][group][str(fraction)]["video_trial"] = open_loop_trial(
                hand,
                frame,
                fraction,
                output / f"open_loop_{hand}_{group}_close{int(fraction * 100)}.mp4",
            )
    path = output / "diagnostics.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved: {path}")


if __name__ == "__main__":
    main()