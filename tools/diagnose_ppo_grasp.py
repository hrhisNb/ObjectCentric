"""Reproduce the MuJoCo graspability diagnostics for 024_bowl."""

import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim.ppo_contact_env import BowlContactEnv
from sim.ppo_contact_rewards import object_follow_reward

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


def reward_landscape(rounds=100):
    env = BowlContactEnv("inspire", "soft-region", seed=0, randomize_reset=False)
    env.reset(seed=0)
    indices = np.array(
        [
            min(env.reference_start_frame + 3 * step, len(env.reference_q) - 1)
            for step in range(rounds)
        ]
    )
    target_position = env._canonical_reference_position[indices]
    target_rotation = env._canonical_reference_rotation[indices]
    static_quaternion = env._rest_object_quaternion
    static_rotation = Rotation.from_quat(
        np.r_[static_quaternion[1:], static_quaternion[0]]
    ).as_matrix()
    static_ro = np.array(
        [
            object_follow_reward(
                env._rest_object_position,
                static_rotation,
                target_position[index],
                target_rotation[index],
            )
            for index in range(rounds)
        ]
    )
    result = {
        "reference_z": {
            "start_m": float(target_position[0, 2]),
            "max_m": float(target_position[:, 2].max()),
            "final_m": float(target_position[-1, 2]),
            "curve_100": target_position[:, 2].tolist(),
        },
        "static_ro_sum": float(static_ro.sum()),
        "static_ro_mean": float(static_ro.mean()),
        "oracle_ro_sum": 2.0 * rounds,
        "ro_gap_sum": float(2.0 * rounds - static_ro.sum()),
        "ro_gap_per_step": float(2.0 - static_ro.mean()),
    }
    audit_path = (
        PROJECT_ROOT
        / "data"
        / "experiments"
        / "ppo_contact_150k"
        / "inspire"
        / "reward_audit.json"
    )
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))["eval_150k"]
        oracle_hand_term = {
            "paper-Rf": 2.1,
            "exact-point": 2.0,
            "soft-region": 2.0,
            "no-contact-control": 0.0,
        }
        totals = {}
        for mode, oracle_hand in oracle_hand_term.items():
            means = audit[mode]["means"]
            static_contact = (
                means["R_f"] + means["R_geometry"] + means["R_binary"]
            )
            static_total = result["static_ro_sum"] + static_contact * rounds
            oracle_total = (2.0 + oracle_hand + (0.0 if mode == "no-contact-control" else 1.0)) * rounds + 15.0
            totals[mode] = {
                "static_total": float(static_total),
                "oracle_total": float(oracle_total),
                "total_gap": float(oracle_total - static_total),
                "ro_gap_share_pct": float(
                    100.0 * result["ro_gap_sum"] / (oracle_total - static_total)
                ),
            }
        result["counterfactual_totals"] = totals
        result["assumptions"] = (
            "Oracle R_o=2/step, thumb+other contact=1/step, geometry=2/step, "
            "paper hand term=2.1/step, one success step=15. Static contact "
            "terms use measured 150k evaluation means."
        )
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    output = output_dir()
    output.mkdir(parents=True, exist_ok=True)

    report = {
        "physics": {},
        "official_forward": {},
        "open_loop": {},
        "reward_landscape": reward_landscape(),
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