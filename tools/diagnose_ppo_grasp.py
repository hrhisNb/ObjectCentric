"""Reproduce the MuJoCo graspability diagnostics for 024_bowl."""

import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim.ppo_contact_env import PREGRASP_MODES, REWARD_MODES, BowlContactEnv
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


def reward_landscape(hand="allegro", rounds=100, pregrasp_mode="spider"):
    def _world_dz_action(env, dz_m):
        action = np.zeros(env.model.nu, dtype=np.float32)
        delta_q = env._wrist_body_rot.T @ np.array([0.0, 0.0, float(dz_m)], dtype=float)
        action[:3] = np.clip(delta_q / env.action_scale[:3], -1.0, 1.0)
        return action

    def _finger_close_action(env, target_fingers):
        action = np.zeros(env.model.nu, dtype=np.float32)
        action[6:] = np.clip(
            (target_fingers - env._ctrl_target[6:]) / env.action_scale[6:],
            -1.0,
            1.0,
        )
        return action

    def rollout_policy(name, step_action_fn):
        by_mode = {}
        phys_summary = None
        for mode in REWARD_MODES:
            env = BowlContactEnv(
                hand,
                mode,
                seed=0,
                randomize_reset=False,
                pregrasp_mode=pregrasp_mode,
            )
            env.reset(seed=0)
            init_fingers = env._ctrl_target[6:].copy()
            target_fingers_80 = init_fingers + 0.8 * (env.ctrl_high[6:] - init_fingers)
            if hand == "allegro" and pregrasp_mode == "contact-prior":
                # Keep abduction joints centered during open-loop pinch test
                target_fingers_80[[0, 4, 8]] = 0.0
            ro_sum = rf_sum = rg_sum = rb_sum = rs_sum = tot_sum = gate_sum = 0.0
            airborne_steps = 0
            max_airborne_mm = 0.0
            max_lift_mm = 0.0
            final_lift_mm = 0.0
            max_ho_pen_mm = 0.0
            max_self_pen_mm = 0.0
            max_floor_pen_mm = 0.0
            max_finger_torque_nm = 0.0
            opposed_closure_steps = 0
            airborne_opp_cos = []
            airborne_pinch_forces = []
            success = False
            for step in range(1, rounds + 1):
                action = step_action_fn(env, step, target_fingers_80)
                _, rew, _, _, info = env.step(action)
                ro_sum += float(info["reward_object"])
                rf_sum += float(info["reward_follow"])
                rg_sum += float(info["reward_contact_geometry"])
                rb_sum += float(info["reward_contact_binary"])
                rs_sum += float(info["reward_success"])
                tot_sum += float(rew)
                gate_sum += float(info["reward_track_gate"])
                max_ho_pen_mm = max(max_ho_pen_mm, float(info["hand_object_penetration_mm"]))
                max_self_pen_mm = max(max_self_pen_mm, float(info["hand_self_penetration_mm"]))
                max_floor_pen_mm = max(max_floor_pen_mm, float(info["hand_floor_penetration_mm"]))
                max_finger_torque_nm = max(max_finger_torque_nm, float(info["max_finger_torque_nm"]))
                if bool(info.get("opposed_closure", False)):
                    opposed_closure_steps += 1
                lift_mm = 1000.0 * float(info["lift_m"])
                max_lift_mm = max(max_lift_mm, lift_mm)
                final_lift_mm = lift_mm
                if int(info["floor_object_contacts"]) == 0:
                    airborne_steps += 1
                    max_airborne_mm = max(max_airborne_mm, lift_mm)
                    airborne_opp_cos.append(float(info.get("opposition_cos", 0.0)))
                    airborne_pinch_forces.append(
                        min(
                            float(info.get("thumb_force_n", 0.0)),
                            float(info.get("other_finger_force_n", 0.0)),
                        )
                    )
                success = success or bool(info["success"])
            env.close()
            by_mode[mode] = {
                "R_o_sum": float(ro_sum),
                "R_f_sum": float(rf_sum),
                "R_geom_sum": float(rg_sum),
                "R_bin_sum": float(rb_sum),
                "R_succ_sum": float(rs_sum),
                "total": float(tot_sum),
            }
            if phys_summary is None:
                phys_summary = {
                    "airborne_steps": int(airborne_steps),
                    "max_airborne_lift_mm": float(max_airborne_mm),
                    "max_lift_mm": float(max_lift_mm),
                    "final_lift_mm": float(final_lift_mm),
                    "max_ho_pen_mm": float(max_ho_pen_mm),
                    "max_self_pen_mm": float(max_self_pen_mm),
                    "max_floor_pen_mm": float(max_floor_pen_mm),
                    "max_finger_torque_nm": float(max_finger_torque_nm),
                    "opposed_closure_steps": int(opposed_closure_steps),
                    "mean_opposition_cos": float(np.mean(airborne_opp_cos))
                    if airborne_opp_cos
                    else 0.0,
                    "mean_pinch_force_n": float(np.mean(airborne_pinch_forces))
                    if airborne_pinch_forces
                    else 0.0,
                    "mean_track_gate": float(gate_sum / rounds),
                    "success": bool(success),
                }
        return {"scenario": name, "physics": phys_summary, "by_mode": by_mode}

    descent_steps = 8 if pregrasp_mode == "contact-prior" else 7
    settle_end = 8 if pregrasp_mode == "contact-prior" else 14

    def act_untouched(env, step, target_f):
        return _world_dz_action(env, 0.01)

    def act_air_guitar_rf(env, step, target_f):
        if step <= 30:
            return np.zeros(env.model.nu, dtype=np.float32)
        if step <= 61:
            return _world_dz_action(env, 0.01)
        return np.zeros(env.model.nu, dtype=np.float32)

    def act_floor_pin(env, step, target_f):
        if step <= 8:
            return _world_dz_action(env, -0.01)
        if step <= 24:
            return _finger_close_action(env, target_f)
        action = _world_dz_action(env, -0.001)
        action[6:] = _finger_close_action(env, target_f)[6:]
        return action

    def act_real_lift_15cm(env, step, target_f):
        if step <= descent_steps:
            return _world_dz_action(env, -0.01)
        if step <= settle_end:
            return np.zeros(env.model.nu, dtype=np.float32)
        if step <= 30:
            return _finger_close_action(env, target_f)
        if step <= 46:
            action = _world_dz_action(env, 0.01)
            action[6:] = _finger_close_action(env, target_f)[6:]
            return action
        return _finger_close_action(env, target_f)

    def act_real_lift_30cm(env, step, target_f):
        if step <= descent_steps:
            return _world_dz_action(env, -0.01)
        if step <= settle_end:
            return np.zeros(env.model.nu, dtype=np.float32)
        if step <= 30:
            return _finger_close_action(env, target_f)
        if step <= 61:
            action = _world_dz_action(env, 0.01)
            action[6:] = _finger_close_action(env, target_f)[6:]
            return action
        return _finger_close_action(env, target_f)

    def act_adversarial_crush(env, step, target_f):
        if step <= descent_steps:
            return _world_dz_action(env, -0.01)
        action = np.zeros(env.model.nu, dtype=np.float32)
        if step >= 15:
            action[6:] = 1.0
        if 31 <= step <= 61:
            action[:3] = _world_dz_action(env, 0.01)[:3]
        return action

    scenarios = {
        "untouched": rollout_policy("untouched", act_untouched),
        "air_guitar_rf": rollout_policy("air_guitar_rf", act_air_guitar_rf),
        "floor_pin": rollout_policy("floor_pin", act_floor_pin),
        "real_lift_15cm": rollout_policy("real_lift_15cm", act_real_lift_15cm),
        "real_lift_30cm": rollout_policy("real_lift_30cm", act_real_lift_30cm),
        "adversarial_crush": rollout_policy("adversarial_crush", act_adversarial_crush),
    }

    for name, sc in scenarios.items():
        phys = sc["physics"]
        if phys["max_ho_pen_mm"] > 4.0:
            raise AssertionError(
                f"{name} exceeded hand-object penetration limit: {phys['max_ho_pen_mm']:.2f} mm > 4.0 mm"
            )
        if phys["max_self_pen_mm"] > 4.0:
            raise AssertionError(
                f"{name} exceeded hand-self penetration limit: {phys['max_self_pen_mm']:.2f} mm > 4.0 mm"
            )

    checks = {}
    for mode in ("paper-Rf", "exact-point", "soft-region"):
        u = scenarios["untouched"]["by_mode"][mode]["total"]
        a = scenarios["air_guitar_rf"]["by_mode"][mode]["total"]
        f = scenarios["floor_pin"]["by_mode"][mode]["total"]
        l15 = scenarios["real_lift_15cm"]["by_mode"][mode]["total"]
        l30 = scenarios["real_lift_30cm"]["by_mode"][mode]["total"]
        monotonic = bool(u < a < l15 < l30)
        pin_margin = float(l15 - f)
        checks[mode] = {
            "untouched": u,
            "air_guitar_rf": a,
            "floor_pin": f,
            "real_lift_15cm": l15,
            "real_lift_30cm": l30,
            "monotonic_pass": monotonic,
            "lift15_minus_floor_pin": pin_margin,
            "pin_margin_pass": bool(pin_margin > 100.0),
        }
        if not monotonic:
            raise AssertionError(
                f"{mode} failed strict monotonicity: "
                f"untouched={u:.2f}, air_guitar={a:.2f}, lift15={l15:.2f}, lift30={l30:.2f}"
            )
        if pin_margin <= 100.0:
            raise AssertionError(
                f"{mode} failed floor_pin margin: lift15({l15:.2f}) - floor_pin({f:.2f}) = {pin_margin:.2f} <= 100"
            )

    return {
        "hand": hand,
        "pregrasp_mode": pregrasp_mode,
        "rounds": int(rounds),
        "scenarios": scenarios,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--landscape-only", action="store_true")
    parser.add_argument("--hand", choices=["inspire", "allegro"], default="allegro")
    parser.add_argument("--pregrasp-mode", choices=PREGRASP_MODES, default="spider")
    args = parser.parse_args()
    if args.landscape_only:
        print(
            json.dumps(
                reward_landscape(hand=args.hand, pregrasp_mode=args.pregrasp_mode),
                indent=2,
            )
        )
        return
    output = output_dir()
    output.mkdir(parents=True, exist_ok=True)

    report = {
        "physics": {},
        "official_forward": {},
        "open_loop": {},
        "reward_landscape": reward_landscape(
            hand=args.hand, pregrasp_mode=args.pregrasp_mode
        ),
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