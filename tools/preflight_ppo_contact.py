"""Preflight gates for the MuJoCo contact-PPO experiment."""

import argparse
import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from sim.ppo_contact_env import REWARD_MODES, BowlContactEnv


def _make_env(hand, reward_mode, seed):
    return BowlContactEnv(
        hand=hand,
        reward_mode=reward_mode,
        seed=seed,
        randomize_reset=True,
    )


def _stability_gate(hand):
    env = BowlContactEnv(hand, "soft-region", seed=0, randomize_reset=False)
    env.reset(seed=0)
    origin = env.data.xpos[env.object_body_id].copy()
    hand_contacts = 0
    with mujoco.viewer.launch_passive(
        env.model, env.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        for step in range(env.max_control_steps):
            _, _, terminated, truncated, info = env.step(
                np.zeros(env.action_space.shape, dtype=np.float32)
            )
            hand_contacts += int(info["hand_object_contacts"])
            if step % 10 == 0:
                viewer.sync()
                time.sleep(0.01)
            if terminated or truncated:
                break
        viewer.sync()
    drift = float(np.linalg.norm(env.data.xpos[env.object_body_id] - origin))
    result = {
        "hand": hand,
        "duration_s": env.max_sim_steps * env.sim_dt,
        "object_drift_mm": 1000.0 * drift,
        "hand_object_contacts": hand_contacts,
        "pass": drift < 0.01 and hand_contacts == 0,
    }
    env.close()
    return result


def _reset_geometry_gate(hand, seeds):
    env = BowlContactEnv(hand, "paper-Rf", seed=0, randomize_reset=False)
    env.reset(seed=0)
    pos0, rot0 = env._current_object_pose()
    pads_canon, _ = env._pad_local(pos0, rot0)

    env.randomize_reset = True
    rows = []
    for seed in range(seeds):
        _, info = env.reset(seed=seed)
        pos, rot = env._current_object_pose()
        pads, _ = env._pad_local(pos, rot)
        pad_err_mm = float(np.max(np.linalg.norm(pads - pads_canon, axis=1)) * 1000.0)
        rf_t0 = float(env._robot_follow_reward())
        rows.append(
            {
                "seed": seed,
                "hand_object_contacts": int(info["hand_object_contacts"]),
                "floor_object_contacts": int(info["floor_object_contacts"]),
                "soft_contact_reward": float(info["soft_contact_reward"]),
                "object_offset_m": float(
                    np.linalg.norm(
                        env.data.xpos[env.object_body_id]
                        - env._rest_object_position
                    )
                ),
                "yaw_rad": float(env._episode_yaw),
                "pad_equivariance_err_mm": pad_err_mm,
                "robot_follow_reward_t0": rf_t0,
            }
        )
    max_pad_err_mm = max(row["pad_equivariance_err_mm"] for row in rows)
    rf_values = [row["robot_follow_reward_t0"] for row in rows]
    rf_spread = float(max(rf_values) - min(rf_values))
    passed = (
        all(
            row["hand_object_contacts"] == 0
            and row["floor_object_contacts"] > 0
            and row["soft_contact_reward"] > 1e-4
            and row["object_offset_m"] <= 0.071
            and abs(row["yaw_rad"]) <= np.pi / 6.0 + 1e-6
            for row in rows
        )
        and max_pad_err_mm < 0.1
        and rf_spread < 1e-5
    )
    summary = {
        "hand": hand,
        "seeds": seeds,
        "min_soft_reward": min(row["soft_contact_reward"] for row in rows),
        "max_object_offset_m": max(row["object_offset_m"] for row in rows),
        "max_abs_yaw_rad": max(abs(row["yaw_rad"]) for row in rows),
        "max_pad_equivariance_err_mm": max_pad_err_mm,
        "pad_equivariance_threshold_mm": 0.1,
        "rf_t0_min": min(rf_values),
        "rf_t0_max": max(rf_values),
        "rf_t0_spread": rf_spread,
        "rf_spread_threshold": 1e-5,
        "failures": [
            row
            for row in rows
            if row["hand_object_contacts"] != 0
            or row["pad_equivariance_err_mm"] >= 0.1
        ],
        "pass": passed,
    }
    env.close()
    return summary


def _reward_timing_gate(hand):
    env = BowlContactEnv(hand, "soft-region", seed=0, randomize_reset=False)
    env.reset(seed=0)
    for _ in range(2000):
        env._contact_reward()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(2000):
            env._contact_reward()
        samples.append((time.perf_counter() - start) / 2000.0 * 1e6)
    env.close()
    median = float(np.median(samples))
    return {
        "hand": hand,
        "samples_us": samples,
        "median_us": median,
        "threshold_us": 50.0,
        "pass": median < 50.0,
    }


def _throughput_gate(hand, n_envs, steps):
    factories = [
        partial(_make_env, hand, "soft-region", 1000 + rank)
        for rank in range(n_envs)
    ]
    venv = SubprocVecEnv(factories, start_method="spawn")
    try:
        venv.seed(2000)
        observations = venv.reset()
        action = np.zeros(
            (n_envs, venv.action_space.shape[0]), dtype=np.float32
        )
        venv.step_async(action)
        venv.step_wait()
        start = time.perf_counter()
        for _ in range(steps):
            venv.step_async(action)
            venv.step_wait()
        elapsed = time.perf_counter() - start
    finally:
        venv.close()
    steps_per_second = n_envs * steps / elapsed
    return {
        "hand": hand,
        "n_envs": n_envs,
        "steps": steps,
        "elapsed_s": elapsed,
        "sps": steps_per_second,
        "threshold_sps": 2000.0,
        "pass": steps_per_second >= 2000.0,
    }


def run_unit_tests():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "tools.test_ppo_contact_rewards",
            "tools.test_ppo_contact_env",
        ],
        capture_output=True,
        text=True,
    )
    return {
        "returncode": result.returncode,
        "pass": result.returncode == 0,
        "stdout_tail": result.stdout.strip().splitlines()[-8:],
        "stderr_tail": result.stderr.strip().splitlines()[-8:],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands", nargs="+", default=["inspire", "allegro"])
    parser.add_argument("--reset-seeds", type=int, default=20)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--throughput-steps", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("docs/logs/ppo_contact_preflight.json"))
    args = parser.parse_args()

    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "gates": {}}
    report["gates"]["reward_unit_tests"] = run_unit_tests()
    report["gates"]["static_stability"] = [_stability_gate(hand) for hand in args.hands]
    report["gates"]["reset_geometry"] = [
        _reset_geometry_gate(hand, args.reset_seeds) for hand in args.hands
    ]
    report["gates"]["reward_timing"] = [
        _reward_timing_gate(hand) for hand in args.hands
    ]
    report["gates"]["vector_throughput"] = [
        _throughput_gate(hand, args.n_envs, args.throughput_steps)
        for hand in args.hands
    ]
    report["pass"] = (
        report["gates"]["reward_unit_tests"]["pass"]
        and all(item["pass"] for item in report["gates"]["static_stability"])
        and all(item["pass"] for item in report["gates"]["reset_geometry"])
        and all(item["pass"] for item in report["gates"]["reward_timing"])
        and all(item["pass"] for item in report["gates"]["vector_throughput"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()