"""Train and evaluate a contact-prior PPO policy for the 024 bowl task."""

import argparse
import json
import os
import random
import sys
from functools import partial
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from sim.ppo_contact_env import PREGRASP_MODES, REWARD_MODES, BowlContactEnv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_env(hand, reward_mode, seed, randomize_reset=True, pregrasp_mode="spider"):
    return BowlContactEnv(
        hand=hand,
        reward_mode=reward_mode,
        seed=seed,
        randomize_reset=randomize_reset,
        pregrasp_mode=pregrasp_mode,
    )


class TrainingMetrics(BaseCallback):
    def __init__(self):
        super().__init__()
        self.history = []
        self.total_success = 0
        self.total_contact_steps = 0
        self.total_steps = 0

    def _on_step(self):
        infos = self.locals.get("infos", [])
        if infos:
            self.total_success += sum(
                int(bool(info.get("success_event", False))) for info in infos
            )
            self.total_contact_steps += sum(
                int(int(info.get("hand_object_contacts", 0)) > 0) for info in infos
            )
            self.total_steps += len(infos)
        return True

    def _on_rollout_end(self):
        episode_rewards = [
            float(episode["r"]) for episode in getattr(self.model, "ep_info_buffer", [])
        ]
        lifts = [
            float(info.get("lift_m", 0.0)) for info in self.locals.get("infos", [])
        ]
        self.history.append(
            {
                "timesteps": int(self.model.num_timesteps),
                "episode_reward_mean": float(np.mean(episode_rewards))
                if episode_rewards
                else None,
                "episodes_buffered": len(episode_rewards),
                "rollout_lift_mean_m": float(np.mean(lifts)) if lifts else None,
                "success_steps_total": int(self.total_success),
                "contact_steps_total": int(self.total_contact_steps),
                "steps_total": int(self.total_steps),
            }
        )

    def save(self, output_dir):
        (output_dir / "training_history.json").write_text(
            json.dumps(self.history, indent=2), encoding="utf-8"
        )


def wilson_ci_95(successes, total):
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = float(successes) / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (
        z
        * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
        / denom
    )
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def summarize_evaluation(results):
    total = len(results)
    successes = int(sum(item["success"] for item in results))
    ci_low, ci_high = wilson_ci_95(successes, total)
    max_lifts_mm = np.array([1000.0 * item["max_lift_m"] for item in results], dtype=float)
    final_lifts_mm = np.array([1000.0 * item["final_lift_m"] for item in results], dtype=float)
    airborne_steps = np.array([item["airborne_steps"] for item in results], dtype=float)
    max_airborne_mm = np.array([item["max_airborne_lift_mm"] for item in results], dtype=float)
    final_tilts = np.array([item["final_tilt_deg"] for item in results], dtype=float)
    max_tilts = np.array([item["max_tilt_deg"] for item in results], dtype=float)
    air_rot_errs = np.array(
        [item["mean_airborne_rot_error_deg"] for item in results], dtype=float
    )
    max_ho_pens = np.array([item["max_ho_penetration_mm"] for item in results], dtype=float)
    p95_ho_pens = np.array([item["p95_ho_penetration_mm"] for item in results], dtype=float)
    max_self_pens = np.array([item["max_self_penetration_mm"] for item in results], dtype=float)
    max_floor_pens = np.array([item["max_floor_penetration_mm"] for item in results], dtype=float)
    max_torques = np.array([item["max_finger_torque_nm"] for item in results], dtype=float)
    opposed_steps = np.array([item["opposed_closure_steps"] for item in results], dtype=float)
    mean_opp_cos = np.array([item["mean_opposition_cos"] for item in results], dtype=float)
    mean_pinch_forces = np.array([item["mean_pinch_force_n"] for item in results], dtype=float)
    dropped = int(sum(item["success_then_dropped"] for item in results))
    return {
        "episodes": total,
        "successes": successes,
        "success_rate": float(successes / total) if total else 0.0,
        "wilson_ci95_low": ci_low,
        "wilson_ci95_high": ci_high,
        "dropped_count": dropped,
        "drop_rate_among_successes": float(dropped / successes) if successes else None,
        "airborne_steps_mean": float(np.mean(airborne_steps)) if total else 0.0,
        "airborne_steps_median": float(np.median(airborne_steps)) if total else 0.0,
        "max_airborne_lift_mm_mean": float(np.mean(max_airborne_mm)) if total else 0.0,
        "max_airborne_lift_mm_median": float(np.median(max_airborne_mm)) if total else 0.0,
        "max_airborne_lift_mm_max": float(np.max(max_airborne_mm)) if total else 0.0,
        "final_tilt_deg_mean": float(np.mean(final_tilts)) if total else 0.0,
        "final_tilt_deg_median": float(np.median(final_tilts)) if total else 0.0,
        "final_tilt_deg_max": float(np.max(final_tilts)) if total else 0.0,
        "max_tilt_deg_mean": float(np.mean(max_tilts)) if total else 0.0,
        "max_tilt_deg_median": float(np.median(max_tilts)) if total else 0.0,
        "max_tilt_deg_max": float(np.max(max_tilts)) if total else 0.0,
        "mean_airborne_rot_error_deg_mean": float(np.mean(air_rot_errs)) if total else 0.0,
        "mean_airborne_rot_error_deg_median": float(np.median(air_rot_errs)) if total else 0.0,
        "mean_airborne_rot_error_deg_max": float(np.max(air_rot_errs)) if total else 0.0,
        "max_ho_penetration_mm_mean": float(np.mean(max_ho_pens)) if total else 0.0,
        "max_ho_penetration_mm_median": float(np.median(max_ho_pens)) if total else 0.0,
        "max_ho_penetration_mm_p95": float(np.percentile(max_ho_pens, 95)) if total else 0.0,
        "max_ho_penetration_mm_max": float(np.max(max_ho_pens)) if total else 0.0,
        "p95_ho_penetration_mm_median": float(np.median(p95_ho_pens)) if total else 0.0,
        "p95_ho_penetration_mm_max": float(np.max(p95_ho_pens)) if total else 0.0,
        "max_self_penetration_mm_max": float(np.max(max_self_pens)) if total else 0.0,
        "max_floor_penetration_mm_max": float(np.max(max_floor_pens)) if total else 0.0,
        "max_finger_torque_nm_median": float(np.median(max_torques)) if total else 0.0,
        "max_finger_torque_nm_max": float(np.max(max_torques)) if total else 0.0,
        "opposed_closure_steps_mean": float(np.mean(opposed_steps)) if total else 0.0,
        "opposed_closure_steps_median": float(np.median(opposed_steps)) if total else 0.0,
        "mean_opposition_cos_median": float(np.median(mean_opp_cos)) if total else 0.0,
        "mean_opposition_cos_min": float(np.min(mean_opp_cos)) if total else 0.0,
        "mean_pinch_force_n_median": float(np.median(mean_pinch_forces)) if total else 0.0,
        "max_lift_mm_mean": float(np.mean(max_lifts_mm)) if total else 0.0,
        "max_lift_mm_median": float(np.median(max_lifts_mm)) if total else 0.0,
        "max_lift_mm_min": float(np.min(max_lifts_mm)) if total else 0.0,
        "max_lift_mm_max": float(np.max(max_lifts_mm)) if total else 0.0,
        "final_lift_mm_mean": float(np.mean(final_lifts_mm)) if total else 0.0,
        "final_lift_mm_median": float(np.median(final_lifts_mm)) if total else 0.0,
        "final_lift_mm_min": float(np.min(final_lifts_mm)) if total else 0.0,
        "final_lift_mm_max": float(np.max(final_lifts_mm)) if total else 0.0,
        "mean_reward_object": float(np.mean([item["mean_reward_object"] for item in results])) if total else 0.0,
        "mean_reward_follow": float(np.mean([item["mean_reward_follow"] for item in results])) if total else 0.0,
        "mean_reward_contact_geometry": float(np.mean([item["mean_reward_contact_geometry"] for item in results])) if total else 0.0,
        "mean_reward_contact_binary": float(np.mean([item["mean_reward_contact_binary"] for item in results])) if total else 0.0,
        "mean_reward_success": float(np.mean([item["mean_reward_success"] for item in results])) if total else 0.0,
        "mean_reward_total": float(np.mean([item["mean_reward_total"] for item in results])) if total else 0.0,
        "mean_episode_reward": float(np.mean([item["episode_reward"] for item in results])) if total else 0.0,
    }


def select_video_episode_index(results):
    return max(
        range(len(results)),
        key=lambda index: (
            results[index]["success"],
            not results[index]["success_then_dropped"],
            results[index]["episode_reward"],
            results[index]["final_lift_m"],
        ),
    )


def evaluate(
    model,
    hand,
    reward_mode,
    eval_seeds,
    video_path=None,
    randomize_reset=True,
    pregrasp_mode="spider",
):
    env = BowlContactEnv(
        hand=hand,
        reward_mode=reward_mode,
        seed=eval_seeds[0],
        randomize_reset=randomize_reset,
        render_mode=None,
        pregrasp_mode=pregrasp_mode,
    )
    results = []
    for seed in eval_seeds:
        observation, _ = env.reset(seed=seed)
        max_lift = 0.0
        final_lift = 0.0
        airborne_steps = 0
        max_airborne_lift_mm = 0.0
        final_tilt_deg = 0.0
        max_tilt_deg = 0.0
        airborne_rot_errors = []
        ho_pens = []
        max_self_pen_mm = 0.0
        max_floor_pen_mm = 0.0
        max_finger_torque_nm = 0.0
        opposed_closure_steps = 0
        airborne_opp_cos = []
        airborne_pinch_forces = []
        contact_steps = 0
        control_steps = 0
        success = False
        success_event_step = None
        post_success_min_lift = None
        reward_object_sum = 0.0
        reward_follow_sum = 0.0
        reward_geometry_sum = 0.0
        reward_binary_sum = 0.0
        reward_success_sum = 0.0
        reward_total_sum = 0.0
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, step_reward, terminated, truncated, info = env.step(action)
            control_steps += 1
            lift = float(info["lift_m"])
            max_lift = max(max_lift, lift)
            final_lift = lift
            final_tilt_deg = float(info["object_tilt_deg"])
            max_tilt_deg = max(max_tilt_deg, final_tilt_deg)
            ho_pens.append(float(info["hand_object_penetration_mm"]))
            max_self_pen_mm = max(max_self_pen_mm, float(info["hand_self_penetration_mm"]))
            max_floor_pen_mm = max(max_floor_pen_mm, float(info["hand_floor_penetration_mm"]))
            max_finger_torque_nm = max(max_finger_torque_nm, float(info["max_finger_torque_nm"]))
            if bool(info.get("opposed_closure", False)):
                opposed_closure_steps += 1
            if int(info["floor_object_contacts"]) == 0:
                airborne_steps += 1
                max_airborne_lift_mm = max(max_airborne_lift_mm, 1000.0 * lift)
                airborne_rot_errors.append(float(info.get("rot_error_deg", 0.0)))
                airborne_opp_cos.append(float(info.get("opposition_cos", 0.0)))
                airborne_pinch_forces.append(
                    min(
                        float(info.get("thumb_force_n", 0.0)),
                        float(info.get("other_finger_force_n", 0.0)),
                    )
                )
            contact_steps += int(info["hand_object_contacts"] > 0)
            reward_object_sum += float(info["reward_object"])
            reward_follow_sum += float(info["reward_follow"])
            reward_geometry_sum += float(info["reward_contact_geometry"])
            reward_binary_sum += float(info["reward_contact_binary"])
            reward_success_sum += float(info["reward_success"])
            reward_total_sum += float(step_reward)
            if bool(info.get("success_event", False)) and not success:
                success_event_step = control_steps
            success = success or bool(info["success"])
            if success:
                post_success_min_lift = (
                    lift
                    if post_success_min_lift is None
                    else min(post_success_min_lift, lift)
                )
            if terminated or truncated:
                break
        denom = max(1, control_steps)
        results.append(
            {
                "seed": int(seed),
                "success": bool(success),
                "success_event_step": success_event_step,
                "max_lift_m": max_lift,
                "final_lift_m": final_lift,
                "airborne_steps": int(airborne_steps),
                "max_airborne_lift_mm": float(max_airborne_lift_mm),
                "final_tilt_deg": float(final_tilt_deg),
                "max_tilt_deg": float(max_tilt_deg),
                "mean_airborne_rot_error_deg": float(np.mean(airborne_rot_errors))
                if airborne_rot_errors
                else 0.0,
                "max_ho_penetration_mm": float(np.max(ho_pens)) if ho_pens else 0.0,
                "p95_ho_penetration_mm": float(np.percentile(ho_pens, 95)) if ho_pens else 0.0,
                "max_self_penetration_mm": float(max_self_pen_mm),
                "max_floor_penetration_mm": float(max_floor_pen_mm),
                "max_finger_torque_nm": float(max_finger_torque_nm),
                "opposed_closure_steps": int(opposed_closure_steps),
                "mean_opposition_cos": float(np.mean(airborne_opp_cos))
                if airborne_opp_cos
                else 0.0,
                "mean_pinch_force_n": float(np.mean(airborne_pinch_forces))
                if airborne_pinch_forces
                else 0.0,
                "success_then_dropped": bool(
                    success
                    and post_success_min_lift is not None
                    and post_success_min_lift < 0.10
                ),
                "post_success_min_lift_m": post_success_min_lift,
                "contact_steps": int(contact_steps),
                "control_steps": int(control_steps),
                "episode_reward": float(reward_total_sum),
                "mean_reward_object": float(reward_object_sum / denom),
                "mean_reward_follow": float(reward_follow_sum / denom),
                "mean_reward_contact_geometry": float(reward_geometry_sum / denom),
                "mean_reward_contact_binary": float(reward_binary_sum / denom),
                "mean_reward_success": float(reward_success_sum / denom),
                "mean_reward_total": float(reward_total_sum / denom),
                "frames": None,
                "video_selected": False,
            }
        )
    env.close()

    if video_path and results:
        best_index = select_video_episode_index(results)
        best_seed = int(results[best_index]["seed"])
        render_env = BowlContactEnv(
            hand=hand,
            reward_mode=reward_mode,
            seed=best_seed,
            randomize_reset=randomize_reset,
            render_mode="rgb_array",
            pregrasp_mode=pregrasp_mode,
        )
        try:
            observation, _ = render_env.reset(seed=best_seed)
            frames = [render_env.render()]
            replay_final_lift = 0.0
            while True:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = render_env.step(action)
                replay_final_lift = float(info["lift_m"])
                frames.append(render_env.render())
                if terminated or truncated:
                    break
            expected = render_env.max_control_steps + 1
            if len(frames) != expected:
                raise RuntimeError(
                    f"Expected {expected} video frames, got {len(frames)} for seed {best_seed}"
                )
            if abs(replay_final_lift - results[best_index]["final_lift_m"]) > 1e-5:
                raise RuntimeError(
                    f"Video replay mismatch for seed {best_seed}: "
                    f"{replay_final_lift:.6f} vs {results[best_index]['final_lift_m']:.6f}"
                )
            imageio.mimsave(
                video_path,
                frames,
                fps=30,
                codec="libx264",
                ffmpeg_params=["-pix_fmt", "yuv420p"],
            )
            results[best_index]["frames"] = int(len(frames))
            results[best_index]["video_selected"] = True
        finally:
            render_env.close()
    return results


def plot_history(history, output_path):
    if not history:
        return
    steps = [row["timesteps"] for row in history]
    rewards = [row["episode_reward_mean"] for row in history]
    lifts = [row["rollout_lift_mean_m"] for row in history]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    valid = [(x, y) for x, y in zip(steps, rewards) if y is not None]
    if valid:
        axes[0].plot(*zip(*valid), marker="o", ms=2)
    axes[0].set_ylabel("episode reward mean")
    axes[0].grid(alpha=0.3)
    valid = [(x, y) for x, y in zip(steps, lifts) if y is not None]
    if valid:
        axes[1].plot(*zip(*valid), marker="o", ms=2, color="tab:orange")
    axes[1].set_ylabel("rollout lift mean (m)")
    axes[1].set_xlabel("environment steps")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand", choices=["inspire", "allegro"], default="inspire")
    parser.add_argument("--reward-mode", choices=REWARD_MODES, required=True)
    parser.add_argument("--pregrasp-mode", choices=PREGRASP_MODES, default="spider")
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument(
        "--no-randomize-reset",
        "--fixed-reset",
        dest="no_randomize_reset",
        action="store_true",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    randomize_reset = not args.no_randomize_reset
    eval_episodes = (
        int(args.eval_episodes)
        if args.eval_episodes is not None
        else (20 if randomize_reset else 3)
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    output_dir = args.output_dir or (
        PROJECT_ROOT
        / "data"
        / "experiments"
        / "ppo_contact_smoke"
        / args.hand
        / args.reward_mode
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    factories = [
        partial(
            _make_env,
            args.hand,
            args.reward_mode,
            args.seed * 100 + rank,
            randomize_reset,
            args.pregrasp_mode,
        )
        for rank in range(args.n_envs)
    ]
    venv = VecMonitor(SubprocVecEnv(factories, start_method="spawn"))
    venv.seed(args.seed)
    logger = configure(str(output_dir / "log"), ["stdout", "csv", "tensorboard"])

    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=2e-4,
        n_steps=256,
        batch_size=256,
        n_epochs=8,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        target_kl=0.03,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [256, 256], "activation_fn": torch.nn.Tanh},
        seed=args.seed,
        device=args.device,
        verbose=0,
    )
    model.set_logger(logger)
    callback = TrainingMetrics()
    model.learn(total_timesteps=args.total_timesteps, callback=callback, progress_bar=False)
    n_updates = int(getattr(model, "_n_updates", 0))
    policy_std_vec = np.exp(model.policy.log_std.detach().cpu().numpy())
    final_policy_std = float(np.mean(policy_std_vec))
    model.save(output_dir / "policy")
    callback.save(output_dir)
    plot_history(callback.history, output_dir / "training_curve.png")
    venv.close()

    eval_seeds = [10000 + args.seed * 100 + index for index in range(eval_episodes)]
    video_path = None if args.no_video else output_dir / "policy_rollout.mp4"
    evaluation = evaluate(
        model,
        args.hand,
        args.reward_mode,
        eval_seeds,
        video_path,
        randomize_reset=randomize_reset,
        pregrasp_mode=args.pregrasp_mode,
    )
    aggregate = summarize_evaluation(evaluation)
    aggregate["n_updates"] = n_updates
    aggregate["final_policy_std"] = final_policy_std
    summary = {
        "hand": args.hand,
        "reward_mode": args.reward_mode,
        "pregrasp_mode": args.pregrasp_mode,
        "seed": args.seed,
        "randomize_reset": bool(randomize_reset),
        "total_timesteps": args.total_timesteps,
        "n_envs": args.n_envs,
        "device": args.device,
        "n_updates": n_updates,
        "final_policy_std": final_policy_std,
        "aggregate": aggregate,
        "evaluation": evaluation,
        "successes": aggregate["successes"],
        "episodes": aggregate["episodes"],
        "video": str(video_path) if video_path else None,
        "requirements": str(PROJECT_ROOT / "requirements-ppo.txt"),
    }
    (output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()