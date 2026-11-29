"""Replay released SPIDER states and controls without replacing the object trajectory."""

import argparse
import json
import math
import os
import time
import subprocess
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw


def load_published_trajectory(path, *, nq, nv, nu):
    """Validate the released (chunks, steps, ...) arrays before flattening time."""
    required = {"qpos": nq, "qvel": nv, "ctrl": nu, "time": 1}
    with np.load(path, allow_pickle=False) as data:
        missing = required.keys() - data.files
        if missing:
            raise ValueError(f"Missing recorded fields: {sorted(missing)}")
        arrays = {key: np.asarray(data[key], dtype=np.float64) for key in required}
    arrays["time"] = np.asarray(arrays["time"], dtype=np.float64)
    for key, width in required.items():
        array = arrays[key]
        if key == "time":
            valid_shape = array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 1)
        else:
            valid_shape = array.ndim == 3 and array.shape[2] == width
        if not valid_shape:
            raise ValueError(f"{key}: unexpected recorded shape {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{key}: contains non-finite values")
    chunks = arrays["qpos"].shape[:2]
    if any(array.shape[:2] != chunks for array in arrays.values()):
        raise ValueError("Recorded fields do not share one chunk/time grid")
    result = {"time": arrays["time"].reshape(-1)}
    for key in ("qpos", "qvel", "ctrl"):
        result[key] = arrays[key].reshape(-1, required[key])
    intervals = np.diff(result["time"])
    if len(intervals) < 2 or not np.allclose(intervals, intervals[0], atol=1e-8, rtol=0):
        raise ValueError("Recorded time must be continuous with constant intervals (expected 0.01 s here)")
    if intervals[0] <= 0:
        raise ValueError("Recorded time must be strictly increasing")
    return result


def quaternion_error_degrees(actual, reference):
    actual = actual / np.linalg.norm(actual)
    reference = reference / np.linalg.norm(reference)
    return math.degrees(2 * math.acos(min(1.0, abs(float(actual @ reference)))))


def replay(args):
    scene = Path(args.scene).resolve()
    record = scene.parent / "0" / "trajectory_mjwp.npz"
    model = mujoco.MjModel.from_xml_path(str(scene))
    trajectory = load_published_trajectory(record, nq=model.nq, nv=model.nv, nu=model.nu)
    count = len(trajectory["time"])
    step_seconds = float(np.median(np.diff(trajectory["time"])))
    data = mujoco.MjData(model)
    control_data = mujoco.MjData(model)
    for target in (data, control_data):
        target.qpos[:] = trajectory["qpos"][0]
        target.qvel[:] = trajectory["qvel"][0]
        target.ctrl[:] = trajectory["ctrl"][0]
        mujoco.mj_forward(model, target)
    control_position_errors_mm = []
    control_rotation_errors_deg = []
    object_address = int(model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_object_joint")
    ])
    object_qpos = trajectory["qpos"][:, object_address:object_address + 7]
    object_position_0 = object_qpos[0, :3].copy()
    lift_reference_mm = 1000 * float(np.max(object_qpos[:, 2]) - object_position_0[2])
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = args.width
    model.vis.global_.offheight = args.height
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    frames = []
    start = time.monotonic()
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_object")
        viewer.cam.distance = 0.55
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -20
        viewer.sync()
        print(f"WINDOW_OPENED model={mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 0) or model.names} pid={os.getpid()}", flush=True)
        time.sleep(args.window_settle_seconds)
        for index in range(count):
            data.qpos[:] = trajectory["qpos"][index]
            data.qvel[:] = trajectory["qvel"][index]
            data.ctrl[:] = trajectory["ctrl"][index]
            data.time = trajectory["time"][index]
            mujoco.mj_forward(model, data)
            control_data.ctrl[:] = trajectory["ctrl"][index]
            mujoco.mj_step(model, control_data)
            actual_object = control_data.qpos[object_address:object_address + 7]
            reference_object = trajectory["qpos"][index, object_address:object_address + 7]
            control_position_errors_mm.append(1000 * float(np.linalg.norm(actual_object[:3] - reference_object[:3])))
            control_rotation_errors_deg.append(quaternion_error_degrees(actual_object[3:], reference_object[3:]))
            viewer.sync()
            if index % args.frame_stride == 0:
                renderer.update_scene(data, camera="front")
                image = Image.fromarray(renderer.render())
                ImageDraw.Draw(image).text((12, 12), f"Official recorded state | {args.hand} | t={data.time:.2f}s", fill=(20, 20, 20))
                frames.append(np.asarray(image))
            time.sleep(step_seconds)
        viewer.sync()
        print(f"WINDOW_REPLAY_FINISHED pid={os.getpid()}", flush=True)
        time.sleep(args.hold_seconds)
    renderer.close()
    video = output / f"spider_{args.hand}_official_recorded_state_replay.mp4"
    fps = round(1 / (step_seconds * args.frame_stride))
    process = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
         "-pixel_format", "rgb24", "-video_size", f"{args.width}x{args.height}",
         "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-y", str(video)],
        stdin=subprocess.PIPE,
    )
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"FFmpeg failed to encode {video}")
    errors = np.asarray(control_position_errors_mm)
    rotations = np.asarray(control_rotation_errors_deg)
    summary = {
        "hand": args.hand,
        "scene": str(scene),
        "source_record": str(record),
        "evidence_type": "released_recorded_states_plus_separate_saved_control_rollout",
        "recorded_state_replay": {"steps": count, "duration_seconds": float(trajectory["time"][-1] - step_seconds), "object_lift_from_first_to_max_mm": lift_reference_mm},
        "saved_control_rollout": {
            "steps": count,
            "object_position_error_mm_median": float(np.median(errors)),
            "object_position_error_mm_max": float(errors.max()),
            "object_rotation_error_deg_median": float(np.median(rotations)),
            "object_rotation_error_deg_max": float(rotations.max()),
            "note": "Naive continuous controls from each chunk initial state; not the official MPC full-snapshot replay protocol, not a task-success claim."
        },
        "video": str(video),
        "video_frames": len(frames),
        "wall_seconds": time.monotonic() - start,
    }
    metrics = output / f"spider_{args.hand}_official_replay_metrics.json"
    metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--hand", choices=["inspire", "allegro"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/videos"))
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--window-settle-seconds", type=float, default=2.0)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    replay(parser.parse_args())
