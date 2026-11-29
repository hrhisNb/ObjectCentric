"""Kinematic contact feasibility with fixed pad sites and real object surface regions."""

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import mink
from mink.limits.collision_avoidance_limit import compute_contact_normal_jacobian
import mujoco
import mujoco.viewer
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from sim.pad_contact import (
    PAD_COLORS,
    add_scene_arrow,
    add_scene_sphere,
    build_pad_model,
    pad_world,
)
from sim.contact_geometry import SurfaceRegion, object_pose


FINGERS = ("thumb", "index", "middle")
TARGET_COLOR = (0.0, 0.85, 0.2, 1.0)
REGION_COLOR = (0.95, 0.58, 0.08, 1.0)
OBJECT_NORMAL_COLOR = (0.9, 0.1, 0.1, 1.0)
PAD_ARROW_LENGTH = 0.010
NORMAL_ARROW_LENGTH = 0.008


class PadNormalTask(mink.Task):
    """Align a pad's surface normal using two tangent coordinates only."""

    def __init__(self, model, site_name, cost):
        super().__init__(cost=np.full(2, float(cost)), lm_damping=1.0)
        self.model = model
        self.site_name = site_name
        self.site_id = model.site(site_name).id
        self.body_id = int(model.site_bodyid[self.site_id])
        self.target = np.array([0.0, 0.0, 1.0])
        self.u = np.array([1.0, 0.0, 0.0])
        self.v = np.array([0.0, 1.0, 0.0])

    def update_target(self, target):
        target = np.asarray(target, dtype=float)
        norm = np.linalg.norm(target)
        if norm < 1e-9:
            raise ValueError("Target normal must be non-zero")
        self.target = target / norm
        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(helper, self.target))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        self.u = np.cross(self.target, helper)
        self.u /= np.linalg.norm(self.u)
        self.v = np.cross(self.target, self.u)

    def _current_normal(self, configuration):
        return configuration.data.site_xmat[self.site_id].reshape(3, 3)[:, 2]

    def _coordinates(self, configuration):
        current = self._current_normal(configuration)
        x = float(np.dot(current, self.target))
        y = float(np.dot(current, self.v))
        z = float(np.dot(current, self.u))
        return current, x, y, z

    def compute_error(self, configuration):
        _, x, y, z = self._coordinates(configuration)
        return np.array([np.arctan2(y, x), np.arctan2(z, x)])

    def compute_jacobian(self, configuration):
        current, x, y, z = self._coordinates(configuration)
        jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(
            self.model,
            configuration.data,
            None,
            jacobian,
            self.body_id,
        )
        ab = np.cross(current, self.target)
        av = np.cross(current, self.v)
        au = np.cross(current, self.u)
        alpha_norm = max(x * x + y * y, 1e-12)
        beta_norm = max(x * x + z * z, 1e-12)
        row_alpha = (x * av - y * ab) / alpha_norm
        row_beta = (x * au - z * ab) / beta_norm
        return np.stack([row_alpha, row_beta]) @ jacobian


@dataclass
class RegionTarget:
    surface_point: np.ndarray
    pad_point: np.ndarray
    normal: np.ndarray
    center_distance: float


def project_to_region(region, pad_local, mode, clearance):
    pad_local = np.asarray(pad_local, dtype=float)
    center_distance = float(np.linalg.norm(pad_local - region.center_local))
    if mode == "exact-point":
        surface_point = region.center_local.copy()
        normal = region.normal_local.copy()
    elif mode == "soft-region":
        closest, _, face = trimesh.proximity.closest_point(region.patch, pad_local[None, :])
        surface_point = np.asarray(closest[0], dtype=float)
        face_index = int(face[0])
        normal = np.array(region.mesh.face_normals[region.faces[face_index]], dtype=float, copy=True)
        normal /= np.linalg.norm(normal)
    else:
        raise ValueError(f"Unknown contact mode: {mode}")
    # Keep the projected face normal on the same side as the region's fixed
    # contact normal. The face normal itself is the true local mesh normal.
    if np.dot(normal, region.normal_local) < 0:
        normal = -normal
    pad_point = surface_point + float(clearance) * normal
    return RegionTarget(
        surface_point=surface_point,
        pad_point=pad_point,
        normal=normal,
        center_distance=center_distance,
    )


def collision_pair_records(model, hand_geoms, object_geoms):
    records = []
    for index in range(model.npair):
        geom1 = int(model.pair_geom1[index])
        geom2 = int(model.pair_geom2[index])
        name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1) or ""
        name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2) or ""
        if name1 in hand_geoms and name2 in object_geoms:
            records.append((geom1, geom2, name1, name2))
        elif name2 in hand_geoms and name1 in object_geoms:
            records.append((geom2, geom1, name2, name1))
    return records


def partition_collision_pairs(pairs, target_names):
    target_pairs = [pair for pair in pairs if pair[2] in target_names]
    other_pairs = [pair for pair in pairs if pair[2] not in target_names]
    return target_pairs, other_pairs


class CollisionStepLimit:
    """QP collision limit with the object free joint locked out.

    The inequality is built in terms of displacement:

        G dq <= gain * (distance - margin)

    The six object free-joint columns are zeroed: the bowl must not be moved by
    the IK solver to satisfy a collision constraint. The solver also zeroes the
    object velocity before integration.
    """

    def __init__(self, model, pairs, margin, detection_distance, gain=0.85):
        self.model = model
        self.geom_pairs = [(g1, g2) for g1, g2, _, _ in pairs]
        if not self.geom_pairs:
            raise ValueError("No collision pairs for limit")
        self.margin = float(margin)
        self.detection_distance = float(detection_distance)
        self.gain = float(gain)
        object_dof = int(model.jnt_dofadr[model.joint("right_object_joint").id])
        self.object_dofs = slice(object_dof, object_dof + 6)
        self._fromto = np.empty(6)
        self._normal = np.empty(3)
        self._jac1 = np.empty((3, model.nv))
        self._jac2 = np.empty((3, model.nv))
        self._last_normal = np.zeros((len(self.geom_pairs), 3))

    def compute_qp_inequalities(self, configuration, dt):
        del dt
        data = configuration.data
        n_pairs = len(self.geom_pairs)
        G = np.zeros((n_pairs, self.model.nv))
        h = np.full(n_pairs, np.inf)
        for index, (geom1, geom2) in enumerate(self.geom_pairs):
            distance = mujoco.mj_geomDistance(
                self.model,
                data,
                geom1,
                geom2,
                self.detection_distance,
                self._fromto,
            )
            if distance > self.detection_distance - 1e-12:
                continue
            row = compute_contact_normal_jacobian(
                self.model,
                data,
                geom1,
                geom2,
                self._fromto,
                self._normal,
                self._jac1,
                self._jac2,
            )
            # At exact tangency mj_geomDistance can return a tangential
            # witness direction. Keep the last separated outward normal so
            # the QP cannot reinterpret the boundary as free space.
            if distance > 0.0:
                self._last_normal[index] = self._normal
            else:
                if np.linalg.norm(self._last_normal[index]) < 0.5:
                    if distance < 0.0:
                        outward = -self._normal
                    else:
                        outward = data.geom_xpos[geom1] - data.geom_xpos[geom2]
                    norm = np.linalg.norm(outward)
                    self._last_normal[index] = outward / norm
                row = self._last_normal[index] @ self._jac2
            G[index] = -row
            h[index] = max(-0.005, self.gain * (distance - self.margin))
        G[:, self.object_dofs] = 0.0
        return mink.Constraint(G, h)


def collision_limit_from_pairs(model, pairs, margin, detection_distance=0.03):
    if not pairs:
        raise ValueError("No collision pairs for limit")
    return CollisionStepLimit(model, pairs, margin, detection_distance)


def pair_clearances(model, data, pairs):
    values = np.empty(len(pairs), dtype=float)
    fromto = np.empty(6)
    for index, (geom1, geom2, _, _) in enumerate(pairs):
        values[index] = mujoco.mj_geomDistance(model, data, geom1, geom2, 0.2, fromto)
    return values


def penetration_mm(model, data, pairs):
    if not data.qpos.size or not pairs:
        return 0.0
    return 1000.0 * max(0.0, -float(pair_clearances(model, data, pairs).min()))


def mesh_surface_gap_mm(mesh, point_local):
    closest, distance, face = trimesh.proximity.closest_point(mesh, np.asarray(point_local)[None, :])
    normal = np.array(mesh.face_normals[int(face[0])], dtype=float, copy=True)
    normal /= np.linalg.norm(normal)
    if np.dot(normal, closest[0] - np.asarray(mesh.vertices).mean(axis=0)) < 0:
        normal = -normal
    gap = 1000.0 * float(distance[0])
    return gap, gap


def stats_mm(values):
    values = np.asarray(values, dtype=float)
    return {
        "count": int(values.size),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def stats_deg(values):
    values = np.asarray(values, dtype=float)
    return {
        "count": int(values.size),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
    }


def load_official_baseline(directory):
    result = {}
    directory = Path(directory)
    for hand in ("inspire", "allegro"):
        path = directory / f"{hand}_trajectory_mjwp_penetration.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        values = [frame["penetration_mm"] for frame in data["frames"]]
        result[hand] = stats_mm(values)
        result[hand]["source"] = str(path)
        result[hand]["definition"] = data.get("metric", "")
    return result


def _scene_overlays(renderer, regions, region_targets, pad_worlds, pad_normals, object_rotation, object_translation):
    for finger, region, target, (pad_point, pad_normal) in zip(
        FINGERS, regions, region_targets, zip(pad_worlds, pad_normals)
    ):
        rgba = PAD_COLORS[finger]
        add_scene_arrow(renderer.scene, pad_point, pad_normal, rgba, PAD_ARROW_LENGTH)
        target_surface_world = object_rotation @ target.surface_point + object_translation
        object_normal_world = object_rotation @ target.normal
        add_scene_sphere(renderer.scene, target_surface_world, 0.0028, TARGET_COLOR)
        add_scene_arrow(
            renderer.scene,
            target_surface_world,
            object_normal_world,
            OBJECT_NORMAL_COLOR,
            NORMAL_ARROW_LENGTH,
        )
        if target.center_distance >= 0:
            for point in region.points_local:
                world = object_rotation @ point + object_translation
                add_scene_sphere(renderer.scene, world, 0.0012, REGION_COLOR)


def solve(args):
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    built = build_pad_model(args.scene, args.hand)
    model = built.model
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name.startswith("collision_hand_") or (
            name.startswith("right_object_") and name != "right_object_visual"
        ):
            model.geom_contype[geom_id] = 1
            model.geom_conaffinity[geom_id] = 1

    object_address = int(model.jnt_qposadr[model.joint("right_object_joint").id])
    object_dof_address = int(model.jnt_dofadr[model.joint("right_object_joint").id])
    object_dofs = slice(object_dof_address, object_dof_address + 6)
    baseline = np.load(args.baseline_trajectory)
    reference = baseline["qpos"]
    if reference.ndim == 3:
        reference = reference.reshape(-1, model.nq)
    if reference.shape[1] != model.nq:
        raise ValueError("Baseline trajectory and robot scene dimensions differ")
    mesh = trimesh.load(args.object_mesh, process=False)
    mesh = mesh.to_mesh() if isinstance(mesh, trimesh.Scene) else mesh

    regions = []
    with np.load(args.contact_labels) as labels:
        object_pose_camera = np.asarray(labels["object_pose_cam"][args.label_frame], dtype=float)
        for finger in range(3):
            points = labels["stable_points_by_finger"][args.label_frame, finger]
            points = np.asarray(points, dtype=float)
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                raise ValueError(f"No validated contact points for finger {finger}")
            normal_hint = None
            hand_indices = labels["stable_hand_idx_by_finger"][args.label_frame, finger]
            hand_indices = hand_indices[hand_indices >= 0]
            if len(hand_indices):
                hand_normals = np.asarray(labels["hand_normals_cam"][args.label_frame, hand_indices], dtype=float)
                normal_hint = -(hand_normals @ object_pose_camera[:3, :3])
                normal_hint = normal_hint.mean(axis=0)
                normal_hint /= np.linalg.norm(normal_hint)
            regions.append(
                SurfaceRegion.from_points(
                    mesh,
                    points,
                    args.region_radius,
                    normal_hint=normal_hint,
                )
            )

    configuration = mink.Configuration(model, q=reference[args.start_frame])
    data = configuration.data
    posture = mink.PostureTask(model, cost=args.posture_cost)
    posture.set_target(configuration.q)
    palm_approach = mink.FrameTask(
        "right_palm",
        "site",
        position_cost=args.approach_cost,
        orientation_cost=0.0,
        lm_damping=1.0,
    )

    pads = built.contacts
    position_tasks = [
        mink.FrameTask(pad.site_name, "site", position_cost=args.contact_cost, orientation_cost=0.0, lm_damping=1.0)
        for pad in pads
    ]
    normal_tasks = [PadNormalTask(model, pad.site_name, cost=args.normal_cost) for pad in pads]

    hand_geoms = [
        name
        for i in range(model.ngeom)
        if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i))
        and name.startswith("collision_hand_")
    ]
    object_geoms = [
        name
        for i in range(model.ngeom)
        if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i))
        and name.startswith("right_object_")
        and name != "right_object_visual"
    ]
    pairs = collision_pair_records(model, hand_geoms, object_geoms)
    target_names = {f"collision_hand_right_{finger}_0" for finger in FINGERS}
    target_pairs, other_pairs = partition_collision_pairs(pairs, target_names)
    target_indices = [i for i, pair in enumerate(pairs) if pair[2] in target_names]
    other_indices = [i for i, pair in enumerate(pairs) if pair[2] not in target_names]
    # Target fingertip collision pairs are intentionally exempt from the QP.
    # Their contact distance is controlled by the visual p_pad targets instead.
    if args.ignore_collision:
        print("COLLISION_LIMITS_DISABLED diagnostic_only", flush=True)
    print(
        f"COLLISION_PAIRS total={len(pairs)} target_exempt={len(target_pairs)} other_limited={len(other_pairs)} "
        f"other_margin={args.collision_margin_other}",
        flush=True,
    )
    print(f"PAD_SITES {[pad.site_name for pad in pads]} reference={args.reference}", flush=True)

    records = []
    images = []
    trajectory = []
    renderer = None
    started = time.monotonic()
    official_baseline = load_official_baseline(args.official_baseline_dir)
    try:
        viewer_context = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        viewer = viewer_context.__enter__()
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("right_object").id
        viewer.cam.distance = 0.48
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -20
        print(f"WINDOW_OPENED hand={args.hand} reference={args.reference}", flush=True)
        time.sleep(0.5)
        renderer = mujoco.Renderer(model, height=args.height, width=args.width)
        for index in range(args.start_frame, min(args.end_frame, len(reference))):
            qref = reference[index]
            data.qpos[object_address:object_address + 7] = qref[object_address:object_address + 7]
            mujoco.mj_forward(model, data)
            # A fresh limit per frame prevents last-separated normals from
            # leaking across the recorded trajectory's object poses.
            limits = []
            if not args.ignore_collision and other_pairs:
                limits.append(
                    collision_limit_from_pairs(
                        model,
                        other_pairs,
                        args.collision_margin_other,
                        args.collision_detection,
                    )
                )
            object_rotation, object_translation = object_pose(qref[object_address:object_address + 7])
            final_targets = []
            for iteration in range(args.iterations):
                desired_pad_worlds = []
                for pad, position_task, normal_task, region in zip(
                    pads, position_tasks, normal_tasks, regions
                ):
                    pad_world_point, _ = pad_world(data, pad)
                    pad_local = object_rotation.T @ (pad_world_point - object_translation)
                    target = project_to_region(region, pad_local, args.reference, args.target_clearance)
                    target_world = object_rotation @ target.pad_point + object_translation
                    if np.linalg.norm(pad_world_point - target_world) > args.approach_distance:
                        approach_local = target.surface_point + args.approach_distance * target.normal
                        target_world = object_rotation @ approach_local + object_translation
                    position_task.set_target(mink.SE3.from_translation(target_world))
                    normal_task.update_target(-(object_rotation @ target.normal))
                    desired_pad_worlds.append(target_world)
                    final_targets.append(target)
                current_pad_worlds = [pad_world(data, pad)[0] for pad in pads]
                palm_target = data.site("right_palm").xpos + (
                    np.mean(desired_pad_worlds, axis=0) - np.mean(current_pad_worlds, axis=0)
                )
                palm_approach.set_target(mink.SE3.from_translation(palm_target))
                velocity = mink.solve_ik(
                    configuration,
                    [posture, palm_approach, *position_tasks, *normal_tasks],
                    args.dt,
                    "daqp",
                    damping=1e-5,
                    limits=limits,
                )
                # The object is kinematically replayed. Its free joint must not
                # absorb collision avoidance motion inside the QP.
                velocity[object_dofs] = 0.0
                if args.debug and iteration == 0:
                    print(
                        f"LIMITS_ACTIVE count={len(limits)} pairs={[len(limit.geom_pairs) for limit in limits]} "
                        f"VELOCITY norm={np.linalg.norm(velocity):.6f} "
                        f"position_errors={[round(float(np.linalg.norm(t.compute_error(configuration))), 6) for t in position_tasks]} "
                        f"normal_errors={[round(float(np.linalg.norm(t.compute_error(configuration))), 6) for t in normal_tasks]}",
                        flush=True,
                    )
                if args.debug and iteration % 20 == 0:
                    current = pair_clearances(model, data, pairs)
                    violation = -np.inf
                    for limit in limits:
                        constraint = limit.compute_qp_inequalities(configuration, args.dt)
                        finite = np.isfinite(constraint.h)
                        if finite.any():
                            violation = max(
                                violation,
                                float(np.max(constraint.G[finite] @ (velocity * args.dt) - constraint.h[finite])),
                            )
                    print(
                        f"LIMIT_CHECK iteration={iteration} "
                        f"target_min={current[target_indices].min():.6f} "
                        f"other_min={current[other_indices].min():.6f} "
                        f"max_violation={violation:.6f}",
                        flush=True,
                    )
                configuration.integrate_inplace(velocity, args.dt)
                configuration.data.qpos[object_address:object_address + 7] = qref[object_address:object_address + 7]
                mujoco.mj_forward(model, data)

            clearances = pair_clearances(model, data, pairs)
            target_penetration = 1000.0 * max(
                0.0, -float(clearances[target_indices].min())
            ) if target_indices else 0.0
            other_penetration = 1000.0 * max(
                0.0, -float(clearances[other_indices].min())
            ) if other_indices else 0.0
            record = {
                "frame": index,
                "pad_target_error_mm": {},
                "pad_center_distance_mm": {},
                "normal_angle_deg": {},
                "pad_surface_gap_mm": {},
                "target_penetration_mm": float(target_penetration),
                "non_target_penetration_mm": float(other_penetration),
                "object_penetration_mm": float(max(target_penetration, other_penetration)),
            }
            pad_worlds = []
            pad_normals = []
            for finger, pad, position_task, normal_task, region in zip(
                FINGERS, pads, position_tasks, normal_tasks, regions
            ):
                pad_point, pad_normal = pad_world(data, pad)
                pad_local = object_rotation.T @ (pad_point - object_translation)
                target = project_to_region(region, pad_local, args.reference, args.target_clearance)
                target_world = object_rotation @ target.pad_point + object_translation
                object_normal_world = object_rotation @ target.normal
                cosine = float(np.clip(np.dot(pad_normal, -object_normal_world), -1.0, 1.0))
                gap_mm, closest_distance_mm = mesh_surface_gap_mm(mesh, pad_local)
                record["pad_target_error_mm"][finger] = float(1000.0 * np.linalg.norm(pad_point - target_world))
                record["pad_center_distance_mm"][finger] = float(1000.0 * target.center_distance)
                record["normal_angle_deg"][finger] = float(np.degrees(np.arccos(cosine)))
                record["pad_surface_gap_mm"][finger] = float(gap_mm)
                record.setdefault("pad_surface_closest_distance_mm", {})[finger] = float(closest_distance_mm)
                pad_worlds.append(pad_point)
                pad_normals.append(pad_normal)
                final_targets.append(target)

            records.append(record)
            trajectory.append(configuration.q.copy())
            print(json.dumps(record), flush=True)
            viewer.sync()
            option = mujoco.MjvOption()
            option.geomgroup[:] = 0
            option.geomgroup[0] = 1
            option.geomgroup[1] = 1
            option.geomgroup[2] = 1
            option.geomgroup[4] = 1
            option.sitegroup[:] = 0
            renderer.update_scene(data, camera="front", scene_option=option)
            _scene_overlays(
                renderer,
                regions,
                [project_to_region(region, object_rotation.T @ (pad_world(data, pad)[0] - object_translation), args.reference, args.target_clearance) for region, pad in zip(regions, pads)],
                pad_worlds,
                pad_normals,
                object_rotation,
                object_translation,
            )
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.text(
                (12, 12),
                f"{args.hand} | {args.reference} | frame={index} | penalty={record['object_penetration_mm']:.2f} mm",
                fill=(10, 10, 10),
            )
            images.append(np.asarray(image))
            time.sleep(args.playback_dt)
        time.sleep(0.5)
    finally:
        if renderer is not None:
            renderer.close()
        try:
            viewer_context.__exit__(None, None, None)
        except Exception:
            pass

    np.savez(output / "trajectory_contact.npz", qpos=np.asarray(trajectory))
    video = output / f"{args.hand}_{args.reference}_pad_contact.mp4"
    process = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{args.width}x{args.height}",
            "-framerate", str(round(1 / args.playback_dt)),
            "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-y", str(video),
        ],
        stdin=subprocess.PIPE,
    )
    for image in images:
        process.stdin.write(image.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("FFmpeg encoding failed")

    penetration_values = [record["object_penetration_mm"] for record in records]
    target_penetration_values = [record["target_penetration_mm"] for record in records]
    other_penetration_values = [record["non_target_penetration_mm"] for record in records]
    target_error_values = [
        value
        for record in records
        for value in record["pad_target_error_mm"].values()
    ]
    center_distance_values = [
        value
        for record in records
        for value in record["pad_center_distance_mm"].values()
    ]
    normal_angle_values = [
        value
        for record in records
        for value in record["normal_angle_deg"].values()
    ]
    surface_gap_values = [
        value
        for record in records
        for value in record["pad_surface_gap_mm"].values()
    ]
    accepted_contacts = sum(
        1
        for record in records
        for finger in FINGERS
        if record["pad_surface_gap_mm"][finger] <= 2.0
        and record["normal_angle_deg"][finger] <= 20.0
    )
    summary = {
        "hand": args.hand,
        "reference": args.reference,
        "region_radius_mm": 1000.0 * args.region_radius,
        "target_clearance_mm": 1000.0 * args.target_clearance,
        "label_frame": args.label_frame,
        "start_frame": args.start_frame,
        "end_frame": min(args.end_frame, len(reference)),
        "collision_pairs": {
            "total": len(pairs),
            "target_exempt": len(target_pairs),
            "other_limited": len(other_pairs),
            "other_margin_mm": 1000.0 * args.collision_margin_other,
            "qp_mode": "target_fingertips_exempt_non_target_limited_no_line_search",
        },
        "pad_geometry": {
            pad.finger: {
                "site": pad.site_name,
                "body": pad.body_name,
                "p_local_m": pad.p_local.tolist(),
                "n_local": pad.n_local.tolist(),
            }
            for pad in pads
        },
        "region_geometry": {
            finger: {
                "center_local_m": region.center_local.tolist(),
                "normal_local": region.normal_local.tolist(),
                "points": int(len(region.points_local)),
                "faces": int(len(region.faces)),
            }
            for finger, region in zip(FINGERS, regions)
        },
        "frames": records,
        "penetration_stats_mm": stats_mm(penetration_values),
        "target_penetration_stats_mm": stats_mm(target_penetration_values),
        "non_target_penetration_stats_mm": stats_mm(other_penetration_values),
        "pad_target_error_stats_mm": stats_mm(target_error_values),
        "pad_center_distance_stats_mm": stats_mm(center_distance_values),
        "normal_angle_stats_deg": stats_deg(normal_angle_values),
        "pad_surface_gap_stats_mm": stats_mm(surface_gap_values),
        "target_acceptance": {
            "accepted": int(accepted_contacts),
            "total": int(len(records) * len(FINGERS)),
            "rule": "pad_surface_gap_mm <= 2.0 and normal_angle_deg <= 20.0",
        },
        "official_baseline": official_baseline,
        "video": str(video),
        "wall_seconds": time.monotonic() - started,
        "note": "Kinematic feasibility only. Not a physical grasp/lift result or a contact prediction result.",
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"video": str(video), "metrics": str(output / "metrics.json")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--baseline-trajectory", type=Path, required=True)
    parser.add_argument("--object-mesh", type=Path, required=True)
    parser.add_argument("--contact-labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hand", choices=["inspire", "allegro"], required=True)
    parser.add_argument("--reference", choices=["exact-point", "soft-region"], required=True)
    parser.add_argument("--label-frame", type=int, default=32)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=21)
    parser.add_argument("--region-radius", type=float, default=0.01)
    parser.add_argument("--target-clearance", type=float, default=0.0005)
    parser.add_argument("--approach-distance", type=float, default=0.02)
    parser.add_argument("--collision-margin-other", type=float, default=0.001)
    parser.add_argument("--collision-detection", type=float, default=0.03)
    parser.add_argument("--contact-cost", type=float, default=10.0)
    parser.add_argument("--normal-cost", type=float, default=5.0)
    parser.add_argument("--approach-cost", type=float, default=0.5)
    parser.add_argument("--wrist-cost", type=float, default=0.001)
    parser.add_argument("--posture-cost", type=float, default=0.01)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--playback-dt", type=float, default=0.08)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--ignore-collision", action="store_true")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--official-baseline-dir",
        type=Path,
        default=Path("D:/ObjectCentric/data/experiments/official_penetration_baseline"),
    )
    solve(parser.parse_args())