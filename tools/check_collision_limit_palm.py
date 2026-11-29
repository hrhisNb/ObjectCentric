"""Sanity check: one palm collision pair, wrist translation into the bowl."""

import time
from pathlib import Path

import mink
import mujoco
import numpy as np

from sim.pad_contact import build_pad_model
from sim.solve_object_contact import CollisionStepLimit


ROOT = Path(
    "data/external/spider/processed/dexycb_lifted/inspire/right/"
    "dexycb_01_right_024_bowl_20200709_150906_00"
)


def names(model):
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        for i in range(model.ngeom)
    ]


def one_pair_distance(model, data, pair):
    fromto = np.empty(6)
    return mujoco.mj_geomDistance(model, data, pair[0], pair[1], 0.2, fromto), fromto


def make_setup():
    built = build_pad_model(ROOT / "scene.xml", "inspire")
    model = built.model
    geom_names = names(model)
    for i in range(model.ngeom):
        name = geom_names[i]
        if name.startswith("collision_hand_") or (
            name.startswith("right_object_") and name != "right_object_visual"
        ):
            model.geom_contype[i] = 1
            model.geom_conaffinity[i] = 1
    data = mujoco.MjData(model)
    reference = np.load(ROOT / "0/trajectory_mjwp.npz")["qpos"].reshape(-1, model.nq)
    q = reference[50].copy()
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    object_qadr = int(model.jnt_qposadr[model.joint("right_object_joint").id])
    palm = model.geom("collision_hand_right_palm_0").id
    objects = [
        model.geom(i).id
        for i, name in enumerate(geom_names)
        if name.startswith("right_object_") and name != "right_object_visual"
    ]
    candidates = []
    for geom in objects:
        distance, _ = one_pair_distance(model, data, (palm, geom))
        candidates.append((distance, geom))
    _, object_geom = min(candidates)
    # Bring the bowl to about 10 mm from the palm so a 30 mm palm
    # translation must cross the collision boundary. The vector from the
    # object center toward the palm is the direction to move the object.
    distance, _ = one_pair_distance(model, data, (palm, object_geom))
    palm_now = data.site("right_palm").xpos.copy()
    object_center = data.xpos[model.body("right_object").id].copy()
    to_palm = palm_now - object_center
    if np.linalg.norm(to_palm) > 1e-9:
        to_palm /= np.linalg.norm(to_palm)
        data.qpos[object_qadr:object_qadr + 3] += to_palm * max(0.0, distance - 0.010)
        mujoco.mj_forward(model, data)
    distance, _ = one_pair_distance(model, data, (palm, object_geom))
    palm_pos = data.site("right_palm").xpos.copy()
    object_center = data.xpos[model.body("right_object").id].copy()
    toward = object_center - palm_pos
    toward /= np.linalg.norm(toward)
    target = palm_pos + 0.060 * toward
    return model, data, q, object_qadr, palm, object_geom, target, distance


def run(label, limit_factory, lock_object=False):
    model, data, q, object_qadr, palm, object_geom, target, _ = make_setup()
    object_dof = int(model.jnt_dofadr[model.joint("right_object_joint").id])
    object_dofs = slice(object_dof, object_dof + 6)
    object_qpos = data.qpos[object_qadr:object_qadr + 7].copy()
    palm_initial = data.site("right_palm").xpos.copy()
    print(f"[{label}] initial_palm={palm_initial} target={target} object_qpos={object_qpos}")
    configuration = mink.Configuration(model, q=q)
    initial_rotation = data.site("right_palm").xmat.reshape(3, 3).copy()
    task = mink.FrameTask(
        "right_palm", "site", position_cost=10.0, orientation_cost=100.0, lm_damping=1.0
    )
    task.set_target(
        mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(initial_rotation),
            target,
        )
    )
    limit = limit_factory(model, (palm, object_geom))
    pair = (palm, object_geom)
    print(f"\n[{label}] initial_distance_mm={one_pair_distance(model, configuration.data, pair)[0] * 1000:.3f}")
    max_object_velocity = 0.0
    viewer_context = mujoco.viewer.launch_passive(
        model, configuration.data, show_left_ui=False, show_right_ui=False
    )
    viewer = viewer_context.__enter__()
    try:
        for step in range(20):
            before_object = configuration.data.qpos[object_qadr:object_qadr + 7].copy()
            velocity = mink.solve_ik(
                configuration,
                [task],
                0.001,
                "daqp",
                damping=1e-5,
                limits=[limit] if limit is not None else [],
            )
            if step < 5 and limit is not None:
                constraint = limit.compute_qp_inequalities(configuration, 0.001)
                distance_now, _ = one_pair_distance(model, configuration.data, pair)
                effective_normal = constraint.G[0, :3] / np.linalg.norm(constraint.G[0, :3])
                print(
                    f"{label} CHECK step={step + 1:02d} distance_mm={distance_now * 1000:.3f} "
                    f"witness_normal={np.round(limit._normal, 6).tolist() if hasattr(limit, '_normal') else 'n/a'} "
                    f"qp_normal={np.round(effective_normal, 6).tolist()} "
                    f"g_dot={float(constraint.G[0] @ (velocity * 0.001)):.6f} "
                    f"h={float(constraint.h[0]):.6f}"
                )
            max_object_velocity = max(max_object_velocity, float(np.max(np.abs(velocity[object_dofs]))))
            if lock_object:
                velocity[object_dofs] = 0.0
            step_norm = float(np.linalg.norm(velocity * 0.001))
            configuration.integrate_inplace(velocity, 0.001)
            object_after = configuration.data.qpos[object_qadr:object_qadr + 3].copy()
            object_motion = float(np.linalg.norm(object_after - before_object[:3]))
            configuration.data.qpos[object_qadr:object_qadr + 7] = object_qpos
            mujoco.mj_forward(model, configuration.data)
            distance, _ = one_pair_distance(model, configuration.data, pair)
            palm_pos = configuration.data.site("right_palm").xpos
            print(
                f"{label} step={step + 1:02d} dist_mm={distance * 1000:8.3f} "
                f"qp_step={step_norm * 1000:9.3f} palm={palm_pos[0]:.4f},{palm_pos[1]:.4f},{palm_pos[2]:.4f} "
                f"object_step_mm={object_motion * 1000:.3f} "
                f"max_obj_vel={max_object_velocity:.6f}"
            )
            viewer.sync()
            time.sleep(0.08)
    finally:
        viewer_context.__exit__(None, None, None)
    final, _ = one_pair_distance(model, configuration.data, pair)
    print(
        f"[{label}] final_signed_distance_mm={final * 1000:.3f} "
        f"final_penetration_mm={max(0.0, -final) * 1000:.3f} max_obj_vel={max_object_velocity:.6f}"
    )


class NativeFixedObjectLimit:
    def __init__(self, base, object_dofs):
        self.base = base
        self.object_dofs = object_dofs

    def compute_qp_inequalities(self, configuration, dt):
        constraint = self.base.compute_qp_inequalities(configuration, dt)
        G = np.array(constraint.G, copy=True)
        G[:, self.object_dofs] = 0.0
        return mink.Constraint(G, constraint.h)


if __name__ == "__main__":
    def none(model, pair):
        return None

    def native(model, pair):
        return mink.CollisionAvoidanceLimit(
            model,
            [([pair[0]], [pair[1]])],
            minimum_distance_from_collisions=0.002,
            collision_detection_distance=0.1,
        )

    def native_locked(model, pair):
        model, data, q, object_qadr, palm, object_geom, target, _ = make_setup()
        object_dof = int(model.jnt_dofadr[model.joint("right_object_joint").id])
        object_dofs = slice(object_dof, object_dof + 6)
        base = mink.CollisionAvoidanceLimit(
            model,
            [([pair[0]], [pair[1]])],
            minimum_distance_from_collisions=0.002,
            collision_detection_distance=0.1,
        )
        return NativeFixedObjectLimit(base, object_dofs)

    def custom(model, pair):
        return CollisionStepLimit(
            model,
            [(pair[0], pair[1], "", "")],
            margin=0.002,
            detection_distance=0.1,
        )

    run("no_collision", none)
    run("native_raw", native)
    run("native_object_locked", native_locked, lock_object=True)
    run("collision_step_limit", custom, lock_object=True)