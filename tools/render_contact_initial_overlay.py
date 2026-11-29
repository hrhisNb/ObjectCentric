"""Diagnostic overlay for the official holding frame; no optimization."""

import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from sim.pad_contact import PAD_COLORS, add_scene_arrow, add_scene_sphere, build_pad_model, pad_world
from sim.solve_object_contact import SurfaceRegion, object_pose


ROOT = Path("D:/ObjectCentric/data/external/spider/processed/dexycb_lifted")
LABELS = Path("D:/ObjectCentric/data/processed/dexycb_20200709_150906_geometric/labels_contact_c2dex_geometric.npz")
MESH = ROOT / "assets/objects/dexycb_01_right_024_bowl_20200709_150906_00/visual.obj"
OUT = Path("D:/ObjectCentric/data/experiments/contact_diagnostics/step50_initial_overlay.png")
FRAME = 50
LABEL_FRAME = 32
WIDTH, HEIGHT = 720, 480


def font(size):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def regions_for(labels):
    pose = np.asarray(labels["object_pose_cam"][LABEL_FRAME], dtype=float)
    mesh = trimesh.load(MESH, process=False)
    regions = []
    for finger in range(3):
        points = labels["stable_points_by_finger"][LABEL_FRAME, finger]
        points = points[np.isfinite(points).all(axis=1)]
        indices = labels["stable_hand_idx_by_finger"][LABEL_FRAME, finger]
        indices = indices[indices >= 0]
        hint = -(labels["hand_normals_cam"][LABEL_FRAME, indices] @ pose[:3, :3]).mean(axis=0)
        hint /= np.linalg.norm(hint)
        regions.append(SurfaceRegion.from_points(mesh, points, 0.01, normal_hint=hint))
    return regions


def render_hand(hand, labels, regions):
    scene = ROOT / hand / "right/dexycb_01_right_024_bowl_20200709_150906_00/scene.xml"
    built = build_pad_model(scene, hand)
    model = built.model
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name.startswith("collision_hand_") or (name.startswith("right_object_") and name != "right_object_visual"):
            model.geom_contype[geom_id] = 1
            model.geom_conaffinity[geom_id] = 1
    data = mujoco.MjData(model)
    q = np.load(scene.parent / "0" / "trajectory_mjwp.npz")["qpos"].reshape(-1, model.nq)[FRAME]
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    object_address = int(model.jnt_qposadr[model.joint("right_object_joint").id])
    rotation, translation = object_pose(q[object_address:object_address + 7])

    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[0] = 1
    option.geomgroup[1] = 1
    option.geomgroup[2] = 1
    option.geomgroup[4] = 1
    option.sitegroup[:] = 0
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = 0.5 * (data.xpos[model.body("right_object").id] + data.site("right_palm").xpos)
    camera.distance = 0.30
    camera.azimuth = 140.0
    camera.elevation = -18.0
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    renderer.update_scene(data, camera=camera, scene_option=option)

    for finger, pad, region in zip(("thumb", "index", "middle"), built.contacts, regions):
        pad_point, pad_normal = pad_world(data, pad)
        add_scene_arrow(renderer.scene, pad_point, pad_normal, PAD_COLORS[finger])
        center_world = rotation @ region.center_local + translation
        object_normal = rotation @ region.normal_local
        add_scene_sphere(renderer.scene, center_world, 0.0030, (0.0, 0.85, 0.2, 1.0))
        add_scene_arrow(renderer.scene, center_world, object_normal, (0.9, 0.1, 0.1, 1.0), 0.010)
        for point in region.points_local:
            add_scene_sphere(renderer.scene, rotation @ point + translation, 0.0012, (0.95, 0.58, 0.08, 1.0))

    image = Image.fromarray(renderer.render())
    renderer.close()
    draw = ImageDraw.Draw(image)
    draw.text((12, 12), f"{hand} | trajectory_mjwp step {FRAME} | initial state", fill=(10, 10, 10), font=font(20))
    draw.text(
        (12, HEIGHT - 34),
        "colored arrows=n_pad | green=target center | red=n_obj | amber=region points",
        fill=(10, 10, 10),
        font=font(18),
    )
    return image


with np.load(LABELS) as labels:
    regions = regions_for(labels)
    panels = [render_hand(hand, labels, regions) for hand in ("inspire", "allegro")]

composite = Image.new("RGB", (WIDTH * 2, HEIGHT), "white")
for index, panel in enumerate(panels):
    composite.paste(panel, (index * WIDTH, 0))
OUT.parent.mkdir(parents=True, exist_ok=True)
composite.save(OUT)
print(json.dumps({"image": str(OUT), "frame": FRAME}), flush=True)