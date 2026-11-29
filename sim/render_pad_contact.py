"""Render empty-hand static views of the fixed pad points and normals."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim.pad_contact import PAD_COLORS, add_scene_arrow, build_pad_model, pad_world


SCENES = {
    hand: Path(
        "D:/ObjectCentric/data/external/spider/processed/dexycb_lifted/"
        f"{hand}/right/dexycb_01_right_024_bowl_20200709_150906_00/scene.xml"
    )
    for hand in ("inspire", "allegro")
}
TEXT_COLOR = (18, 18, 18)
PANEL_SIZE = (600, 430)
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def _font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _camera(target, direction, distance):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    # MjvCamera azimuth places the camera opposite the requested azimuth
    # vector in this MuJoCo build; negate here so the camera sits on the
    # side the caller asked for.
    camera_direction = -direction
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = target
    camera.distance = distance
    camera.azimuth = float(np.degrees(np.arctan2(camera_direction[1], camera_direction[0])))
    camera.elevation = float(np.degrees(np.arcsin(np.clip(camera_direction[2], -1.0, 1.0))))
    return camera


def _prepare_model(built):
    model = built.model
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if name == "floor" or body_name.startswith("right_object"):
            model.geom_group[geom_id] = 5
    return model


def _render_view(model, data, camera, show_collision, arrows=()):
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    if show_collision:
        option.geomgroup[3] = 1
    else:
        option.geomgroup[0] = 1
        option.geomgroup[1] = 1
        option.geomgroup[2] = 1
    option.geomgroup[4] = 1
    option.sitegroup[:] = 0
    renderer = mujoco.Renderer(model, height=PANEL_SIZE[1], width=PANEL_SIZE[0])
    renderer.update_scene(data, camera=camera, scene_option=option)
    for point, normal, rgba in arrows:
        add_scene_arrow(renderer.scene, point, normal, rgba)
    image = renderer.render()
    renderer.close()
    return Image.fromarray(image)


def render_hand(hand, output_dir):
    built = build_pad_model(SCENES[hand], hand)
    model = _prepare_model(built)
    data = mujoco.MjData(model)
    trajectory = SCENES[hand].parent / "0" / "trajectory_mjwp.npz"
    data.qpos[:] = np.load(trajectory)["qpos"].reshape(-1, model.nq)[0]
    mujoco.mj_forward(model, data)

    palm_name = "right_hand_base" if hand == "inspire" else "right_palm"
    palm = data.xpos[model.body(palm_name).id].copy()
    pad_points = []
    pad_normals = []
    world_contacts = []
    contact_records = []
    arrows = []
    for pad in built.contacts:
        point, normal = pad_world(data, pad)
        pad_points.append(point)
        pad_normals.append(normal)
        world_contacts.append((pad, point, normal))
        arrows.append((point, normal, PAD_COLORS[pad.finger]))
        contact_records.append(
            {
                "finger": pad.finger,
                "body": pad.body_name,
                "joint": pad.joint_name,
                "geom": pad.geom_name,
                "site": pad.site_name,
                "p_local_m": pad.p_local.tolist(),
                "n_local": pad.n_local.tolist(),
                "p_world_m": point.tolist(),
                "n_world": normal.tolist(),
            }
        )
    pad_points = np.asarray(pad_points)
    pad_normals = np.asarray(pad_normals)
    normal = pad_normals.mean(axis=0)
    normal /= np.linalg.norm(normal)
    target = 0.5 * (palm + pad_points.mean(axis=0))
    side = np.cross(normal, [0.0, 0.0, 1.0])
    if np.linalg.norm(side) < 0.1:
        side = np.cross(normal, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    oblique = 0.30 * side
    distance = 0.26 if hand == "inspire" else 0.24

    panels = [
        ("Pad-normal side / visual", _camera(target, normal + oblique, distance), False),
        ("Pad-normal side / collision", _camera(target, normal + oblique, distance), True),
        ("Opposite side / visual", _camera(target, -normal + oblique, distance), False),
        ("Opposite side / collision", _camera(target, -normal + oblique, distance), True),
    ]
    title_font = _font(23)
    label_font = _font(19)
    image = Image.new("RGB", (PANEL_SIZE[0] * 2, PANEL_SIZE[1] * 2), "white")
    for index, (label, camera, show_collision) in enumerate(panels):
        panel = _render_view(model, data, camera, show_collision, arrows)
        draw = ImageDraw.Draw(panel)
        draw.text((16, 12), label, fill=TEXT_COLOR, font=title_font)
        draw.text(
            (16, PANEL_SIZE[1] - 34),
            "magenta=thumb  cyan=index  yellow=middle; line=n_pad",
            fill=TEXT_COLOR,
            font=label_font,
        )
        image.paste(panel, ((index % 2) * PANEL_SIZE[0], (index // 2) * PANEL_SIZE[1]))

    close_size = (520, 390)
    closeups = []
    for pad, point, normal_pad in world_contacts:
        direction = normal_pad + 0.9 * side
        camera = _camera(point, direction, 0.10)
        for show_collision in (False, True):
            panel = _render_view(
                model,
                data,
                camera,
                show_collision,
                [(point, normal_pad, PAD_COLORS[pad.finger])],
            )
            draw = ImageDraw.Draw(panel)
            layer = "collision" if show_collision else "visual"
            draw.text(
                (16, 12),
                f"{pad.finger} pad / {layer}",
                fill=TEXT_COLOR,
                font=title_font,
            )
            draw.text(
                (16, close_size[1] - 34),
                "sphere=p_pad  arrow=n_pad outward (10 mm)",
                fill=TEXT_COLOR,
                font=label_font,
            )
            closeups.append(panel.resize(close_size, Image.Resampling.LANCZOS))
    close_image = Image.new("RGB", (close_size[0] * 3, close_size[1] * 2), "white")
    for index, panel in enumerate(closeups):
        close_image.paste(panel, ((index % 3) * close_size[0], (index // 3) * close_size[1]))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / f"{hand}_pad_contact_static.png"
    image.save(image_path)
    close_path = output_dir / f"{hand}_pad_contact_closeups.png"
    close_image.save(close_path)
    spec_path = output_dir / f"{hand}_pad_contact_specs.json"
    spec_path.write_text(
        json.dumps(
            {
                "hand": hand,
                "scene": str(SCENES[hand]),
                "pose_source": str(trajectory),
                "definition": (
                    "fixed link-frame point on the distal visual mesh pad surface; "
                    "normal is the local mesh face normal pointing to the flexion side"
                ),
                "contacts": contact_records,
                "image": str(image_path),
                "closeups": str(close_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return image_path, close_path, spec_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", choices=["inspire", "allegro", "both"], default="both")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("D:/ObjectCentric/data/experiments/pad_definition"),
    )
    args = parser.parse_args()
    hands = ["inspire", "allegro"] if args.hand == "both" else [args.hand]
    for hand in hands:
        image, closeups, spec = render_hand(hand, args.output_dir)
        print(f"{hand}: {image} | {closeups} | {spec}", flush=True)