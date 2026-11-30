"""Fixed anatomical pad contact points for the two SPIDER hands.

The pad point and outward normal live in the distal link frame.  They are
derived once from the distal collision capsule, then attached as real MuJoCo
sites (and visual markers) in a compiled copy of the released scene.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim.ppo_contact_rewards import _farthest_point_indices


@dataclass(frozen=True)
class PadContact:
    hand: str
    finger: str
    body_name: str
    joint_name: str
    geom_name: str
    source_site_name: str
    site_name: str
    p_local: np.ndarray
    n_local: np.ndarray


@dataclass(frozen=True)
class PadModel:
    hand: str
    model: mujoco.MjModel
    base_model: mujoco.MjModel
    contacts: tuple


PAD_GEOMETRY = {
    "inspire": {
        "thumb": {
            "body": "right_thumb_distal",
            "joint": "right_thumb_distal_joint",
            "geom": "collision_hand_right_thumb_0",
            "p_local": [0.011559232448538145, 0.014427368839581808, -0.008467813643316427],
            "n_local": [-0.3526209917377371, 0.9299927548745024, -0.10378782234360912],
        },
        "index": {
            "body": "right_index_intermediate",
            "joint": "right_index_intermediate_joint",
            "geom": "collision_hand_right_index_0",
            "p_local": [-0.0057937284000217915, 0.03520725170771281, -0.004355771467089653],
            "n_local": [-0.9983392220856924, -0.02559545981123259, 0.05161075549133498],
        },
        "middle": {
            "body": "right_middle_intermediate",
            "joint": "right_middle_intermediate_joint",
            "geom": "collision_hand_right_middle_0",
            "p_local": [-0.005907829385250807, 0.041441952188809715, -0.004616633290424943],
            "n_local": [-0.9918653162873499, 0.10993046085125568, 0.06417544797838239],
        },
    },
    "allegro": {
        "thumb": {
            "body": "right_th_tip",
            "joint": "right_thumb_distal_joint",
            "geom": "collision_hand_right_thumb_0",
            "p_local": [0.011899097512165705, 0.0006766818114557056, 0.04326429341162343],
            "n_local": [0.9962130706648943, 0.0626760939795407, 0.06025964719354267],
        },
        "index": {
            "body": "right_ff_tip",
            "joint": "right_index_distal_joint",
            "geom": "collision_hand_right_index_0",
            "p_local": [0.011899097512165705, 0.0006766818114557885, 0.027664293411622395],
            "n_local": [0.9962130706648943, 0.0626760939795407, 0.06025964719354267],
        },
        "middle": {
            "body": "right_mf_tip",
            "joint": "right_middle_distal_joint",
            "geom": "collision_hand_right_middle_0",
            "p_local": [0.011899097512165705, 0.0006766818114557885, 0.027664293411622395],
            "n_local": [0.9962130706648943, 0.0626760939795407, 0.06025964719354267],
        },
    },
}

PAD_COLORS = {
    "thumb": (0.95, 0.15, 0.75, 1.0),
    "index": (0.10, 0.80, 0.95, 1.0),
    "middle": (1.00, 0.78, 0.10, 1.0),
}
MARKER_RADIUS = 0.0022
EXTRA_BASE_BOXES = {
    "allegro": (
        ("right_ff_base", "collision_hand_right_index_base", [0.0, 0.0, 0.0082], [0.0098, 0.01375, 0.0082]),
        ("right_mf_base", "collision_hand_right_middle_base", [0.0, 0.0, 0.0082], [0.0098, 0.01375, 0.0082]),
        ("right_rf_base", "collision_hand_right_ring_base", [0.0, 0.0, 0.0082], [0.0098, 0.01375, 0.0082]),
        ("right_th_base", "collision_hand_right_thumb_base", [-0.0135, 0.005, 0.015], [0.014, 0.015, 0.020]),
        ("right_th_proximal", "collision_hand_right_thumb_3", [0.0, 0.0, 0.00885], [0.0098, 0.01375, 0.00885]),
    ),
    "inspire": (
        ("right_thumb_intermediate", "collision_hand_right_thumb_inter", [0.010, 0.005, -0.001], [0.006, 0.011, 0.006]),
    ),
}
CONTACT_SOLREF = [0.02, 1.0]
CONTACT_SOLIMP = [0.98, 0.999, 0.0005, 0.5, 2.0]
CONTACT_GEOM_FRICTION = [1.0, 0.1, 0.002]
SELF_PAIR_FRICTION = [0.2, 0.2, 0.01, 0.0, 0.0]


@lru_cache(maxsize=8)
def _build_visual_convex_tiles(visual_mesh_path_str, n_tiles=18):
    mesh = trimesh.load(visual_mesh_path_str, process=False)
    mesh = mesh.to_mesh() if isinstance(mesh, trimesh.Scene) else mesh
    centers = np.asarray(mesh.triangles_center, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    vertices = np.asarray(mesh.vertices, dtype=float)
    count = min(int(n_tiles), len(centers))
    seed_indices = _farthest_point_indices(centers, count, seed_indices=[0])
    seeds = centers[seed_indices]
    diff = centers[:, None, :] - seeds[None, :, :]
    labels = np.argmin(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
    tiles = []
    for cluster_id in range(count):
        face_ids = np.where(labels == cluster_id)[0]
        if len(face_ids) < 4:
            continue
        vert_ids = np.unique(faces[face_ids])
        hull = trimesh.convex.convex_hull(vertices[vert_ids])
        volume = float(hull.volume)
        if volume <= 1e-10:
            continue
        tiles.append(
            (
                np.asarray(hull.vertices, dtype=float).reshape(-1).tolist(),
                np.asarray(hull.faces, dtype=int).reshape(-1).tolist(),
                volume,
            )
        )
    if not tiles:
        raise RuntimeError(f"Failed to build convex tiles from {visual_mesh_path_str}")
    return tuple(tiles)


def _apply_clean_physics_contract(spec, scene_path, hand, base_model):
    # 1. Replace bloated convex decomposition with 18-tile FPS-Voronoi hulls from visual mesh.
    visual_mesh = spec.mesh("right_visual")
    visual_mesh_path = (scene_path.parent / spec.meshdir / visual_mesh.file).resolve()
    tiles = _build_visual_convex_tiles(str(visual_mesh_path), n_tiles=18)
    orig_mass = float(base_model.body_mass[base_model.body("right_object").id])
    total_volume = sum(tile[2] for tile in tiles)
    effective_density = orig_mass / total_volume

    obj_body = spec.body("right_object")
    for geom in list(obj_body.geoms):
        if geom.name.startswith("right_object_") and geom.name != "right_object_visual":
            spec.delete(geom)
    for idx, (verts_flat, faces_flat, _) in enumerate(tiles):
        mesh_asset = spec.add_mesh()
        mesh_asset.name = f"right_object_tile_{idx}"
        mesh_asset.uservert = verts_flat
        mesh_asset.userface = faces_flat
        mesh_asset.maxhullvert = 32

        geom = obj_body.add_geom()
        geom.name = f"right_object_{idx}"
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = mesh_asset.name
        geom.group = 3
        geom.density = effective_density

    # 2. Add missing proximal/base hand collision boxes.
    for body_name, geom_name, pos, size in EXTRA_BASE_BOXES.get(hand, ()):
        box = spec.body(body_name).add_geom()
        box.name = geom_name
        box.type = mujoco.mjtGeom.mjGEOM_BOX
        box.pos = pos
        box.size = size
        box.group = 3
        box.mass = 0.0

    # 3. Reset pairs, set solver options, broadphase masks, and inter-finger self-collision pairs.
    for pair in list(spec.pairs):
        spec.delete(pair)
    spec.option.iterations = 20
    spec.option.impratio = 2.0

    hand_geom_names = []
    for geom in spec.geoms:
        if geom.name.startswith("right_object_") and geom.name != "right_object_visual":
            geom.contype = 2
            geom.conaffinity = 5
            geom.condim = 4
            geom.friction = CONTACT_GEOM_FRICTION
            geom.solref = CONTACT_SOLREF
            geom.solimp = CONTACT_SOLIMP
            geom.margin = 0.0012
        elif geom.name == "floor":
            geom.contype = 4
            geom.conaffinity = 3
            geom.solref = CONTACT_SOLREF
            geom.solimp = CONTACT_SOLIMP
        elif geom.name.startswith("collision_hand_"):
            geom.contype = 1
            geom.conaffinity = 6
            geom.condim = 4
            geom.friction = CONTACT_GEOM_FRICTION
            geom.solref = CONTACT_SOLREF
            geom.solimp = CONTACT_SOLIMP
            geom.margin = 0.0012
            hand_geom_names.append(geom.name)

    for i in range(len(hand_geom_names)):
        g1 = hand_geom_names[i]
        f1 = g1.split("_")[3]
        for j in range(i + 1, len(hand_geom_names)):
            g2 = hand_geom_names[j]
            f2 = g2.split("_")[3]
            if f1 == f2:
                continue
            if (f1 == "palm" and not g2.endswith("_0")) or (f2 == "palm" and not g1.endswith("_0")):
                continue
            if (
                g1.endswith("_base")
                or g2.endswith("_base")
                or g1.endswith("_thumb_3")
                or g2.endswith("_thumb_3")
            ):
                continue
            if f1 != "thumb" and f2 != "thumb" and g1.endswith("_2") and g2.endswith("_2"):
                continue
            pair = spec.add_pair()
            pair.geomname1 = g1
            pair.geomname2 = g2
            pair.condim = 3
            pair.friction = SELF_PAIR_FRICTION
            pair.solref = CONTACT_SOLREF
            pair.solimp = CONTACT_SOLIMP

    # 4. Realistic actuator force limits, finger servo gains, and rotor armature.
    for actuator in spec.actuators:
        if "pos_" in actuator.name or "rot_" in actuator.name:
            actuator.forcelimited = True
            actuator.forcerange = [-150.0, 150.0]
        else:
            actuator.gainprm[0] = 40.0
            actuator.biasprm[1] = -40.0
            actuator.biasprm[2] = -4.0
            actuator.forcelimited = True
            actuator.forcerange = [-3.0, 3.0]

    for joint in spec.joints:
        if any(tok in joint.name for tok in ("pos_", "rot_", "object")):
            continue
        joint.armature = 0.02


def _quat_with_z_axis(direction):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    helper = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(helper, direction))) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(helper, direction)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(direction, x_axis)
    rotation = np.column_stack([x_axis, y_axis, direction])
    xyzw = Rotation.from_matrix(rotation).as_quat()
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _compute_contacts(model, hand):
    contacts = []
    for finger, geometry in PAD_GEOMETRY[hand].items():
        p_local = np.asarray(geometry["p_local"], dtype=float)
        n_local = np.asarray(geometry["n_local"], dtype=float)
        n_local /= np.linalg.norm(n_local)
        body_id = model.body(geometry["body"]).id
        geom_id = model.geom(geometry["geom"]).id
        source_site_id = model.site(f"right_{finger}_tip").id
        if body_id < 0 or geom_id < 0 or source_site_id < 0:
            raise ValueError(f"Missing distal geometry for {hand}/{finger}")
        contacts.append(
            PadContact(
                hand=hand,
                finger=finger,
                body_name=geometry["body"],
                joint_name=geometry["joint"],
                geom_name=geometry["geom"],
                source_site_name=f"right_{finger}_tip",
                site_name=f"pad_contact_right_{finger}",
                p_local=p_local,
                n_local=n_local,
            )
        )
    return tuple(contacts)


def _add_visuals(spec, contacts):
    for pad in contacts:
        body = spec.body(pad.body_name)
        site = body.add_site()
        site.name = pad.site_name
        site.pos = pad.p_local
        site.quat = _quat_with_z_axis(pad.n_local)
        site.group = 4
        site.rgba = PAD_COLORS[pad.finger]
        site.size = [MARKER_RADIUS, 0.0, 0.0]

        marker = body.add_geom()
        marker.name = f"pad_marker_right_{pad.finger}"
        marker.type = mujoco.mjtGeom.mjGEOM_SPHERE
        marker.pos = pad.p_local
        marker.size = [MARKER_RADIUS, 0.0, 0.0]
        marker.group = 4
        marker.rgba = PAD_COLORS[pad.finger]
        marker.contype = 0
        marker.conaffinity = 0
        marker.mass = 0.0


def build_pad_model(scene_path, hand):
    if hand not in PAD_GEOMETRY:
        raise ValueError(f"Unknown hand: {hand}")
    scene_path = Path(scene_path).resolve()
    spec = mujoco.MjSpec.from_file(str(scene_path))
    base_model = spec.compile()
    contacts = _compute_contacts(base_model, hand)
    _apply_clean_physics_contract(spec, scene_path, hand, base_model)
    _add_visuals(spec, contacts)
    return PadModel(hand=hand, model=spec.compile(), base_model=base_model, contacts=contacts)


def pad_world(data, pad):
    body_id = data.model.body(pad.body_name).id if hasattr(data, "model") else None
    if body_id is None:
        raise ValueError("pad_world requires a mujoco.MjData created from a padded model")
    rotation = data.xmat[body_id].reshape(3, 3)
    return (
        data.xpos[body_id] + rotation @ pad.p_local,
        rotation @ pad.n_local,
    )


def add_scene_sphere(scene, position, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("MjvScene is full; cannot add overlay sphere")
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0]),
        np.asarray(position, dtype=float),
        np.eye(3).reshape(-1),
        rgba,
    )


def add_scene_arrow(scene, start, direction, rgba, length=0.010, width=0.0015):
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("MjvScene is full; cannot add overlay arrow")
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.zeros(3),
        np.asarray(start, dtype=float),
        np.eye(3).reshape(-1),
        rgba,
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        width,
        np.asarray(start, dtype=float),
        np.asarray(start, dtype=float) + length * direction,
    )