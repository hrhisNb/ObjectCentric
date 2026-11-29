"""Fixed anatomical pad contact points for the two SPIDER hands.

The pad point and outward normal live in the distal link frame.  They are
derived once from the distal collision capsule, then attached as real MuJoCo
sites (and visual markers) in a compiled copy of the released scene.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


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