import unittest
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from sim.pad_contact import build_pad_model, pad_world


SCENES = {
    hand: Path(
        "D:/ObjectCentric/data/external/spider/processed/dexycb_lifted/"
        f"{hand}/right/dexycb_01_right_024_bowl_20200709_150906_00/scene.xml"
    )
    for hand in ("inspire", "allegro")
}
ASSETS = Path(
    "D:/ObjectCentric/data/external/spider/processed/dexycb_lifted/assets/robots"
)
MESHES = {
    "inspire": {
        "thumb": (ASSETS / "inspire/assets/Link14_R.STL", np.zeros(3)),
        "index": (ASSETS / "inspire/assets/Link16_R.STL", np.zeros(3)),
        "middle": (ASSETS / "inspire/assets/Link18_R.STL", np.zeros(3)),
    },
    "allegro": {
        "thumb": (ASSETS / "allegro/assets/link_15.0_tip.stl", np.array([0.0, 0.0, 0.0423])),
        "index": (ASSETS / "allegro/assets/link_3.0_tip.stl", np.array([0.0, 0.0, 0.0267])),
        "middle": (ASSETS / "allegro/assets/link_3.0_tip.stl", np.array([0.0, 0.0, 0.0267])),
    },
}


class PadContactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = {hand: build_pad_model(scene, hand) for hand, scene in SCENES.items()}

    def test_each_hand_has_three_named_fixed_pad_sites(self):
        for _, built in self.built.items():
            self.assertEqual([pad.finger for pad in built.contacts], ["thumb", "index", "middle"])
            for pad in built.contacts:
                self.assertEqual(pad.site_name, f"pad_contact_right_{pad.finger}")
                self.assertGreaterEqual(built.model.site(pad.site_name).id, 0)

    def test_pad_point_is_on_visual_distal_mesh_and_normal_matches_face(self):
        for hand, built in self.built.items():
            for pad in built.contacts:
                mesh_path, offset = MESHES[hand][pad.finger]
                mesh = trimesh.load(mesh_path, process=False)
                point = pad.p_local - offset
                closest, distance, triangle = trimesh.proximity.closest_point(
                    mesh, point[None, :]
                )
                self.assertLess(float(distance[0]), 1e-5)
                normal = np.array(mesh.face_normals[triangle[0]], dtype=float)
                normal /= np.linalg.norm(normal)
                self.assertGreater(float(np.dot(normal, pad.n_local)), 0.999)
                self.assertGreater(
                    float(np.dot(pad.n_local, pad.p_local - np.asarray(mesh.vertices).mean(axis=0))),
                    0.0,
                )

    def test_pad_normal_points_toward_the_flexion_side(self):
        for hand, built in self.built.items():
            model = built.model
            data = mujoco.MjData(model)
            trajectory = SCENES[hand].parent / "0" / "trajectory_mjwp.npz"
            data.qpos[:] = np.load(trajectory)["qpos"].reshape(-1, model.nq)[0]
            mujoco.mj_forward(model, data)
            for pad in built.contacts:
                joint = model.joint(pad.joint_name)
                address = model.jnt_qposadr[joint.id]
                reference = float(data.qpos[address])
                body_id = model.body(pad.body_name).id
                rotation = data.xmat[body_id].reshape(3, 3)
                before = data.site(pad.source_site_name).xpos.copy()
                data.qpos[address] = reference + 0.02
                mujoco.mj_forward(model, data)
                after = data.site(pad.source_site_name).xpos.copy()
                flexion = rotation.T @ (after - before)
                flexion /= np.linalg.norm(flexion)
                self.assertGreater(float(np.dot(flexion, pad.n_local)), 0.90)

    def test_pad_site_is_moved_from_distal_tip_into_the_pad_region(self):
        for _, built in self.built.items():
            model = built.model
            for pad in built.contacts:
                site_id = model.site(pad.source_site_name).id
                self.assertGreater(
                    float(np.linalg.norm(pad.p_local - model.site_pos[site_id])),
                    0.001,
                )

    def test_inspire_pad_is_in_the_distal_third_not_at_the_last_joint(self):
        built = self.built["inspire"]
        model = built.model
        for pad in built.contacts:
            tip_local = model.site_pos[model.site(pad.source_site_name).id]
            length = np.linalg.norm(tip_local)
            fraction = float(np.dot(pad.p_local, tip_local) / (length * length))
            self.assertGreater(fraction, 0.75, msg=f"{pad.finger} pad sits too proximal")

    def test_compiled_pad_sites_keep_local_position_and_orientation(self):
        for _, built in self.built.items():
            model = built.model
            data = mujoco.MjData(model)
            data.qpos[:] = model.qpos0
            mujoco.mj_forward(model, data)
            for pad in built.contacts:
                site_id = model.site(pad.site_name).id
                np.testing.assert_allclose(model.site_pos[site_id], pad.p_local, atol=1e-9)
                body_rotation = data.xmat[model.body(pad.body_name).id].reshape(3, 3)
                np.testing.assert_allclose(
                    data.site_xmat[site_id].reshape(3, 3)[:, 2],
                    body_rotation @ pad.n_local,
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    pad_world(data, pad)[0],
                    data.site(site_id).xpos,
                    atol=1e-9,
                )

    def test_pad_copy_does_not_change_robot_state_size_or_contact_state(self):
        for _, built in self.built.items():
            self.assertEqual(built.model.nq, built.base_model.nq)
            self.assertEqual(built.model.nv, built.base_model.nv)
            self.assertEqual(built.model.nu, built.base_model.nu)
            base_collision = sum(
                1
                for geom_id in range(built.base_model.ngeom)
                if (mujoco.mj_id2name(built.base_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith("collision_hand_")
            )
            pad_collision = sum(
                1
                for geom_id in range(built.model.ngeom)
                if (mujoco.mj_id2name(built.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith("collision_hand_")
            )
            self.assertEqual(base_collision, pad_collision)


if __name__ == "__main__":
    unittest.main()