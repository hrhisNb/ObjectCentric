import builtins
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sim.replay_spider_reference import load_published_trajectory


class PublishedTrajectoryTest(unittest.TestCase):
    def _write(self, path, **arrays):
        defaults = {
            "qpos": np.zeros((2, 3, 5)),
            "qvel": np.zeros((2, 3, 4)),
            "ctrl": np.zeros((2, 3, 3)),
            "time": np.arange(6, dtype=np.float64).reshape(2, 3) * 0.01 + 0.01,
        }
        defaults.update(arrays)
        np.savez(path, **defaults)

    def test_flattens_complete_recorded_chunks_and_preserves_time(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.npz"
            self._write(path)
            trajectory = load_published_trajectory(path, nq=5, nv=4, nu=3)
        self.assertEqual(trajectory["qpos"].shape, (6, 5))
        self.assertEqual(trajectory["qvel"].shape, (6, 4))
        self.assertEqual(trajectory["ctrl"].shape, (6, 3))
        np.testing.assert_allclose(
            trajectory["time"], np.arange(1, 7) * 0.01, atol=1e-12
        )

    def test_rejects_missing_state_instead_of_silently_replaying_partial_data(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.npz"
            self._write(path)
            arrays = dict(np.load(path))
            del arrays["qvel"]
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "qvel"):
                load_published_trajectory(path, nq=5, nv=4, nu=3)

    def test_rejects_discontinuous_recorded_time(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.npz"
            time = np.arange(6, dtype=np.float64).reshape(2, 3) * 0.01 + 0.01
            time[1, 0] = 0.20
            self._write(path, time=time)
            with self.assertRaisesRegex(ValueError, "0.01"):
                load_published_trajectory(path, nq=5, nv=4, nu=3)
    def test_kinematic_path_helper_does_not_require_torch(self):
        import spider.io as spider_io

        original_import = builtins.__import__

        def reject_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Kinematic path helper imported torch")
            return original_import(name, *args, **kwargs)

        builtins.__import__ = reject_torch
        try:
            actual = spider_io.get_processed_data_dir(
                "root", "dataset", "inspire", "right", "task", 0
            )
        finally:
            builtins.__import__ = original_import
        self.assertEqual(actual, "root/processed/dataset/inspire/right/task/0")


if __name__ == "__main__":
    unittest.main()
