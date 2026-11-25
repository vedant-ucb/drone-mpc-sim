"""Tracking checks for the optional third-party backends (skipped if not installed)."""
import importlib.util
import unittest
from pathlib import Path

from demo import run

HAS = {m: importlib.util.find_spec(m) is not None
       for m in ('mujoco', 'rotorpy', 'gym_pybullet_drones')}
X2 = Path(__file__).resolve().parent.parent / 'third_party/mujoco_menagerie/skydio_x2/x2.xml'


class BackendTracking(unittest.TestCase):
    def check(self, plant, tol=0.15):
        errors, peak = run(plant)
        self.assertLess(max(errors), tol)
        self.assertLessEqual(peak, 1.5 + 1e-8)
        return plant

    @unittest.skipUnless(HAS['mujoco'] and X2.exists(), 'mujoco or Menagerie submodule missing')
    def test_skydio_x2_tracks_and_holds_lane(self):
        from simulators.skydio_x2 import SkydioX2
        plant = self.check(SkydioX2())
        for i, a in enumerate(plant.qpos):
            self.assertLess(abs(plant.data.qpos[a + 1]), 0.02)        # y stays in lane
            self.assertAlmostEqual(plant.data.qpos[a + 3], 1.0, 2)   # stays level (qw ~ 1)

    @unittest.skipUnless(HAS['rotorpy'], 'rotorpy not installed')
    def test_rotorpy_tracks(self):
        from simulators.rotorpy_plant import RotorPyPlant
        self.check(RotorPyPlant())

    @unittest.skipUnless(HAS['gym_pybullet_drones'], 'gym-pybullet-drones not installed')
    def test_pybullet_tracks(self):
        from simulators.pybullet_drones import PyBulletDrones
        plant = PyBulletDrones()
        try:
            self.check(plant)
        finally:
            plant.close()
