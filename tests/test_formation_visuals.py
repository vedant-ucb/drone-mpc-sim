"""Verify that flight-path rendering uses both vehicles' world coordinates."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from visualize import FORMATION_COLORS, draw_formation_trails, save_formation_paths


POSITIONS = np.array([[[0., 0., 2.], [1., 3., 1.]],
                      [[2., 0., 2.], [1., 5., 1.]],
                      [[4., 0., 2.], [1., 7., 1.]]])


class FormationVisualsTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('mujoco'), 'MuJoCo not installed')
    def test_trails_preserve_endpoints_when_scene_capacity_is_limited(self):
        import mujoco

        model = mujoco.MjModel.from_xml_string('<mujoco/>')
        scene = mujoco.MjvScene(model, maxgeom=2)
        draw_formation_trails(scene, POSITIONS)
        self.assertEqual(scene.ngeom, 2)
        # Capacity allows one segment per vehicle; each spans start to finish.
        for i, geom in enumerate(scene.geoms):
            np.testing.assert_allclose(geom.pos, POSITIONS[[0, -1], i].mean(axis=0))
            np.testing.assert_allclose(geom.rgba[:3], FORMATION_COLORS[i])
        draw_formation_trails(scene, POSITIONS[:1])
        self.assertEqual(scene.ngeom, 0)

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Matplotlib not installed')
    def test_save_formation_paths_writes_a_png(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight_paths.png'
            save_formation_paths(POSITIONS, path)
            self.assertEqual(path.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
