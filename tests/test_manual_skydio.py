"""Checks for the standalone Skydio X2 simulator (optional MuJoCo backend)."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from drone_control.manual_skydio import ManualThrust


X2_SCENE = (Path(__file__).resolve().parents[1]
            / 'third_party/mujoco_menagerie/skydio_x2/scene.xml')


@unittest.skipUnless(importlib.util.find_spec('mujoco') and X2_SCENE.is_file(),
                     'MuJoCo or Menagerie submodule missing')
class ManualSkydioTests(unittest.TestCase):
    def setUp(self):
        from drone_control.skydio import SkydioThrustPlant
        self.plant = SkydioThrustPlant()

    def test_equal_thrust_hovers_and_more_collective_climbs(self):
        plant = self.plant
        z0 = plant.observe()[0][2]
        hover = plant.hover_thrusts
        plant.step(hover, substeps=50)
        self.assertAlmostEqual(plant.observe()[0][2], z0, places=3)
        plant.step(hover + 0.5, substeps=50)
        self.assertGreater(plant.observe()[0][2], z0 + 0.05)

    def test_distinct_inputs_reach_named_actuators_and_change_attitude(self):
        plant = self.plant
        commands = plant.hover_thrusts + np.array([0.75, -0.5, 0.25, -0.125])
        plant.step(commands, substeps=10)
        for i, value in enumerate(commands, start=1):
            actuator = plant.data.actuator(f'thrust{i}')
            self.assertAlmostEqual(actuator.ctrl.item(), value)
            self.assertAlmostEqual(actuator.force.item(), value)
        self.assertGreater(np.linalg.norm(plant.observe()[3]), 0.1)

    def test_opposite_diagonal_pairs_produce_opposite_yaw(self):
        plant = self.plant
        differential = np.array([-0.5, 0.5, -0.5, 0.5])
        plant.step(plant.hover_thrusts + differential, substeps=10)
        self.assertGreater(plant.observe()[3][2], 0)
        plant.reset()
        plant.step(plant.hover_thrusts - differential, substeps=10)
        self.assertLess(plant.observe()[3][2], 0)

    def test_invalid_motor_commands_do_not_advance(self):
        plant = self.plant
        initial = plant.data.ctrl.copy()
        for commands in ([1, 2, 3], [1, 2, 3, np.nan], [1, 2, 3, -1],
                         [1, 2, 3, plant.thrust_bounds[3, 1] + 1]):
            with self.subTest(commands=commands):
                with self.assertRaises(ValueError):
                    plant.step(commands)
                self.assertEqual(plant.data.time, 0)
                np.testing.assert_array_equal(plant.data.ctrl, initial)

    def test_keyboard_adjusts_only_selected_motor_and_can_reset(self):
        plant = self.plant
        hover = plant.hover_thrusts
        manual = ManualThrust(plant, hover)
        for key in '3=':
            self.assertTrue(manual.handle_key(ord(key)))
        np.testing.assert_array_equal(manual.commands, hover + [0, 0, 0.25, 0])
        plant.step(manual.commands)
        self.assertTrue(manual.handle_key(ord('H')))
        np.testing.assert_array_equal(manual.commands, hover)
        self.assertGreater(plant.data.time, 0)

        for key in 'X-':
            manual.handle_key(ord(key))
        np.testing.assert_array_equal(manual.commands, np.zeros(4))
        self.assertTrue(manual.handle_key(ord('R')))
        np.testing.assert_array_equal(manual.commands, hover)
        self.assertEqual(plant.data.time, 0)
