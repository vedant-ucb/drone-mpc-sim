"""Verify the notebook MPC drives the Skydio model through its four actuators."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


MODEL = (Path(__file__).resolve().parents[1]
         / 'third_party/mujoco_menagerie/skydio_x2/scene.xml')
HAS_BACKENDS = all(importlib.util.find_spec(m) for m in ('mujoco', 'casadi'))


@unittest.skipUnless(HAS_BACKENDS and MODEL.is_file(), 'CasADi, MuJoCo or Menagerie missing')
class SkydioMPCTests(unittest.TestCase):
    def setUp(self):
        from drone_control.mpc_skydio import SkydioMPCSimulation
        from drone_control.skydio import SkydioThrustPlant
        from mpc.four_thrust import FourThrustMPC

        self.plant = SkydioThrustPlant()
        self.mpc = FourThrustMPC(**self.plant.hover_model_parameters())
        self.simulation = SkydioMPCSimulation(self.plant, self.mpc)

    def test_hover_command_is_absolute_thrust(self):
        state = self.simulation.observe()
        np.testing.assert_allclose(state, [0., -2., 1.] + [0.]*9, atol=1e-12)
        reference = np.repeat(state[:, None], self.mpc.horizon + 1, axis=1)
        thrust = self.mpc.command(state, reference, self.plant.hover_thrusts)
        np.testing.assert_allclose(thrust, self.plant.hover_thrusts, atol=1e-4)

    def test_model_and_simulator_agree_on_motor_order_and_signs(self):
        for i in range(4):
            with self.subTest(motor=i + 1):
                self.plant.reset(com_position=np.array([0., -2., 1.]))
                initial = self.simulation.observe()
                inputs = self.plant.hover_thrusts
                inputs[i] += 0.1
                expected = self.mpc.ad @ initial + self.mpc.bd @ (inputs - self.mpc.hover)
                self.plant.step(inputs, substeps=self.simulation.substeps)
                observed = self.simulation.observe()
                np.testing.assert_allclose(observed[9:], expected[9:], atol=2e-3)

    def test_mujoco_closed_loop_reaches_and_tracks_virtual_reference(self):
        from mpc.four_thrust import target_trajectory

        for _ in range(80):
            measured = self.simulation.step()
        self.assertAlmostEqual(self.plant.data.time, self.simulation.time)
        position, velocity = target_trajectory(self.simulation.time)
        self.assertLess(np.linalg.norm(measured[:3] - position[:, 0]), 0.4)
        self.assertLess(np.linalg.norm(measured[3:6] - velocity[:, 0]), 0.5)
        for i, value in enumerate(self.simulation.last_thrust, start=1):
            self.assertAlmostEqual(self.plant.data.actuator(f'thrust{i}').ctrl.item(), value)


@unittest.skipUnless(HAS_BACKENDS and MODEL.is_file(), 'CasADi, MuJoCo or Menagerie missing')
class SkydioFormationTests(unittest.TestCase):
    def test_pair_uses_independent_named_actuators_and_one_clock(self):
        from drone_control.skydio import SkydioPair, THRUST_NAMES

        plant = SkydioPair(lead_position=[8., 2., 3.], follower_position=[0., -2., 1.])
        lead = plant.lead.hover_thrusts + 0.5
        follower = plant.follower.hover_thrusts - 0.5
        with self.assertRaises(ValueError):
            plant.step(lead, [-1., 0., 0., 0.])
        self.assertEqual(plant.data.time, 0)
        np.testing.assert_array_equal(plant.data.ctrl, np.tile(plant.lead.hover_thrusts, 2))
        plant.step(lead, follower, substeps=10)
        self.assertEqual(plant.model.nu, 8)
        self.assertAlmostEqual(plant.data.time, 10 * plant.dt)
        for i, name in enumerate(THRUST_NAMES):
            self.assertAlmostEqual(plant.data.actuator('lead_' + name).force.item(), lead[i])
            self.assertAlmostEqual(plant.data.actuator(name).force.item(), follower[i])
        self.assertGreater(plant.lead.observe()[2][2], 0.)
        self.assertLess(plant.follower.observe()[2][2], 0.)
        lead_mesh = (plant.model.geom_bodyid == plant.lead.body_id) & (plant.model.geom_dataid >= 0)
        follower_mesh = ((plant.model.geom_bodyid == plant.follower.body_id)
                         & (plant.model.geom_dataid >= 0))
        self.assertFalse(np.array_equal(plant.model.geom_rgba[lead_mesh],
                                        plant.model.geom_rgba[follower_mesh]))

    def test_follower_uses_only_current_ground_truth_to_build_reference(self):
        from drone_control.mpc_skydio import FOLLOW_OFFSET, SkydioFormationSimulation

        simulation = SkydioFormationSimulation(depth=False)
        lead_state, follower_state = simulation.step()
        lead_mpc, follower_mpc = simulation.controllers
        self.assertGreater(np.linalg.norm(lead_state[3:6]), 0.)
        future_plan = np.full((12, lead_mpc.horizon + 1), 123.)
        with patch('drone_control.mpc_skydio.reference_for_horizon', return_value=future_plan), \
                patch.object(lead_mpc, 'command', return_value=simulation.last_thrusts[0]) as lead, \
                patch.object(follower_mpc, 'command', return_value=simulation.last_thrusts[1]) as follower:
            simulation.step()

        np.testing.assert_array_equal(lead.call_args.args[1], future_plan)
        measured_follower_state, reference, _ = follower.call_args.args
        np.testing.assert_allclose(measured_follower_state, follower_state)
        self.assertEqual(reference.shape, (12, follower_mpc.horizon + 1))
        for i, sample in enumerate(reference.T):
            elapsed = i * follower_mpc.dt
            np.testing.assert_allclose(sample[:3], lead_state[:3] + elapsed * lead_state[3:6] - FOLLOW_OFFSET)
            np.testing.assert_array_equal(sample[3:6], lead_state[3:6])
            np.testing.assert_array_equal(sample[6:], np.zeros(6))

    def test_keyboard_waypoint_moves_lead_and_follower_tracks_it(self):
        from drone_control.keyboard_skydio import KeyboardLead
        from drone_control.mpc_skydio import FOLLOW_OFFSET, SkydioFormationSimulation

        simulation, controls = SkydioFormationSimulation(depth=False), KeyboardLead()
        start, _ = simulation.observe()
        for key in 'WWAE':
            controls.on_key(ord(key))
        with patch('drone_control.mpc_skydio.reference_for_horizon',
                   side_effect=AssertionError('keyboard mode requested the scripted path')):
            for _ in range(70):
                lead, follower = simulation.step(lead_reference=controls.reference)
        np.testing.assert_allclose(lead[:3], start[:3] + [1., 0.5, 0.25], atol=0.1)
        self.assertLess(np.linalg.norm(lead[:3] - follower[:3] - FOLLOW_OFFSET), 0.2)

    def test_keyboard_hold_cancels_the_queued_waypoint(self):
        from drone_control.keyboard_skydio import KeyboardLead

        controls = KeyboardLead()
        state = np.array([4., 1., 3., *([0.] * 9)])
        controls.on_key(ord('W'))
        self.assertAlmostEqual(controls.reference(state, 0.1, 5)[0, -1], 4.5)
        state[0] = 4.2
        controls.on_key(ord('H'))
        reference = controls.reference(state, 0.1, 3)
        np.testing.assert_array_equal(reference, np.repeat(state[:, None], 4, axis=1))

    def test_queued_horizontal_and_descent_commands_no_longer_abort(self):
        from drone_control.keyboard_skydio import KeyboardLead
        from drone_control.mpc_skydio import SkydioFormationSimulation

        simulation, controls = SkydioFormationSimulation(depth=False), KeyboardLead()
        start, _ = simulation.observe()
        for key in 'W' * 20 + 'Q' * 20:
            controls.on_key(ord(key))
        for _ in range(35):
            lead, _ = simulation.step(lead_reference=controls.reference)
        self.assertAlmostEqual(simulation.time, 3.5)
        self.assertGreater(lead[0], start[0] + 1.)
        self.assertLess(lead[2], start[2] - 0.5)

    def test_keyboard_recovery_enforces_thrust_after_infeasible_state(self):
        from drone_control.keyboard_skydio import KeyboardLead
        from drone_control.mpc_skydio import SkydioFormationSimulation
        from mpc.four_thrust import MPCSolveError

        simulation, controls = SkydioFormationSimulation(depth=False), KeyboardLead()
        plant = simulation.plant
        lead_dof = plant.model.body_dofadr[plant.lead.body_id]
        plant.data.qvel[lead_dof] = 5.0
        lead, _ = simulation.observe()
        mpc = simulation.controllers[0]
        reference = controls.reference(lead, mpc.dt, mpc.horizon)
        with self.assertRaises(MPCSolveError):
            mpc.command(lead, reference, plant.lead.hover_thrusts)

        simulation.step(lead_reference=controls.reference)
        self.assertAlmostEqual(simulation.time, mpc.dt)
        self.assertIn(0, simulation._recovering)
        thrust = plant.lead.validate_thrusts(simulation.last_thrusts[0])
        params = plant.lead.hover_model_parameters()
        self.assertLessEqual(abs(thrust.sum() - params['mass'] * params['gravity']),
                             params['mass'] * 3. + 2e-3)

    def test_formation_tracks_actual_lead(self):
        from drone_control.mpc_skydio import FOLLOW_OFFSET, SkydioFormationSimulation
        from mpc.four_thrust import target_trajectory

        simulation = SkydioFormationSimulation(depth=False)
        for _ in range(80):
            lead, follower = simulation.step()
        self.assertAlmostEqual(simulation.plant.data.time, simulation.time)
        position, _ = target_trajectory(simulation.time)
        self.assertLess(np.linalg.norm(lead[:3] - position[:, 0]), 0.2)
        self.assertLess(np.linalg.norm(lead[:3] - follower[:3] - FOLLOW_OFFSET), 0.2)
        self.assertLess(np.linalg.norm(lead[3:6] - follower[3:6]), 0.2)

    def test_follower_reference_comes_from_the_lidar_estimate(self):
        from drone_control.mpc_skydio import SkydioFormationSimulation

        simulation = SkydioFormationSimulation(depth=True, depth_seed=0)
        truth, _ = simulation.observe()
        lead_mpc, follower_mpc = simulation.controllers
        with patch.object(lead_mpc, 'command', return_value=simulation.last_thrusts[0]), \
                patch.object(follower_mpc, 'command', return_value=simulation.last_thrusts[1]) as follower:
            simulation.step()
        position, velocity = simulation.leader_estimate
        reference = follower.call_args.args[1]
        np.testing.assert_allclose(reference[:3, 0], position)
        np.testing.assert_allclose(reference[3:6, 0], velocity)
        np.testing.assert_allclose(velocity, truth[3:6])
        self.assertTrue(np.all(reference[3:6] == velocity[:, None]))
        np.testing.assert_array_equal(reference[6:], 0.)
        self.assertGreater(np.linalg.norm(position - truth[:3]), 1e-4)

    def test_teleop_follower_caps_velocity_before_extrapolating(self):
        from drone_control.mpc_skydio import follower_reference

        position = np.array([0., 0., 3.])
        velocity = np.array([2., -1., -2.])
        reference = follower_reference(position, velocity, 0.1, 2, teleop=True)
        expected_velocity = np.array([1., -0.5, -0.75])
        np.testing.assert_allclose(reference[3:6, 0], expected_velocity)
        np.testing.assert_allclose(reference[:3, -1], position + 0.2 * expected_velocity)
        np.testing.assert_array_equal(velocity, [2., -1., -2.])


class DualSenseMappingTests(unittest.TestCase):
    def test_stick_and_triggers_use_the_keyboard_speed_limits(self):
        from drone_control.ps5_skydio import stick_velocity

        np.testing.assert_allclose(stick_velocity(0, -1, 0, 0, False), [1.5, 0, 0])
        np.testing.assert_allclose(stick_velocity(-1, 0, 0, 0, False), [0, 1.5, 0])
        np.testing.assert_allclose(stick_velocity(0, 0, 0, 1, False)[2], 0.75)
        np.testing.assert_allclose(stick_velocity(0, 0, 1, 0, False)[2], -0.75)
        self.assertEqual(np.sum(np.abs(stick_velocity(1, -1, 0, 0, False)[:2])), 1.5)
        np.testing.assert_array_equal(stick_velocity(1, -1, 0, 1, True), np.zeros(3))
        np.testing.assert_array_equal(stick_velocity(0.01, -0.01, 0, 0, False), np.zeros(3))
        np.testing.assert_array_equal(stick_velocity(-0.009, 0.009, 0, 0, False), np.zeros(3))
        np.testing.assert_allclose(stick_velocity(0.02, -0.02, 0, 0, False),
                                   np.array([1.5, -1.5, 0]) * (0.01 / 0.99))

    def test_reference_advances_with_the_held_stick(self):
        from drone_control.ps5_skydio import GamepadLead

        class FixedPad:
            def read(self):
                return 0.0, -1.0, 0.0, 0.0, False

        state = np.array([4., 1., 3., *([0.] * 9)])
        reference = GamepadLead(FixedPad()).reference(state, 0.1, 4)
        np.testing.assert_allclose(reference[:3, -1], [4.6, 1.0, 3.0])
        np.testing.assert_allclose(reference[3:6, 0], [1.5, 0.0, 0.0])
        np.testing.assert_array_equal(reference[6:], np.zeros((6, 5)))

    def test_missing_controller_is_reported(self):
        import pygame
        from pygame._sdl2 import controller as sdl_controller

        from drone_control.ps5_skydio import PygameDualSense

        pygame.init()
        sdl_controller.init()
        connected = sdl_controller.get_count() > 0
        pygame.quit()
        if connected:
            pad = PygameDualSense()
            try:
                self.assertEqual(len(pad.read()), 5)
            finally:
                pad.close()
            return
        with self.assertRaises(RuntimeError) as caught:
            PygameDualSense()
        self.assertIn('No game controller', str(caught.exception))
