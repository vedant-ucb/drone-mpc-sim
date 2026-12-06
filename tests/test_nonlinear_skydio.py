"""The nonlinear planner uses the notebook rigid-body thrust model."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


MODEL = (Path(__file__).resolve().parents[1]
         / 'third_party/mujoco_menagerie/skydio_x2/scene.xml')
HAS_BACKENDS = all(importlib.util.find_spec(m) for m in ('mujoco', 'casadi'))


@unittest.skipUnless(HAS_BACKENDS and MODEL.is_file(), 'CasADi, MuJoCo or Menagerie missing')
class NonlinearModelTests(unittest.TestCase):
    def test_tilted_hover_thrust_accelerates_along_the_body_axis(self):
        from drone_control.skydio import SkydioThrustPlant
        from mpc.four_thrust_nonlinear import rigid_body_derivative

        plant = SkydioThrustPlant()
        parameters = plant.hover_model_parameters()
        pitch = 0.1
        state = np.zeros(12)
        state[7] = pitch
        derivative = np.asarray(
            rigid_body_derivative(**{key: parameters[key] for key in ('mass', 'inertia', 'allocation', 'gravity')})(
                state, plant.hover_thrusts),
            dtype=float,
        ).reshape(12)
        gravity = parameters['gravity']
        np.testing.assert_allclose(derivative[3], gravity * np.sin(pitch), atol=1e-9)
        np.testing.assert_allclose(derivative[4], 0., atol=1e-9)
        np.testing.assert_allclose(derivative[5], gravity * (np.cos(pitch) - 1.), atol=1e-9)
        self.assertLess(derivative[5], -0.01)

    def test_gyroscopic_term_appears_for_a_non_principal_rate(self):
        from mpc.four_thrust_nonlinear import rigid_body_derivative

        inertia = np.diag([0.03, 0.04, 0.05])
        mass, gravity = 1.5, 9.81
        allocation = np.eye(4)
        thrust = np.array([mass * gravity, 0., 0., 0.])
        rates = np.array([0.2, -0.3, 0.4])
        state = np.zeros(12)
        state[9:12] = rates
        derivative = np.asarray(
            rigid_body_derivative(mass, inertia, allocation, gravity)(state, thrust),
            dtype=float,
        ).reshape(12)
        expected = np.linalg.solve(inertia, -np.cross(rates, inertia @ rates))
        np.testing.assert_allclose(derivative[9:12], expected, atol=1e-9)

    def test_hover_command_stays_at_hover(self):
        from drone_control.skydio import SkydioThrustPlant
        from mpc.four_thrust_nonlinear import NonlinearFourThrustMPC

        plant = SkydioThrustPlant()
        controller = NonlinearFourThrustMPC(**plant.hover_model_parameters(), horizon=4, substeps=2)
        state = np.array([0., -2., 1., *([0.] * 9)])
        reference = np.repeat(state[:, None], controller.horizon + 1, axis=1)
        thrust = controller.command(state, reference, plant.hover_thrusts)
        np.testing.assert_allclose(thrust, plant.hover_thrusts, atol=1e-3)

    def test_keyboard_waypoint_uses_the_nonlinear_planner(self):
        from drone_control.keyboard_skydio import KeyboardLead
        from drone_control.mpc_skydio import SkydioFormationSimulation
        from drone_control.nonlinear_skydio import nonlinear_controller

        simulation = SkydioFormationSimulation(nonlinear_controller, depth=False)
        self.assertEqual(simulation.controllers[0].horizon, 12)
        self.assertEqual(simulation.controllers[0].substeps, 2)
        controls = KeyboardLead()
        controls.on_key(ord('W'))
        start_lead, start_follower = simulation.observe()
        for _ in range(8):
            lead, follower = simulation.step(lead_reference=controls.reference)
        self.assertGreater(lead[0], start_lead[0] + 0.05)
        self.assertGreater(follower[0], start_follower[0])
        self.assertTrue(np.isfinite(lead).all())
        self.assertTrue(np.isfinite(follower).all())
