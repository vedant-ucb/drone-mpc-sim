"""Controller selection, the four-thrust model, and no knowledge of the future."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


MODEL = (Path(__file__).resolve().parents[1]
         / 'third_party/mujoco_menagerie/skydio_x2/scene.xml')
HAS_BACKENDS = all(importlib.util.find_spec(m) for m in ('mujoco', 'casadi'))


class ForecastTests(unittest.TestCase):
    def test_straight_motion_is_extrapolated_exactly(self):
        from mpc.forecast import HistoryForecast

        forecast = HistoryForecast(0.1)
        velocity = np.array([1., -0.5, 0.2])
        for k in range(8):
            forecast.observe(velocity * 0.1 * k, velocity)
        expected = velocity[:, None] * (0.7 + 0.1 * np.arange(6))
        np.testing.assert_allclose(forecast.predict(5), expected, atol=1e-12)

    def test_observed_acceleration_bends_the_forecast(self):
        from mpc.forecast import HistoryForecast

        forecast = HistoryForecast(0.1)
        for k in range(6):
            forecast.observe([0., 0., 1.], [0.2 * k, 0., 0.])
        self.assertGreater(forecast.predict(10)[0, -1], 1.0 * 1.0)


@unittest.skipUnless(HAS_BACKENDS and MODEL.is_file(), 'CasADi, MuJoCo or Menagerie missing')
class PursuitTests(unittest.TestCase):
    def first_thrusts(self, evader, pursuer, **options):
        from drone_control.pursuit import PursuitSimulation

        simulation = PursuitSimulation(evader, pursuer, depth=False, **options)
        simulation.step()
        return simulation.last_thrusts

    def test_every_combination_commands_four_bounded_thrusts(self):
        from drone_control.pursuit import PURSUER_MODES, PursuitSimulation

        for evader in ('fixed', 'keyboard', 'mpc', 'mpc-reactive', 'game'):
            for pursuer in PURSUER_MODES:
                with self.subTest(evader=evader, pursuer=pursuer):
                    teleop = (lambda s, dt, n: np.repeat(s[:, None], n + 1, axis=1)) \
                        if evader == 'keyboard' else None
                    simulation = PursuitSimulation(evader, pursuer, teleop_reference=teleop,
                                                   depth_seed=0)
                    for _ in range(3):
                        simulation.step()
                    for vehicle, thrust in zip(simulation.vehicles, simulation.last_thrusts):
                        vehicle.validate_thrusts(thrust)
                    self.assertEqual(simulation.solve_failures, [0, 0])

    def test_pursuer_does_not_depend_on_the_evader_goal_or_controller(self):
        # A 'matched' game pursuer is told the evader's weights by design, so it is excluded.
        for pursuer, belief in (('position', 'matched'), ('mpc', 'matched'), ('game', 'estimated')):
            with self.subTest(pursuer=pursuer):
                _, towards = self.first_thrusts('mpc', pursuer, goal=(-6., -5., 2.), pursuer_belief=belief)
                _, away = self.first_thrusts('game', pursuer, goal=(20., 8., 5.), pursuer_belief=belief)
                np.testing.assert_allclose(towards, away, atol=1e-8)

    def test_evader_does_not_depend_on_the_pursuer_controller(self):
        for evader in ('mpc', 'mpc-reactive', 'game'):
            with self.subTest(evader=evader):
                commands = [self.first_thrusts(evader, p)[0] for p in ('position', 'mpc', 'game')]
                np.testing.assert_allclose(commands[0], commands[1], atol=1e-8)
                np.testing.assert_allclose(commands[0], commands[2], atol=1e-8)

    def test_opaque_beliefs_ignore_the_real_model_of_the_other_drone(self):
        for belief in ('mismatched', 'estimated'):
            with self.subTest(belief=belief):
                one = self.first_thrusts('mpc', 'game', evader_speed=2., pursuer_belief=belief)[1]
                two = self.first_thrusts('game', 'game', evader_speed=3.5, pursuer_belief=belief)[1]
                np.testing.assert_allclose(one, two, atol=1e-8)
                one = self.first_thrusts('game', 'position', pursuer_speed=3., evader_belief=belief)[0]
                two = self.first_thrusts('game', 'game', pursuer_speed=1.2, evader_belief=belief)[0]
                np.testing.assert_allclose(one, two, atol=1e-8)

    def test_estimator_weighs_hypotheses_from_observed_motion(self):
        from drone_control.pursuit import PursuitSimulation

        simulation = PursuitSimulation('fixed', 'game', pursuer_belief='estimated', depth=False)
        for _ in range(12):
            simulation.step()
        chaser = simulation.chaser
        self.assertAlmostEqual(chaser.probabilities.sum(), 1.)
        self.assertGreater(np.ptp(chaser.probabilities), 0.01)
        self.assertGreater(chaser.speed_estimate, chaser.SPEED_FLOOR)

    def test_pursuer_never_reads_the_scripted_path(self):
        from drone_control.pursuit import PursuitSimulation

        for pursuer in ('position', 'mpc', 'game'):
            with self.subTest(pursuer=pursuer):
                simulation = PursuitSimulation('fixed', pursuer, depth=False)
                lead = simulation.controllers[0]
                with patch('drone_control.pursuit.reference_for_horizon',
                           return_value=np.full((12, lead.horizon + 1), 123.)), \
                        patch.object(lead, 'command', return_value=simulation.last_thrusts[0]):
                    simulation.step()
                clean = self.first_thrusts('fixed', pursuer)[1]
                np.testing.assert_allclose(simulation.last_thrusts[1], clean, atol=1e-8)

    def test_planner_uses_the_four_thrust_model(self):
        from drone_control.skydio import SkydioThrustPlant
        from mpc.four_thrust import FourThrustMPC
        from mpc.thrust_planner import ThrustPlanner, Weights

        parameters = SkydioThrustPlant().hover_model_parameters()
        planner = ThrustPlanner(Weights(goal=1.), **parameters, v_max=2.)
        mpc = FourThrustMPC(**parameters)
        np.testing.assert_array_equal(planner.ad, mpc.ad)
        np.testing.assert_array_equal(planner.bd, mpc.bd)

    def test_position_control_settles_on_a_still_target(self):
        from drone_control.mpc_skydio import mpc_state
        from drone_control.position_control import PositionController
        from drone_control.skydio import SkydioThrustPlant

        plant = SkydioThrustPlant()
        plant.reset(com_position=np.array([0., 0., 1.]))
        controller = PositionController(**plant.hover_model_parameters())
        target = np.array([4., -2., 2.5])
        for _ in range(100):
            state = mpc_state(plant.observe(), plant.com_offset)
            plant.step(controller.command(state, target), substeps=10)
        state = mpc_state(plant.observe(), plant.com_offset)
        self.assertLess(np.linalg.norm(state[:3] - target), 0.1)
        self.assertLess(np.linalg.norm(state[3:6]), 0.1)

    def test_autonomous_evader_reaches_its_goal_past_a_position_pursuer(self):
        from drone_control.pursuit import PursuitSimulation

        for evader in ('mpc', 'game'):
            with self.subTest(evader=evader):
                simulation = PursuitSimulation(evader, 'position', depth_seed=0)
                while simulation.time < 15. and not simulation.done:
                    simulation.step()
                self.assertIsNotNone(simulation.goal_time)
                self.assertIsNone(simulation.capture_time)

    def test_capture_between_samples_is_counted(self):
        from drone_control.pursuit import closest_approach

        self.assertAlmostEqual(closest_approach(np.array([-1., 0.1, 0.]),
                                                np.array([1., 0.1, 0.])), 0.1)


if __name__ == '__main__':
    unittest.main()
