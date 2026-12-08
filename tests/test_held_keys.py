"""Hold-to-accelerate teleop: ramp, brake, and flight in MuJoCo."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


MODEL = (Path(__file__).resolve().parents[1]
         / 'third_party/mujoco_menagerie/skydio_x2/scene.xml')
HAS_BACKENDS = all(importlib.util.find_spec(m) for m in ('mujoco', 'casadi'))


class HeldKeyTests(unittest.TestCase):
    def test_speed_ramps_to_the_cap_and_brakes_to_zero(self):
        from drone_control.held_keys import HeldKeyboardLead

        held = {'forward'}
        controls = HeldKeyboardLead(lambda: held)
        state = np.array([0., 0., 2.] + [0.] * 9)
        speeds = [controls.reference(state, 0.1, 3)[3, 0] for _ in range(15)]
        self.assertAlmostEqual(speeds[0], 0.3)
        self.assertAlmostEqual(speeds[-1], 3.0)
        held.clear()
        for _ in range(7):
            reference = controls.reference(state, 0.1, 3)
        np.testing.assert_array_equal(reference[3:6], 0.)

    @unittest.skipUnless(HAS_BACKENDS and MODEL.is_file(), 'CasADi, MuJoCo or Menagerie missing')
    def test_drone_speeds_up_while_held_and_stops_after_release(self):
        from drone_control.held_keys import HeldKeyboardLead
        from drone_control.pursuit import PursuitSimulation

        held = set()
        controls = HeldKeyboardLead(lambda: held)
        simulation = PursuitSimulation('keyboard', 'mpc', teleop_reference=controls.reference,
                                       depth_seed=0)

        # Park the follower: it flies onto the lead and would bump it.
        simulation._pursuer_thrust = lambda own, other: simulation.vehicles[1].hover_thrusts

        def fly(keys, ticks):
            held.clear()
            held.update(keys)
            for _ in range(ticks):
                lead, _ = simulation.step()
            return lead

        speeds = [fly({'forward'}, 1)[3] for _ in range(30)]
        self.assertGreater(speeds[-1], 2.5)
        self.assertLess(max(speeds), 3.4)
        self.assertLess(fly({'back'}, 30)[3], -2.5)
        fly({'left', 'up'}, 20)
        stopped = fly(set(), 40)
        self.assertLess(np.linalg.norm(stopped[3:6]), 0.2)
        self.assertLess(np.linalg.norm(fly(set(), 10)[:3] - stopped[:3]), 0.1)


if __name__ == '__main__':
    unittest.main()
