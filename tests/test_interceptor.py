import unittest

import numpy as np

try:
    from mpc.interceptor import G, model, simulate
except ImportError:  # casadi not installed
    simulate = None


@unittest.skipIf(simulate is None, 'casadi not installed')
class InterceptorTests(unittest.TestCase):
    def test_roll_pitch_coupling(self):
        Ad, Bd = model()
        pitch = Bd @ [0., np.deg2rad(5.), 0.]
        roll = Bd @ [np.deg2rad(5.), 0., 0.]
        self.assertGreater(pitch[3], 0)            # +pitch -> +x
        self.assertLess(abs(pitch[4]), 1e-10)
        self.assertLess(roll[4], 0)                # +roll -> -y
        self.assertLess(abs(roll[3]), 1e-10)

    def test_rendezvous_within_limits(self):
        r = simulate()
        p = r['planner']
        self.assertIsNotNone(r['rendezvous_time'])
        self.assertLessEqual(r['speed'].max(), p.v_max + 1e-2)
        self.assertLessEqual(np.abs(r['u'][:2]).max(), p.max_tilt + 1e-3)
        self.assertLessEqual(np.abs(r['u'][2]).max(), p.thrust_max + 1e-3)
        self.assertGreaterEqual(r['x'][2].min(), 0.25 - 1e-2)
