import unittest
from demo import run
from interfaces import State
from mpc.altitude import AltitudeMPC
from simulators.vertical import VerticalPlant


class TrackingTests(unittest.TestCase):
    def test_limits_both_directions(self):
        controller = AltitudeMPC()
        for sign in (-1, 1):
            self.assertAlmostEqual(controller.command(State(1, 0),
                                   [sign * 100.] * controller.horizon),
                                   sign * controller.limit, places=5)

    def test_both_vehicles_track_with_drag(self):
        errors, peak = run(VerticalPlant())
        self.assertLess(max(errors), 0.15)
        self.assertLessEqual(peak, 1.5 + 1e-8)
