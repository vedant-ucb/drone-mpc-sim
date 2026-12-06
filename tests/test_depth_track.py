"""Depth noise follows the D435 axial fit and is added to the true lead state."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from drone_control.depth_track import LeadDepthTracker, axial_sigma


class DepthMeasurementTests(unittest.TestCase):
    def test_axial_sigma_matches_the_published_polynomial(self):
        self.assertAlmostEqual(axial_sigma(2.0), 0.001 + 0.0007 * 2.0 + 0.004 * 4.0)
        self.assertGreater(axial_sigma(10.0), 15.0 * axial_sigma(2.0))

    def test_zero_noise_measurement_returns_the_true_offset(self):
        class SilentRng:
            def normal(self, loc=0.0, scale=1.0, size=None):
                return 0.0 if size is None else np.zeros(size)

        tracker = LeadDepthTracker(0.1, seed=0)
        tracker.rng = SilentRng()
        relative = np.array([4.0, 0.3, -0.2])
        np.testing.assert_allclose(tracker._measure(relative), relative, atol=1e-12)

    def test_position_error_lies_on_the_line_of_sight(self):
        tracker = LeadDepthTracker(0.1, seed=2)
        relative = np.array([-2.0, 0.5, 1.0])
        measured = tracker._measure(relative)
        error = measured - relative
        direction = relative / np.linalg.norm(relative)
        np.testing.assert_allclose(error, np.dot(error, direction) * direction, atol=1e-12)

    def test_lead_behind_the_follower_is_still_measured(self):
        tracker = LeadDepthTracker(0.1, seed=0)
        identity = Rotation.identity()
        lead = np.array([-2.0, 0.4, 0.2])
        velocity = np.array([0.3, -0.1, 0.0])
        position, speed = tracker.update(np.zeros(3), identity, lead, velocity)
        self.assertLess(np.linalg.norm(position - lead), 1.0)
        np.testing.assert_allclose(speed, velocity)

    def test_velocity_stays_at_the_ground_truth_value(self):
        dt = 0.1
        tracker = LeadDepthTracker(dt, seed=1)
        rotation = Rotation.identity()
        velocity = np.array([0.4, 0.0, 0.0])
        position = np.array([4.0, 0.0, 0.0])
        for _ in range(20):
            estimate, speed = tracker.update(np.zeros(3), rotation, position, velocity)
            np.testing.assert_allclose(speed, velocity)
            self.assertLess(abs(np.linalg.norm(estimate - position)), 2.0)
            position = position + dt * velocity
