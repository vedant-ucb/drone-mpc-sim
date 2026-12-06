"""Depth noise follows the D435 axial fit, and the track follows a moving lead."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from drone_control.depth_track import (
    MIN_DEPTH, LeadDepthTracker, axial_sigma, depth_covariance,
)


class DepthMeasurementTests(unittest.TestCase):
    def test_axial_sigma_matches_the_published_polynomial(self):
        self.assertAlmostEqual(axial_sigma(2.0), 0.001 + 0.0007 * 2.0 + 0.004 * 4.0)
        self.assertGreater(axial_sigma(10.0), 15.0 * axial_sigma(2.0))

    def test_on_axis_error_lies_on_the_camera_axis(self):
        depth = 5.0
        covariance = depth_covariance(np.array([depth, 0.0, 0.0]), axial_sigma(depth))
        np.testing.assert_allclose(covariance[0, 0], axial_sigma(depth)**2, atol=1e-8)
        np.testing.assert_allclose(covariance[1, 1], 1e-8, atol=1e-12)
        np.testing.assert_allclose(covariance[2, 2], 1e-8, atol=1e-12)

    def test_zero_noise_measurement_returns_the_true_offset(self):
        class SilentRng:
            def normal(self, loc=0.0, scale=1.0, size=None):
                return 0.0 if size is None else np.zeros(size)

        tracker = LeadDepthTracker(0.1, seed=0)
        tracker.rng = SilentRng()
        relative = np.array([4.0, 0.3, -0.2])
        measured, _ = tracker._measure(relative)
        np.testing.assert_allclose(measured, relative, atol=1e-12)

    def test_lead_outside_the_field_of_view_is_not_measured(self):
        tracker = LeadDepthTracker(0.1, seed=0)
        identity = Rotation.identity()
        self.assertIsNone(tracker.update(np.zeros(3), identity, np.array([-2.0, 0.0, 0.0])))
        self.assertIsNone(tracker.update(np.zeros(3), identity, np.array([MIN_DEPTH / 2, 0.0, 0.0])))
        self.assertIsNone(tracker.update(np.zeros(3), identity, np.array([1.0, 3.0, 0.0])))
        self.assertIsNone(tracker._state)

    def test_filter_recovers_a_constant_velocity(self):
        dt = 0.1
        tracker = LeadDepthTracker(dt, seed=1)
        rotation = Rotation.identity()
        velocity = np.array([0.4, 0.0, 0.0])
        position = np.array([4.0, 0.0, 0.0])
        errors = []
        for _ in range(40):
            estimate, speed = tracker.update(np.zeros(3), rotation, position)
            errors.append(np.concatenate((estimate - position, speed - velocity)))
            position = position + dt * velocity
        settled = np.array(errors[15:])
        position_rms = np.sqrt(np.mean(np.sum(settled[:, :3]**2, axis=1)))
        velocity_rms = np.sqrt(np.mean(np.sum(settled[:, 3:]**2, axis=1)))
        self.assertLess(position_rms, 0.25)
        self.assertLess(velocity_rms, 0.6)
