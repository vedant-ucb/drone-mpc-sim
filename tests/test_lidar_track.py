"""Lidar noise stays in range and angle, and the track follows a moving lead."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from drone_control.lidar_track import (
    AZIMUTH_SIGMA, ELEVATION_SIGMA, RANGE_SIGMA, LeadLidarTracker,
    converted_covariance, spherical_to_cartesian,
)


class LidarMeasurementTests(unittest.TestCase):
    def test_level_detection_splits_range_noise_from_cross_range_noise(self):
        distance = 10.0
        covariance = converted_covariance(distance, 0.0, 0.0)
        np.testing.assert_allclose(covariance[0, 0], RANGE_SIGMA**2, atol=1e-8)
        np.testing.assert_allclose(covariance[1, 1], (distance * AZIMUTH_SIGMA)**2, atol=1e-8)
        np.testing.assert_allclose(covariance[2, 2], (distance * ELEVATION_SIGMA)**2, atol=1e-8)
        self.assertGreater(covariance[2, 2], covariance[1, 1])

    def test_cross_range_variance_grows_with_range(self):
        azimuth, elevation = 0.4, -0.2

        def cross_range(distance):
            covariance = converted_covariance(distance, azimuth, elevation)
            radial = spherical_to_cartesian(1.0, azimuth, elevation)
            return np.trace(covariance) - radial @ covariance @ radial

        self.assertGreater(cross_range(20.0), 50. * cross_range(2.0))

    def test_zero_noise_measurement_returns_the_true_offset(self):
        class SilentRng:
            def normal(self, loc=0.0, scale=1.0, size=None):
                return 0.0 if size is None else np.zeros(size)

        tracker = LeadLidarTracker(0.1, seed=0)
        tracker.rng = SilentRng()
        relative = np.array([8.0, -2.0, 1.5])
        measured, _ = tracker._measure(relative)
        np.testing.assert_allclose(measured, relative, atol=1e-12)

    def test_filter_recovers_a_constant_velocity(self):
        dt = 0.1
        tracker = LeadLidarTracker(dt, seed=1)
        rotation = Rotation.identity()
        velocity = np.array([0.8, -0.2, 0.1])
        position = np.array([6.0, 1.0, 2.0])
        errors = []
        for _ in range(40):
            estimate, speed = tracker.update(np.zeros(3), rotation, position)
            errors.append(np.concatenate((estimate - position, speed - velocity)))
            position = position + dt * velocity
        settled = np.array(errors[15:])
        position_rms = np.sqrt(np.mean(np.sum(settled[:, :3]**2, axis=1)))
        velocity_rms = np.sqrt(np.mean(np.sum(settled[:, 3:]**2, axis=1)))
        self.assertLess(position_rms, 0.15)
        self.assertLess(velocity_rms, 0.4)

    def test_round_trip_of_the_spherical_map(self):
        point = spherical_to_cartesian(4.0, 0.3, -0.2)
        self.assertAlmostEqual(np.linalg.norm(point), 4.0)
        self.assertAlmostEqual(np.arctan2(point[1], point[0]), 0.3)
        self.assertAlmostEqual(np.arctan2(point[2], np.hypot(point[0], point[1])), -0.2)
