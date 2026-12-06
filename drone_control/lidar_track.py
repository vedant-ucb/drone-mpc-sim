"""Estimate the lead from a lidar mounted on the follower.

The sensor is a Velodyne VLP-16: ±3 cm typical range accuracy, 0.2° horizontal
resolution at a 10 Hz spin, and 2° vertical channels (VLP-16 User Manual).
A small vehicle fills about one vertical channel, so that channel is treated
as a uniform bin and its standard deviation is 2°/sqrt(12). Razlaw, Quenzel,
and Behnke (ICRA 2019) track small objects in this sparse VLP-16 scan with one
constant-velocity Kalman filter per target. The state is position and velocity
because a spinning lidar does not measure speed.

Noise is applied in range, azimuth, and elevation. The Cartesian update uses
the converted covariance J R_spherical J^T. That is the converted-measurement
Kalman filter of Lerro and Bar-Shalom (IEEE TAES, 1993): cross-range variance
grows with range, and the along-beam variance does not. Their multiplicative
debias is left out. At these angle variances it would move a detection at 20 m
by about a millimeter.
"""
import numpy as np
from scipy.spatial.transform import Rotation


RANGE_SIGMA = 0.03  # m, VLP-16 typical range accuracy.
AZIMUTH_SIGMA = np.deg2rad(0.2)  # rad, horizontal resolution at 10 Hz.
ELEVATION_SIGMA = np.deg2rad(2.0) / np.sqrt(12)  # rad, one vertical channel.
ACCEL_SIGMA = 3.0  # m/s^2, the collective specific-force limit m(g±3)/m.
VELOCITY_PRIOR_SIGMA = 5.0  # m/s, uninformative until the second scan.
MIN_RANGE = 1e-4  # m, below this the bearing of the detection is undefined.


def spherical_to_cartesian(range_m, azimuth, elevation):
    """Map range, azimuth, and elevation to a body-frame offset.

    Azimuth is from body +x toward body +y. Elevation is from the body xy
    plane toward body +z.
    """
    horizontal = range_m * np.cos(elevation)
    return np.array([
        horizontal * np.cos(azimuth),
        horizontal * np.sin(azimuth),
        range_m * np.sin(elevation),
    ])


def converted_covariance(range_m, azimuth, elevation):
    """Cartesian covariance of a spherical Gaussian, in the body frame."""
    horizontal = range_m * np.cos(elevation)
    radial_xy = np.cos(elevation)
    jacobian = np.array([
        [radial_xy * np.cos(azimuth), -horizontal * np.sin(azimuth),
         -range_m * np.sin(elevation) * np.cos(azimuth)],
        [radial_xy * np.sin(azimuth), horizontal * np.cos(azimuth),
         -range_m * np.sin(elevation) * np.sin(azimuth)],
        [np.sin(elevation), 0.0, range_m * np.cos(elevation)],
    ])
    spherical = np.diag([RANGE_SIGMA**2, AZIMUTH_SIGMA**2, ELEVATION_SIGMA**2])
    cartesian = jacobian @ spherical @ jacobian.T
    return 0.5 * (cartesian + cartesian.T) + 1e-8 * np.eye(3)


def _process_noise(dt):
    """Discrete white-noise acceleration on each world axis."""
    variance = ACCEL_SIGMA**2
    block = variance * np.array([[dt**4 / 4.0, dt**3 / 2.0],
                                 [dt**3 / 2.0, dt**2]])
    noise = np.zeros((6, 6))
    for axis in range(3):
        noise[np.ix_((axis, axis + 3), (axis, axis + 3))] = block
    return noise


class LeadLidarTracker:
    """Constant-velocity track of the lead, updated from the follower's lidar."""

    def __init__(self, dt, seed=None):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Lidar updates require a positive period')
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self._transition = np.eye(6)
        self._transition[:3, 3:] = self.dt * np.eye(3)
        self._process_noise = _process_noise(self.dt)
        self._state = None
        self._covariance = None

    def update(self, follower_position, follower_rotation, lead_position):
        """Sense the true lead position and return its estimated position and velocity."""
        rotation = (follower_rotation if isinstance(follower_rotation, Rotation)
                    else Rotation.from_matrix(follower_rotation))
        follower_position = np.asarray(follower_position, dtype=float)
        lead_position = np.asarray(lead_position, dtype=float)
        relative = rotation.inv().apply(lead_position - follower_position)
        measured, covariance = self._measure(relative)
        world = follower_position + rotation.apply(measured)
        axes = rotation.as_matrix()
        world_covariance = axes @ covariance @ axes.T
        self._assimilate(world, 0.5 * (world_covariance + world_covariance.T))
        return self._state[:3].copy(), self._state[3:].copy()

    def _measure(self, relative):
        distance = float(np.linalg.norm(relative))
        if distance < MIN_RANGE:
            noise = self.rng.normal(0.0, RANGE_SIGMA, size=3)
            return relative + noise, np.eye(3) * RANGE_SIGMA**2
        azimuth = np.arctan2(relative[1], relative[0])
        elevation = np.arctan2(relative[2], np.hypot(relative[0], relative[1]))
        measured_range = max(distance + self.rng.normal(0.0, RANGE_SIGMA), 0.0)
        measured_azimuth = azimuth + self.rng.normal(0.0, AZIMUTH_SIGMA)
        measured_elevation = elevation + self.rng.normal(0.0, ELEVATION_SIGMA)
        point = spherical_to_cartesian(measured_range, measured_azimuth, measured_elevation)
        return point, converted_covariance(measured_range, measured_azimuth, measured_elevation)

    def _assimilate(self, measurement, covariance):
        if self._state is None:
            self._state = np.concatenate((measurement, np.zeros(3)))
            self._covariance = np.zeros((6, 6))
            self._covariance[:3, :3] = covariance
            self._covariance[3:, 3:] = np.eye(3) * VELOCITY_PRIOR_SIGMA**2
            return
        self._state = self._transition @ self._state
        predicted = self._transition @ self._covariance @ self._transition.T + self._process_noise
        innovation = predicted[:3, :3] + covariance
        gain = np.linalg.solve(innovation, predicted[:, :3].T).T
        self._state = self._state + gain @ (measurement - self._state[:3])
        observation = np.zeros((3, 6))
        observation[:, :3] = np.eye(3)
        reduced = np.eye(6) - gain @ observation
        self._covariance = reduced @ predicted @ reduced.T + gain @ covariance @ gain.T
        self._covariance = 0.5 * (self._covariance + self._covariance.T)
