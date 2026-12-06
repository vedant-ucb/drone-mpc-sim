"""Estimate the lead from a depth camera mounted on the follower.

The sensor is an Intel RealSense D435, looking along the follower's body +x
axis. Ahn, Chae, Noh, Nam, and Hong (International Conference on Ubiquitous
Robots, 2019) measured its random error as Gaussian and fit the head-on axial
standard deviation, in meters, as

    sigma_z = 0.001 + 0.0007 z + 0.004 z^2

where z is the depth along the optical axis. Their incidence-angle term is
omitted: the lead is not the flat wall used in that fit. The measured point
is the camera ray scaled by the noisy depth, so the position error lies along
the ray. A depth camera does not measure velocity. The constant-velocity
Kalman filter estimates it.
"""
import numpy as np
from scipy.spatial.transform import Rotation


AXIAL_C0 = 0.001  # m, Ahn et al. 2019 head-on axial fit.
AXIAL_C1 = 0.0007  # dimensionless.
AXIAL_C2 = 0.004  # 1/m.
MIN_DEPTH = 0.105  # m, D435 minimum depth at its maximum resolution.
HORIZONTAL_FOV = np.deg2rad(87.0)  # D435 depth field of view.
VERTICAL_FOV = np.deg2rad(58.0)
ACCEL_SIGMA = 3.0  # m/s^2, the collective specific-force limit m(g±3)/m.
VELOCITY_PRIOR_SIGMA = 5.0  # m/s, uninformative until the second frame.


def axial_sigma(depth):
    """Head-on axial standard deviation, in meters, at depth z."""
    return AXIAL_C0 + AXIAL_C1 * depth + AXIAL_C2 * depth**2


def depth_covariance(relative, sigma):
    """Covariance of a point whose noisy coordinate is the depth along its ray."""
    depth = float(relative[0])
    ray = np.asarray(relative, dtype=float) / depth
    covariance = (sigma**2) * np.outer(ray, ray)
    return 0.5 * (covariance + covariance.T) + 1e-8 * np.eye(3)


def _in_view(relative):
    depth = float(relative[0])
    if depth < MIN_DEPTH:
        return False
    azimuth = np.arctan2(relative[1], depth)
    elevation = np.arctan2(relative[2], np.hypot(depth, relative[1]))
    return abs(azimuth) <= HORIZONTAL_FOV / 2.0 and abs(elevation) <= VERTICAL_FOV / 2.0


def _process_noise(dt):
    """Discrete white-noise acceleration on each world axis."""
    variance = ACCEL_SIGMA**2
    block = variance * np.array([[dt**4 / 4.0, dt**3 / 2.0],
                                 [dt**3 / 2.0, dt**2]])
    noise = np.zeros((6, 6))
    for axis in range(3):
        noise[np.ix_((axis, axis + 3), (axis, axis + 3))] = block
    return noise


class LeadDepthTracker:
    """Constant-velocity track of the lead, updated from the follower's depth camera."""

    def __init__(self, dt, seed=None):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Depth updates require a positive period')
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self._transition = np.eye(6)
        self._transition[:3, 3:] = self.dt * np.eye(3)
        self._process_noise = _process_noise(self.dt)
        self._state = None
        self._covariance = None

    def update(self, follower_position, follower_rotation, lead_position):
        """Sense the true lead position and return its estimated position and velocity.

        Returns None when the lead has never been inside the camera's field of
        view. After the first detection, a hidden lead is coasted at constant velocity.
        """
        rotation = (follower_rotation if isinstance(follower_rotation, Rotation)
                    else Rotation.from_matrix(follower_rotation))
        follower_position = np.asarray(follower_position, dtype=float)
        lead_position = np.asarray(lead_position, dtype=float)
        relative = rotation.inv().apply(lead_position - follower_position)
        sensed = self._measure(relative)
        if sensed is None:
            if self._state is None:
                return None
            self._predict()
            return self._state[:3].copy(), self._state[3:].copy()
        measured, covariance = sensed
        world = follower_position + rotation.apply(measured)
        axes = rotation.as_matrix()
        world_covariance = axes @ covariance @ axes.T
        self._assimilate(world, 0.5 * (world_covariance + world_covariance.T))
        return self._state[:3].copy(), self._state[3:].copy()

    def _measure(self, relative):
        if not _in_view(relative):
            return None
        depth = float(relative[0])
        sigma = axial_sigma(depth)
        measured_depth = max(depth + float(self.rng.normal(0.0, sigma)), MIN_DEPTH)
        point = np.asarray(relative, dtype=float) * (measured_depth / depth)
        return point, depth_covariance(point, axial_sigma(measured_depth))

    def _predict(self):
        self._state = self._transition @ self._state
        self._covariance = (self._transition @ self._covariance @ self._transition.T
                            + self._process_noise)
        self._covariance = 0.5 * (self._covariance + self._covariance.T)

    def _assimilate(self, measurement, covariance):
        if self._state is None:
            self._state = np.concatenate((measurement, np.zeros(3)))
            self._covariance = np.zeros((6, 6))
            self._covariance[:3, :3] = covariance
            self._covariance[3:, 3:] = np.eye(3) * VELOCITY_PRIOR_SIGMA**2
            return
        self._predict()
        innovation = self._covariance[:3, :3] + covariance
        gain = np.linalg.solve(innovation, self._covariance[:, :3].T).T
        self._state = self._state + gain @ (measurement - self._state[:3])
        observation = np.zeros((3, 6))
        observation[:, :3] = np.eye(3)
        reduced = np.eye(6) - gain @ observation
        self._covariance = reduced @ self._covariance @ reduced.T + gain @ covariance @ gain.T
        self._covariance = 0.5 * (self._covariance + self._covariance.T)
