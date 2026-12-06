"""Add RealSense depth noise to the true lead state.

The follower always receives the lead's ground-truth position and velocity.
Position is then shifted along the line from the follower to the lead. The
shift is Gaussian, with the head-on axial standard deviation measured by Ahn,
Chae, Noh, Nam, and Hong (International Conference on Ubiquitous Robots, 2019):

    sigma_z = 0.001 + 0.0007 z + 0.004 z^2

where z is the distance between the two centers of mass, in meters. Their
incidence-angle term is omitted: the lead is not the flat wall used in that
fit. The camera field of view is not applied, so a lead beside or behind the
follower is still tracked. Velocity is left at the ground-truth value.
"""
import numpy as np


AXIAL_C0 = 0.001  # m, Ahn et al. 2019 head-on axial fit.
AXIAL_C1 = 0.0007  # dimensionless.
AXIAL_C2 = 0.004  # 1/m.
MIN_SEPARATION = 1e-9  # m, below this the line of sight is undefined.


def axial_sigma(depth):
    """Head-on axial standard deviation, in meters, at distance z."""
    return AXIAL_C0 + AXIAL_C1 * depth + AXIAL_C2 * depth**2


class LeadDepthTracker:
    """Ground-truth lead state with RealSense depth noise on position."""

    def __init__(self, dt, seed=None):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Depth updates require a positive period')
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)

    def update(self, follower_position, follower_rotation, lead_position, lead_velocity):
        """Return the true lead velocity and its position plus depth noise."""
        del follower_rotation  # The line of sight is the vector between the drones.
        follower_position = np.asarray(follower_position, dtype=float)
        lead_position = np.asarray(lead_position, dtype=float)
        lead_velocity = np.asarray(lead_velocity, dtype=float)
        offset = lead_position - follower_position
        return follower_position + self._measure(offset), lead_velocity.copy()

    def _measure(self, relative):
        distance = float(np.linalg.norm(relative))
        sigma = axial_sigma(distance)
        shift = float(self.rng.normal(0.0, sigma))
        if distance < MIN_SEPARATION:
            direction = np.array([1.0, 0.0, 0.0])
        else:
            direction = np.asarray(relative, dtype=float) / distance
        return np.asarray(relative, dtype=float) + direction * shift
