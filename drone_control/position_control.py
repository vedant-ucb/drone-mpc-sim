"""Simple position control: fly toward where the other drone is right now.

A fixed LQR gain on the 12-state four-thrust hover model. There is no horizon and
no forecast; only the target's present position is used.
"""
import numpy as np
from scipy.linalg import solve_discrete_are

from mpc.four_thrust import ALTITUDE_BOUNDS, hover_dynamics

STATE_WEIGHT = np.diag([4., 4., 6., 2., 2., 3., 1., 1., 4., 0.1, 0.1, 0.2])
THRUST_WEIGHT = np.eye(4)
MAX_STEP = 1.5  # m: farther targets are approached at a bounded rate.


class PositionController:
    def __init__(self, *, mass, inertia, allocation, bounds, gravity, dt=0.1):
        allocation = np.asarray(allocation, dtype=float)
        self._limits = np.array(bounds, dtype=float, copy=True)
        self.hover = np.linalg.solve(allocation, [mass * gravity, 0., 0., 0.])
        self._collective = mass * (gravity - 3.), mass * (gravity + 3.)
        ad, bd = hover_dynamics(mass, np.asarray(inertia, dtype=float), allocation, gravity, dt)
        cost = solve_discrete_are(ad, bd, STATE_WEIGHT, THRUST_WEIGHT)
        self.gain = np.linalg.solve(THRUST_WEIGHT + bd.T @ cost @ bd, bd.T @ cost @ ad)

    def command(self, state, target_position):
        target = np.array(target_position, dtype=float)
        target[2] = np.clip(target[2], *ALTITUDE_BOUNDS)
        offset = target - state[:3]
        offset /= max(1., np.linalg.norm(offset) / MAX_STEP)
        error = np.array(state, dtype=float)
        error[:3] = -offset
        deviation = -self.gain @ error
        # Keep total thrust in the same band as the MPC controllers.
        total = self.hover.sum() + deviation.sum()
        deviation += (np.clip(total, *self._collective) - total) / 4.
        return np.clip(self.hover + deviation, *self._limits.T)
