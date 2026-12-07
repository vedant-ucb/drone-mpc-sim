"""Forecast the other drone from what has been observed up to now.

Nothing here accepts a planned path, a reference or a motor command of the other
vehicle: the only inputs are present and past positions and velocities.
"""
from collections import deque

import numpy as np


class HistoryForecast:
    """Fit an acceleration to recent velocities and let it die out over the horizon.

    A straight line is recovered exactly, and a turning or climbing drone is
    predicted to keep curving for about ``decay`` seconds.
    """

    def __init__(self, dt, window=6, decay=0.8, max_acceleration=4.0):
        self.dt, self.decay, self.max_acceleration = dt, decay, max_acceleration
        self._velocities = deque(maxlen=window)
        self._position = None

    def observe(self, position, velocity):
        """Record one sample, taken ``dt`` after the previous one."""
        self._position = np.array(position, dtype=float)
        self._velocities.append(np.array(velocity, dtype=float))

    def _acceleration(self):
        if len(self._velocities) < 3:
            return np.zeros(3)
        times = self.dt * np.arange(len(self._velocities))
        times -= times.mean()
        slope = times @ np.array(self._velocities) / (times @ times)
        return slope / max(1., np.linalg.norm(slope) / self.max_acceleration)

    def predict(self, horizon):
        """Return 3 x (horizon + 1) positions, starting at the latest observation."""
        if self._position is None:
            raise RuntimeError('observe() must be called before predict()')
        t = self.dt * np.arange(horizon + 1)
        velocity = self._velocities[-1]
        curve = self.decay * (t - self.decay * (1. - np.exp(-t / self.decay)))
        return (self._position[:, None] + velocity[:, None] * t
                + self._acceleration()[:, None] * curve)
