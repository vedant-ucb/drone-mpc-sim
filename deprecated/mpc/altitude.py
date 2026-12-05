"""Receding-horizon altitude tracking with box-constrained accelerations."""
import numpy as np
from scipy.optimize import lsq_linear

from interfaces import State


class AltitudeMPC:
    def __init__(self, dt=0.1, horizon=15, limit=1.5):
        if dt <= 0 or horizon < 1 or limit <= 0:
            raise ValueError("dt, horizon and acceleration limit must be positive")
        self.dt, self.horizon, self.limit = dt, horizon, limit
        self.times = dt * np.arange(1, horizon + 1)
        delay = np.arange(horizon)[:, None] - np.arange(horizon)
        # Exact constant-acceleration discretization. Penalize height error,
        # vertical speed, and control effort across the full horizon.
        position_map = dt**2 * np.maximum(delay + 0.5, 0)
        speed_map = dt * (delay >= 0)
        self.design = np.vstack([position_map, 0.3 * speed_map,
                                 0.12 * np.eye(horizon)])

    def command(self, state: State, heights: list[float]) -> float:
        reference = np.asarray(heights, dtype=float)
        if reference.shape != (self.horizon,) or not np.all(np.isfinite(reference)):
            raise ValueError("Provide one finite height for every prediction step")
        target = np.concatenate([reference - state.height - self.times * state.speed,
                                 np.full(self.horizon, -0.3 * state.speed),
                                 np.zeros(self.horizon)])
        solution = lsq_linear(self.design, target, bounds=(-self.limit, self.limit))
        if not solution.success:
            raise RuntimeError(solution.message)
        return float(solution.x[0])
