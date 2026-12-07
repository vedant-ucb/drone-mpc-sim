"""Evader MPC, from Kent's notebooks in mpc/kent/, on the four-thrust model.

``DirectEvader``   Drone_Evader.ipynb: dodge a forecast pursuer on the way to a
                   goal. The notebook reads the pursuer's future path; here it
                   is forecast from the pursuer's observed history.
``ReactiveEvader`` evader_vs_reactive_pursuer.ipynb: forecast the pursuer by
                   rolling an assumed guard/intercept policy forward from its
                   present state.
"""
import numpy as np

from mpc.forecast import HistoryForecast
from mpc.thrust_planner import ThrustPlanner, Weights

DIRECT_WEIGHTS = Weights(evade=15., evade_pad=0.1, goal=5., goal_end=15.)
# EVADE_W = (W_GOAL + W_TERM) * D_STAR^3 / 2 in the notebook, with D_STAR = 3 m.
REACTIVE_WEIGHTS = Weights(evade=540., evade_pad=0.1, goal=10., goal_end=30., end_velocity=5.)


class DirectEvader:
    weights = DIRECT_WEIGHTS

    def __init__(self, vehicle_parameters, goal, *, v_max=2.0, dt=0.1, horizon=25):
        self.goal = np.asarray(goal, dtype=float)
        self.planner = ThrustPlanner(self.weights, **vehicle_parameters,
                                     v_max=v_max, dt=dt, horizon=horizon)
        self._history = HistoryForecast(dt)

    def forecast(self, own_state, pursuer_state):
        """3 x (horizon + 1) pursuer positions from present and past samples."""
        self._history.observe(pursuer_state[:3], pursuer_state[3:6])
        return self._history.predict(self.planner.horizon)

    def command(self, own_state, pursuer_state, previous_thrust):
        forecast = self.forecast(own_state, pursuer_state)
        return self.planner.plan(own_state, forecast, previous_thrust, self.goal)[0]


def _unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-9)


class ReactiveEvader(DirectEvader):
    """Assumes the pursuer guards the goal, then lead-intercepts near it.

    This is a hypothesis about the pursuer, not knowledge of its controller.
    """

    weights = REACTIVE_WEIGHTS
    ENGAGE_RADIUS = 4.0  # m from the goal
    GUARD_DISTANCE = 1.2  # m
    PURSUER_ACCELERATION = 2.0  # m/s^2
    PURSUER_LAG = 0.3  # s

    def __init__(self, vehicle_parameters, goal, *, v_max=2.0, dt=0.1, horizon=25):
        super().__init__(vehicle_parameters, goal, v_max=v_max, dt=dt, horizon=horizon)
        self.pursuer_speed = 1.5 * v_max
        self.assumed_own_speed = 0.8 * v_max

    def _pursuer_step(self, position, velocity, own_position, own_velocity, dt):
        if np.linalg.norm(own_position - self.goal) > self.ENGAGE_RADIUS:
            target = self.goal + self.GUARD_DISTANCE * _unit(own_position - self.goal)
        else:
            time_to_go = np.linalg.norm(own_position - position) / self.pursuer_speed
            target = own_position + own_velocity * time_to_go
        offset = target - position
        desired = _unit(offset) * min(self.pursuer_speed, np.linalg.norm(offset) / self.PURSUER_LAG)
        acceleration = (desired - velocity) / self.PURSUER_LAG
        acceleration /= max(1., np.linalg.norm(acceleration) / self.PURSUER_ACCELERATION)
        velocity = velocity + acceleration * dt
        velocity /= max(1., np.linalg.norm(velocity) / self.pursuer_speed)
        return position + velocity * dt, velocity

    def forecast(self, own_state, pursuer_state):
        dt, horizon = self.planner.dt, self.planner.horizon
        position, velocity = pursuer_state[:3].copy(), pursuer_state[3:6].copy()
        assumed = own_state[:3].copy()
        path = [position]
        for _ in range(horizon):
            offset = self.goal - assumed
            step = min(self.assumed_own_speed * dt, np.linalg.norm(offset))
            own_velocity = _unit(offset) * step / dt
            position, velocity = self._pursuer_step(position, velocity, assumed, own_velocity, dt)
            assumed = assumed + own_velocity * dt
            path.append(position)
        return np.array(path).T
