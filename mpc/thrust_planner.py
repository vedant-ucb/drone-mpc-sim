"""Pursuit and evasion planning on the four-rotor-thrust model.

One nonlinear program, shared by the evader MPC (Kent) and the game-theoretic
MPC (Yedil). Dynamics are the 12-state hover model of ``mpc/four_thrust.py``;
the decision variables are four rotor thrusts in newtons. The other drone enters
only as an array of forecast positions, supplied by the caller.
"""
from dataclasses import dataclass

import casadi as ca
import numpy as np

from mpc.four_thrust import ALTITUDE_BOUNDS, ATTITUDE_RATE_LIMITS, MPCSolveError, hover_dynamics


@dataclass(frozen=True)
class Weights:
    """Cost weights. A weight of zero removes its term.

    ``pursue`` and ``pursue_end`` act on the smoothed distance to the other
    drone, ``evade`` on 1 / (distance^2 + pad), ``goal`` and ``goal_end`` on the
    smoothed distance to the goal. Effort and rate act on rotor thrust divided
    by hover thrust.
    """
    pursue: float = 0.
    pursue_end: float = 0.
    pursue_smooth: float = 0.3
    evade: float = 0.
    evade_pad: float = 0.25
    evade_capture_rad: float = 0.4
    evade_capture_rad_margin: float = 0.4
    rad_grow: float = 0.3
    slack_weight: float = 0.0 # Weight for slack variables in evade constraint
    goal: float = 0.
    goal_end: float = 0.
    goal_pad: float = 0.1
    end_velocity: float = 0.
    effort: float = 0.5
    rate: float = 1.0
    yaw: float = 2.0
    body_rate: float = 0.05


class ThrustPlanner:
    """Receding-horizon planner returning absolute rotor thrusts.

    Thrust limits are hard. Altitude, attitude, body-rate and speed limits carry
    heavily penalized slack so that a disturbed drone can still be planned for.
    """

    def __init__(self, weights, *, mass, inertia, allocation, bounds, gravity,
                 v_max, dt=0.1, horizon=25):
        self.weights, self.dt, self.horizon, self.v_max = weights, dt, horizon, v_max
        self._limits = np.array(bounds, dtype=float, copy=True)
        self.hover = np.linalg.solve(np.asarray(allocation, dtype=float), [mass * gravity, 0., 0., 0.])
        self.ad, self.bd = hover_dynamics(mass, np.asarray(inertia, dtype=float),
                                          np.asarray(allocation, dtype=float), gravity, dt)
        self.failures = 0
        self.reset()
        self._build(mass, gravity)

    def reset(self):
        self._guess = None

    def _build(self, mass, gravity):
        w, n = self.weights, self.horizon
        problem = ca.Opti()
        x = problem.variable(12, n + 1)
        u = problem.variable(4, n)  # Thrust deviation from hover, in hover units.
        slack = problem.variable(3, n)
        if w.slack_weight:
            evade_slack = problem.variable(1, n)  # Slack variable for a radius-based constraint
        self._initial = problem.parameter(12)
        self._other = problem.parameter(3, n + 1)
        self._goal = problem.parameter(3)
        self._previous = problem.parameter(4)

        hover = ca.DM(self.hover)
        scale = float(self.hover.mean())
        low, high = self._limits.T
        limits = ca.DM(ATTITUDE_RATE_LIMITS)
        problem.subject_to(x[:, 0] == self._initial)
        problem.subject_to(ca.vec(slack) >= 0)
        cost = 1000. * ca.sum1(ca.vec(slack)) + 1000. * ca.sumsqr(slack)
        for i in range(n):
            nxt = x[:, i + 1]
            thrust = hover + scale * u[:, i]
            problem.subject_to(nxt == ca.DM(self.ad) @ x[:, i] + ca.DM(self.bd) @ (scale * u[:, i]))
            problem.subject_to(problem.bounded(ca.DM(low), thrust, ca.DM(high)))
            problem.subject_to(problem.bounded(mass * (gravity - 3.), ca.sum1(thrust),
                                               mass * (gravity + 3.)))
            problem.subject_to(nxt[2] >= ALTITUDE_BOUNDS[0] - slack[0, i])
            problem.subject_to(nxt[2] <= ALTITUDE_BOUNDS[1] + slack[0, i])
            problem.subject_to(nxt[6:12] <= limits + slack[1, i])
            problem.subject_to(nxt[6:12] >= -limits - slack[1, i])
            problem.subject_to(ca.sumsqr(nxt[3:6]) <= self.v_max**2 + slack[2, i])

            before = (self._previous - hover) / scale if i == 0 else u[:, i - 1]
            cost += w.effort * ca.sumsqr(u[:, i]) + w.rate * ca.sumsqr(u[:, i] - before)
            cost += w.yaw * nxt[8]**2 + w.body_rate * ca.sumsqr(nxt[9:12])
            distance2 = ca.sumsqr(nxt[0:3] - self._other[:, i + 1])
            if w.pursue:
                cost += w.pursue * (ca.sqrt(distance2 + w.pursue_smooth**2) - w.pursue_smooth)
            if w.slack_weight:
                # Radius constraint to stay away from radius r = CAPTURE_RADIUS (this constraint is made soft to preserve feasibility)
                D_i = w.evade_capture_rad + w.evade_capture_rad_margin + w.rad_grow * (i+1) * self.dt
                e = nxt[0:3] - self._other[0:3, i+1]
                problem.subject_to(ca.sumsqr(e) + evade_slack[i] >= D_i**2)
                cost += w.slack_weight * ca.sumsqr(evade_slack[i])
                problem.subject_to(evade_slack[i] >= 0)
            if w.evade:
                cost += w.evade / (distance2 + w.evade_pad)
            if w.goal:
                cost += w.goal * ca.sqrt(ca.sumsqr(nxt[0:3] - self._goal) + w.goal_pad)

        end = x[:, n]
        if w.pursue_end:
            gap2 = ca.sumsqr(end[0:3] - self._other[:, n])
            cost += w.pursue_end * (ca.sqrt(gap2 + w.pursue_smooth**2) - w.pursue_smooth)
        if w.goal_end:
            cost += w.goal_end * ca.sqrt(ca.sumsqr(end[0:3] - self._goal) + w.goal_pad)
        cost += w.end_velocity * ca.sumsqr(end[3:6])
        problem.minimize(cost)
        problem.solver('ipopt', {
            'expand': True, 'print_time': False,
            'ipopt': {'print_level': 0, 'sb': 'yes', 'max_iter': 80, 'tol': 1e-4,
                      'acceptable_tol': 1e-2, 'acceptable_iter': 5},
        })
        self._problem, self._x, self._u, self._slack = problem, x, u, slack

    def plan(self, state, other_positions, previous_thrust, goal=None):
        """Return (first thrust command, 12 x (horizon + 1) predicted states)."""
        state = np.asarray(state, dtype=float)
        previous_thrust = np.asarray(previous_thrust, dtype=float)
        other_positions = np.asarray(other_positions, dtype=float)
        if other_positions.shape != (3, self.horizon + 1):
            raise ValueError(f'Forecast must be 3 x {self.horizon + 1}')
        goal = np.zeros(3) if goal is None else np.asarray(goal, dtype=float)
        problem = self._problem
        problem.set_value(self._initial, state)
        problem.set_value(self._other, other_positions)
        problem.set_value(self._goal, goal)
        problem.set_value(self._previous, previous_thrust)

        if self._guess is None:
            guess_x = np.repeat(state[:, None], self.horizon + 1, axis=1)
            guess_u = np.zeros((4, self.horizon))
        else:
            guess_x, guess_u = (np.hstack((g[:, 1:], g[:, -1:])) for g in self._guess)
            guess_x[:, 0] = state
        problem.set_initial(self._x, guess_x)
        problem.set_initial(self._u, guess_u)
        problem.set_initial(self._slack, 0.)

        try:
            value = problem.solve().value
        except RuntimeError as exc:
            status = problem.stats().get('return_status', 'unknown')
            # An iteration-limit iterate is usable; anything else is not.
            if status != 'Maximum_Iterations_Exceeded':
                raise MPCSolveError(f'IPOPT status: {status}') from exc
            self.failures += 1
            value = problem.debug.value
        states = np.asarray(value(self._x), dtype=float)
        inputs = np.asarray(value(self._u), dtype=float)
        if not (np.isfinite(states).all() and np.isfinite(inputs).all()):
            raise MPCSolveError('IPOPT returned a non-finite plan')
        self._guess = states, inputs
        thrust = self.hover + self.hover.mean() * inputs[:, 0]
        return np.clip(thrust, *self._limits.T), states
