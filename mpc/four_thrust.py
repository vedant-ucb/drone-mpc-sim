"""12-state hover-linearized MPC from drone_interceptor_12state_4thrust_MPC.ipynb."""
from itertools import product

import casadi as ca
import numpy as np
from scipy.signal import cont2discrete


Q = np.array([30., 30., 35., 5., 5., 6., 1., 1., 8., 0.2, 0.2, 0.3])
P = np.array([90., 90., 100., 15., 15., 18., 2., 2., 12., 0.4, 0.4, 0.6])
ALTITUDE_BOUNDS = (0.25, 15.0)
MAX_SPEED_L1 = 4.0
ATTITUDE_RATE_LIMITS = np.deg2rad([20., 20., 30., 200., 200., 200.])


def target_trajectory(times):
    """Prescribed virtual reference path; return 3×n position and velocity."""
    t = np.atleast_1d(np.asarray(times, dtype=float))
    position = np.vstack((8.0 + 0.8*t, 2.0 + 1.2*np.sin(0.45*t), 3.0 + 0.7*np.sin(0.30*t)))
    velocity = np.vstack((np.full_like(t, 0.8), 0.54*np.cos(0.45*t), 0.21*np.cos(0.30*t)))
    return position, velocity


def reference_for_horizon(time, dt, horizon):
    position, velocity = target_trajectory(time + dt * np.arange(horizon + 1))
    return np.vstack((position, velocity, np.zeros((6, horizon + 1))))


def hover_dynamics(mass, inertia, allocation, gravity, dt):
    """Discretize the notebook dynamics in COM coordinates about level hover.

    States: world position and velocity, ZYX roll/pitch/yaw, body rates.
    Inputs to the dynamics matrices are thrust *deviations* from hover.
    Allocation maps rotor forces to collective force and body torque.
    """
    a = np.zeros((12, 12))
    b = np.zeros((12, 4))
    a[:3, 3:6] = a[6:9, 9:12] = np.eye(3)
    a[3:6, 3:6] = -0.10 * np.eye(3)  # Notebook's approximate linear drag.
    a[3, 7], a[4, 6] = gravity, -gravity
    b[5] = allocation[0] / mass
    b[9:12] = np.linalg.solve(inertia, allocation[1:])
    ad, bd, _, _, _ = cont2discrete((a, b, np.eye(12), np.zeros((12, 4))), dt)
    return ad, bd


class MPCSolveError(RuntimeError):
    """The optimizer did not return a usable command."""


class FourThrustMPC:
    """Return the first absolute thrust command in the supplied actuator order."""

    def __init__(self, *, mass, inertia, allocation, bounds, gravity, dt=0.1, horizon=30,
                 soft_state_limits=False):
        if not np.isfinite(dt) or dt <= 0 or not isinstance(horizon, int) or horizon < 1:
            raise ValueError('MPC timing requires a positive period and integer horizon')
        self.dt, self.horizon = dt, horizon
        self._limits = np.array(bounds, dtype=float, copy=True)
        if self._limits.shape != (4, 2) or not np.isfinite(self._limits).all():
            raise ValueError('Provide four finite [minimum, maximum] thrust ranges')
        allocation = np.asarray(allocation, dtype=float)
        inertia = np.asarray(inertia, dtype=float)
        self.hover = np.linalg.solve(allocation, [mass * gravity, 0., 0., 0.])
        low, high = self._limits.T
        if np.any(self.hover <= low) or np.any(self.hover >= high):
            raise ValueError('Rotor bounds must admit hover with command margin')
        self.ad, self.bd = hover_dynamics(mass, inertia, allocation, gravity, dt)
        self._build_solver(mass, gravity, soft_state_limits)

    def _build_solver(self, mass, gravity, soft_state_limits):
        qp = ca.Opti('conic')
        x = qp.variable(12, self.horizon + 1)
        u = qp.variable(4, self.horizon)
        self._initial = qp.parameter(12)
        self._reference = qp.parameter(12, self.horizon + 1)
        self._previous = qp.parameter(4)
        self._first = u[:, 0]
        self._states = x
        self._qp = qp

        low, high = map(ca.DM, self._limits.T)
        hover, ad, bd = map(ca.DM, (self.hover, self.ad, self.bd))
        q, p = map(ca.DM, (Q, P))
        limits = ca.DM(ATTITUDE_RATE_LIMITS)
        speed_faces = ca.DM(list(product([-1., 1.], repeat=3)))
        cost = 0
        if soft_state_limits:
            slack = qp.variable(8, self.horizon)
            qp.subject_to(ca.vec(slack) >= 0)
            cost += 1000.*ca.sumsqr(slack) + 100.*ca.sum1(ca.vec(slack))
        qp.subject_to(x[:, 0] == self._initial)
        for i in range(self.horizon):
            thrust = u[:, i]
            deviation = thrust - hover
            change = thrust - (self._previous if i == 0 else u[:, i - 1])
            error = x[:, i] - self._reference[:, i]
            cost += ca.dot(q, error**2) + 0.035*ca.sumsqr(deviation) + 0.12*ca.sumsqr(change)

            next_x = x[:, i + 1]
            qp.subject_to(next_x == ad @ x[:, i] + bd @ deviation)
            qp.subject_to(qp.bounded(low, thrust, high))
            qp.subject_to(qp.bounded(mass*(gravity - 3.0), ca.sum1(thrust), mass*(gravity + 3.0)))
            z_slack, angular_slack, speed_slack = (
                (slack[0, i], slack[1:7, i], slack[7, i]) if soft_state_limits else (0., 0., 0.)
            )
            # Keep actuator and collective thrust bounds hard in both solver modes.
            if soft_state_limits:
                qp.subject_to(next_x[2] >= ALTITUDE_BOUNDS[0] - z_slack)
                qp.subject_to(next_x[2] <= ALTITUDE_BOUNDS[1] + z_slack)
                qp.subject_to(next_x[6:12] >= -limits - angular_slack)
                qp.subject_to(next_x[6:12] <= limits + angular_slack)
            else:
                qp.subject_to(qp.bounded(ALTITUDE_BOUNDS[0], next_x[2], ALTITUDE_BOUNDS[1]))
                qp.subject_to(qp.bounded(-limits, next_x[6:12], limits))
            qp.subject_to(speed_faces @ next_x[3:6] <= MAX_SPEED_L1 + speed_slack)

        cost += ca.dot(p, (x[:, -1] - self._reference[:, -1])**2)
        qp.minimize(cost)
        qp.solver('osqp', {
            'print_time': False,
            'error_on_fail': False,  # Opti still checks solver status; avoid dumping QP matrices.
            'osqp': {'verbose': False, 'eps_abs': 1e-5, 'eps_rel': 1e-5,
                     'max_iter': 20000, 'polish': True},
        })

    def command(self, state, reference, previous_thrust):
        """Return the first absolute thrust command from the current plan."""
        return self.plan(state, reference, previous_thrust)[0]

    def plan(self, state, reference, previous_thrust):
        """Return the first absolute thrust command and the predicted state horizon."""
        for parameter, values, shape in (
            (self._initial, state, (12,)),
            (self._reference, reference, (12, self.horizon + 1)),
            (self._previous, previous_thrust, (4,)),
        ):
            values = np.asarray(values, dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f'Expected finite MPC input of shape {shape}')
            self._qp.set_value(parameter, values)

        try:
            solution = self._qp.solve()
        except RuntimeError as exc:
            try:
                status = self._qp.stats().get('return_status', 'unknown')
            except RuntimeError:
                status = 'not available'
            raise MPCSolveError(f'OSQP status: {status}') from exc
        thrust = np.asarray(solution.value(self._first), dtype=float).reshape(4)
        low, high = self._limits.T
        if (not np.isfinite(thrust).all()
                or np.any(thrust < low - 2e-3) or np.any(thrust > high + 2e-3)):
            raise MPCSolveError('OSQP returned thrusts outside the actuator bounds')
        # Discard only numerical bound residuals.
        return np.clip(thrust, low, high), solution.value(self._states)
