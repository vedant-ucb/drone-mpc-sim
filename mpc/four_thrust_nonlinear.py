"""Nonlinear four-thrust MPC from the notebook rigid-body plant.

The quadratic program in ``four_thrust.py`` predicts with the hover linearization.
This controller keeps that cost and those limits, and instead integrates the
notebook's 6-DOF equations: thrust accelerates along the tilted body axis, and
the rate equation includes the gyroscopic term. The command is still four
absolute rotor thrusts in newtons.
"""
from itertools import product

import casadi as ca
import numpy as np

from mpc.four_thrust import (
    ATTITUDE_RATE_LIMITS, ALTITUDE_BOUNDS, MAX_SPEED_L1, MPCSolveError, P, Q,
)

# Notebook linear-velocity drag, in 1/s. Same term as the hover model.
DRAG = np.array([0.10, 0.10, 0.10])


def rigid_body_derivative(mass, inertia, allocation, gravity, drag=DRAG):
    """Continuous rigid-body derivative used by the notebook's nonlinear plant."""
    state = ca.SX.sym('state', 12)
    thrust = ca.SX.sym('thrust', 4)
    roll, pitch, yaw = state[6], state[7], state[8]
    roll_rate, pitch_rate, yaw_rate = state[9], state[10], state[11]
    cosine_roll, sine_roll = ca.cos(roll), ca.sin(roll)
    cosine_pitch, sine_pitch = ca.cos(pitch), ca.sin(pitch)
    cosine_yaw, sine_yaw = ca.cos(yaw), ca.sin(yaw)
    wrench = ca.mtimes(allocation, thrust)
    # cos(pitch) stays exact through the ±30° attitude bounds. The floor only
    # keeps a line-search evaluation from dividing by zero near ±90°.
    cosine_pitch_safe = ca.fmax(cosine_pitch, 0.5)
    tangent_pitch = sine_pitch / cosine_pitch_safe
    thrust_axis = ca.vertcat(
        cosine_yaw * sine_pitch * cosine_roll + sine_yaw * sine_roll,
        sine_yaw * sine_pitch * cosine_roll - cosine_yaw * sine_roll,
        cosine_pitch * cosine_roll,
    )
    velocity = state[3:6]
    rates = state[9:12]
    acceleration = (wrench[0] / mass) * thrust_axis - ca.vertcat(0., 0., gravity) - drag * velocity
    euler_rate = ca.vertcat(
        roll_rate + sine_roll * tangent_pitch * pitch_rate + cosine_roll * tangent_pitch * yaw_rate,
        cosine_roll * pitch_rate - sine_roll * yaw_rate,
        (sine_roll * pitch_rate + cosine_roll * yaw_rate) / cosine_pitch_safe,
    )
    angular_momentum = ca.mtimes(inertia, rates)
    angular_acceleration = ca.solve(inertia, wrench[1:4] - ca.cross(rates, angular_momentum))
    derivative = ca.vertcat(velocity, acceleration, euler_rate, angular_acceleration)
    return ca.Function('rigid_body_derivative', [state, thrust], [derivative],
                       ['state', 'thrust'], ['derivative'])


def integrate_rigid_body(state, thrust, *, mass, inertia, allocation, gravity,
                         dt, substeps, drag=DRAG):
    """Advance one control interval with the notebook's RK4 substeps."""
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError('substeps must be a positive integer')
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be positive and finite')
    dynamics = rigid_body_derivative(mass, inertia, allocation, gravity, drag)
    step = dt / substeps
    position = np.asarray(state, dtype=float).reshape(12)
    thrust = np.asarray(thrust, dtype=float).reshape(4)
    for _ in range(substeps):
        first = _column(dynamics(position, thrust))
        second = _column(dynamics(position + step * first / 2., thrust))
        third = _column(dynamics(position + step * second / 2., thrust))
        fourth = _column(dynamics(position + step * third, thrust))
        position = position + step * (first + 2. * second + 2. * third + fourth) / 6.
    return position


def _column(value):
    return np.asarray(value, dtype=float).reshape(12)


def _rk4(dynamics, state, thrust, dt, substeps):
    step = dt / substeps
    for _ in range(substeps):
        first = dynamics(state, thrust)
        second = dynamics(state + step * first / 2., thrust)
        third = dynamics(state + step * second / 2., thrust)
        fourth = dynamics(state + step * third, thrust)
        state = state + step * (first + 2. * second + 2. * third + fourth) / 6.
    return state


class NonlinearFourThrustMPC:
    """First absolute thrust command from a rigid-body nonlinear program."""

    def __init__(self, *, mass, inertia, allocation, bounds, gravity, dt=0.1, horizon=30,
                 substeps=10, soft_state_limits=False):
        if not np.isfinite(dt) or dt <= 0 or not isinstance(horizon, int) or horizon < 1:
            raise ValueError('MPC timing requires a positive period and integer horizon')
        if not isinstance(substeps, int) or substeps < 1:
            raise ValueError('substeps must be a positive integer')
        self.dt, self.horizon, self.substeps = dt, horizon, substeps
        self._limits = np.array(bounds, dtype=float, copy=True)
        if self._limits.shape != (4, 2) or not np.isfinite(self._limits).all():
            raise ValueError('Provide four finite [minimum, maximum] thrust ranges')
        allocation = np.asarray(allocation, dtype=float)
        inertia = np.asarray(inertia, dtype=float)
        self.hover = np.linalg.solve(allocation, [mass * gravity, 0., 0., 0.])
        low, high = self._limits.T
        if np.any(self.hover <= low) or np.any(self.hover >= high):
            raise ValueError('Rotor bounds must admit hover with command margin')
        self._dynamics = rigid_body_derivative(mass, inertia, allocation, gravity)
        self._guess_state = None
        self._guess_thrust = None
        self._build_solver(mass, gravity, soft_state_limits)

    def _build_solver(self, mass, gravity, soft_state_limits):
        problem = ca.Opti()
        state = problem.variable(12, self.horizon + 1)
        thrust = problem.variable(4, self.horizon)
        self._initial = problem.parameter(12)
        self._reference = problem.parameter(12, self.horizon + 1)
        self._previous = problem.parameter(4)
        self._first = thrust[:, 0]
        self._states = state
        self._thrusts = thrust
        self._problem = problem

        low, high = map(ca.DM, self._limits.T)
        hover = ca.DM(self.hover)
        stage_weight, terminal_weight = map(ca.DM, (Q, P))
        limits = ca.DM(ATTITUDE_RATE_LIMITS)
        speed_faces = ca.DM(list(product([-1., 1.], repeat=3)))
        cost = 0
        if soft_state_limits:
            slack = problem.variable(8, self.horizon)
            problem.subject_to(ca.vec(slack) >= 0)
            problem.set_initial(slack, 0.)
            cost += 1000. * ca.sumsqr(slack) + 100. * ca.sum1(ca.vec(slack))
        problem.subject_to(state[:, 0] == self._initial)
        for index in range(self.horizon):
            command = thrust[:, index]
            deviation = command - hover
            change = command - (self._previous if index == 0 else thrust[:, index - 1])
            error = state[:, index] - self._reference[:, index]
            cost += (ca.dot(stage_weight, error**2) + 0.035 * ca.sumsqr(deviation)
                     + 0.12 * ca.sumsqr(change))
            successor = _rk4(self._dynamics, state[:, index], command, self.dt, self.substeps)
            problem.subject_to(state[:, index + 1] == successor)
            problem.subject_to(problem.bounded(low, command, high))
            problem.subject_to(problem.bounded(mass * (gravity - 3.0), ca.sum1(command),
                                               mass * (gravity + 3.0)))
            altitude_slack, angular_slack, speed_slack = (
                (slack[0, index], slack[1:7, index], slack[7, index]) if soft_state_limits else (0., 0., 0.)
            )
            predicted = state[:, index + 1]
            if soft_state_limits:
                problem.subject_to(predicted[2] >= ALTITUDE_BOUNDS[0] - altitude_slack)
                problem.subject_to(predicted[2] <= ALTITUDE_BOUNDS[1] + altitude_slack)
                problem.subject_to(predicted[6:12] >= -limits - angular_slack)
                problem.subject_to(predicted[6:12] <= limits + angular_slack)
            else:
                problem.subject_to(problem.bounded(ALTITUDE_BOUNDS[0], predicted[2], ALTITUDE_BOUNDS[1]))
                problem.subject_to(problem.bounded(-limits, predicted[6:12], limits))
            problem.subject_to(speed_faces @ predicted[3:6] <= MAX_SPEED_L1 + speed_slack)

        cost += ca.dot(terminal_weight, (state[:, -1] - self._reference[:, -1])**2)
        problem.minimize(cost)
        problem.solver('ipopt', {
            'expand': True,
            'print_time': False,
            'ipopt': {
                'print_level': 0,
                'sb': 'yes',
                'max_iter': 100,
                'tol': 1e-4,
                'acceptable_tol': 1e-3,
                'acceptable_iter': 8,
                'nlp_scaling_method': 'gradient-based',
            },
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
            self._problem.set_value(parameter, values)
        self._seed(np.asarray(state, dtype=float), np.asarray(previous_thrust, dtype=float))

        try:
            solution = self._problem.solve()
        except RuntimeError as exc:
            try:
                status = self._problem.stats().get('return_status', 'unknown')
            except RuntimeError:
                status = 'not available'
            raise MPCSolveError(f'IPOPT status: {status}') from exc
        thrust = np.asarray(solution.value(self._first), dtype=float).reshape(4)
        low, high = self._limits.T
        if (not np.isfinite(thrust).all()
                or np.any(thrust < low - 2e-3) or np.any(thrust > high + 2e-3)):
            raise MPCSolveError('IPOPT returned thrusts outside the actuator bounds')
        self._guess_state = np.asarray(solution.value(self._states), dtype=float).reshape(12, self.horizon + 1)
        self._guess_thrust = np.asarray(solution.value(self._thrusts), dtype=float).reshape(4, self.horizon)
        return np.clip(thrust, low, high), solution.value(self._states)

    def _seed(self, state, previous_thrust):
        if self._guess_state is None:
            guess_state = np.repeat(state.reshape(12, 1), self.horizon + 1, axis=1)
            guess_thrust = np.repeat(previous_thrust.reshape(4, 1), self.horizon, axis=1)
        else:
            guess_state = np.hstack((self._guess_state[:, 1:], self._guess_state[:, -1:]))
            guess_thrust = np.hstack((self._guess_thrust[:, 1:], self._guess_thrust[:, -1:]))
            guess_state[:, 0] = state
        self._problem.set_initial(self._states, guess_state)
        self._problem.set_initial(self._thrusts, guess_thrust)
