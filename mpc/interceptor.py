"""Eight-state linear MPC for a 3D interceptor chasing a known target path.

Ported from mpc/drone_interceptor_8state_MPC_corrected.ipynb. The model is a
near-hover, zero-yaw quadrotor linearization (Kamel et al., Sec. 3.1-3.2.2)
with the corrected roll/pitch coupling dvx = -Ax vx + g theta and
dvy = -Ay vy - g phi.

State x = [px, py, pz, vx, vy, vz, phi, theta]; input u = [phi_d, theta_d, T],
where T is the mass-normalized thrust deviation from hover (m/s^2).
Requires casadi (it bundles OSQP).
"""
from itertools import product

import casadi as ca
import numpy as np
from scipy.signal import cont2discrete

G = 9.81


def model(dt=0.1, drag=(0.1, 0.1, 0.1), tau=(0.2, 0.2), gain=(1.0, 1.0)):
    """Return the exact zero-order-hold discretization (Ad, Bd) of the 8-state model."""
    (ax, ay, az), (tau_phi, tau_theta), (k_phi, k_theta) = drag, tau, gain
    Ac = np.zeros((8, 8))
    Ac[0, 3] = Ac[1, 4] = Ac[2, 5] = 1.0
    Ac[3, 3], Ac[3, 7] = -ax, G     # pitch theta drives +x acceleration
    Ac[4, 4], Ac[4, 6] = -ay, -G    # roll phi drives -y acceleration
    Ac[5, 5] = -az
    Ac[6, 6], Ac[7, 7] = -1.0 / tau_phi, -1.0 / tau_theta
    Bc = np.zeros((8, 3))
    Bc[5, 2] = 1.0
    Bc[6, 0] = k_phi / tau_phi      # phi_d -> phi
    Bc[7, 1] = k_theta / tau_theta  # theta_d -> theta
    Ad, Bd, _, _, _ = cont2discrete((Ac, Bc, np.eye(8), np.zeros((8, 3))), dt)
    return Ad, Bd


def target_trajectory(t):
    """Predefined target path. Returns position, velocity, acceleration as 3 x len(t)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    p = np.vstack((8.0 + 0.8 * t,
                   2.0 + 1.2 * np.sin(0.45 * t),
                   3.0 + 0.7 * np.sin(0.30 * t)))
    v = np.vstack((0.8 * np.ones_like(t),
                   0.54 * np.cos(0.45 * t),
                   0.21 * np.cos(0.30 * t)))
    a = np.vstack((np.zeros_like(t),
                   -0.243 * np.sin(0.45 * t),
                   -0.063 * np.sin(0.30 * t)))
    return p, v, a


class InterceptorMPC:
    """Receding-horizon QP: quadratic tracking, effort and rate costs, linear limits.

    The speed cap |v|_2 <= v_max is enforced conservatively as |v|_1 <= v_max.
    """

    Q = np.diag([30., 30., 35., 5., 5., 6., 0., 0.])
    R = np.diag([0.20, 0.20, 0.08])
    R_DELTA = np.diag([0.6, 0.6, 0.04])
    P = np.diag([90., 90., 100., 15., 15., 18., 0., 0.])

    def __init__(self, dt=0.1, horizon=30, v_max=4.0, tilt_deg=20.0,
                 thrust_max=3.0, altitude=(0.25, 15.0)):
        if dt <= 0 or horizon < 1 or v_max <= 0:
            raise ValueError("dt, horizon and speed limit must be positive")
        self.dt, self.horizon, self.v_max = dt, horizon, v_max
        self.max_tilt, self.thrust_max = np.deg2rad(tilt_deg), thrust_max
        self.Ad, self.Bd = model(dt)
        N = horizon

        opti = ca.Opti("conic")
        X, U = opti.variable(8, N + 1), opti.variable(3, N)
        self._x0, self._ref, self._u_prev = (opti.parameter(8), opti.parameter(8, N + 1),
                                             opti.parameter(3))
        A, B = ca.DM(self.Ad), ca.DM(self.Bd)
        Q, R, Rd, P = (ca.DM(m) for m in (self.Q, self.R, self.R_DELTA, self.P))

        cost = 0
        opti.subject_to(X[:, 0] == self._x0)
        for i in range(N):
            e = X[:, i] - self._ref[:, i]
            du = U[:, i] - (self._u_prev if i == 0 else U[:, i - 1])
            cost += ca.mtimes([e.T, Q, e]) + ca.mtimes([U[:, i].T, R, U[:, i]]) \
                + ca.mtimes([du.T, Rd, du])
            opti.subject_to(X[:, i + 1] == A @ X[:, i] + B @ U[:, i])
            opti.subject_to(opti.bounded(-self.max_tilt, U[0, i], self.max_tilt))
            opti.subject_to(opti.bounded(-self.max_tilt, U[1, i], self.max_tilt))
            opti.subject_to(opti.bounded(-thrust_max, U[2, i], thrust_max))
            opti.subject_to(opti.bounded(altitude[0], X[2, i + 1], altitude[1]))
            for signs in product([-1.0, 1.0], repeat=3):
                opti.subject_to(ca.dot(ca.DM(signs), X[3:6, i + 1]) <= v_max)
        e = X[:, N] - self._ref[:, N]
        cost += ca.mtimes([e.T, P, e])
        opti.minimize(cost)
        opti.solver('osqp', {
            'print_time': False,
            'osqp': {'verbose': False, 'eps_abs': 1e-5, 'eps_rel': 1e-5,
                     'max_iter': 20000, 'polish': True}})
        self._opti, self._U, self.cost = opti, U, cost

    def command(self, state, reference, previous_input=np.zeros(3)):
        """First optimal input for an 8-vector state and an 8 x (horizon+1) reference."""
        reference = np.asarray(reference, dtype=float)
        if reference.shape != (8, self.horizon + 1):
            raise ValueError("Reference must be 8 x (horizon + 1)")
        self._opti.set_value(self._x0, np.asarray(state, dtype=float))
        self._opti.set_value(self._ref, reference)
        self._opti.set_value(self._u_prev, np.asarray(previous_input, dtype=float))
        solution = self._opti.solve()
        return np.asarray(solution.value(self._U[:, 0]), dtype=float).reshape(3)


def reference_for_horizon(t, dt, horizon, trajectory=target_trajectory):
    """Target position and velocity over the horizon; zero attitude reference (unweighted)."""
    p, v, _ = trajectory(t + np.arange(horizon + 1) * dt)
    return np.vstack((p, v, np.zeros((2, horizon + 1))))


def simulate(seconds=22.0, dt=0.1, horizon=30, x0=(0., -2., 1., 0., 0., 0., 0., 0.),
             trajectory=target_trajectory, **mpc_kwargs):
    """Perfect-model closed loop. Returns a dict of time series and summary metrics."""
    planner = InterceptorMPC(dt=dt, horizon=horizon, **mpc_kwargs)
    n = int(round(seconds / dt))
    times = np.arange(n + 1) * dt
    states, inputs = np.zeros((8, n + 1)), np.zeros((3, n))
    states[:, 0] = x0
    u = np.zeros(3)
    for k in range(n):
        try:
            u = planner.command(states[:, k],
                                reference_for_horizon(times[k], dt, horizon, trajectory), u)
        except RuntimeError as exc:
            raise RuntimeError(f"QP failed at step {k}, t={times[k]:.2f} s: {exc}") from exc
        inputs[:, k] = u
        states[:, k + 1] = planner.Ad @ states[:, k] + planner.Bd @ u

    p_target, v_target, _ = trajectory(times)
    separation = np.linalg.norm(states[:3] - p_target, axis=0)
    relative_speed = np.linalg.norm(states[3:6] - v_target, axis=0)
    # Non-contact rendezvous: within 0.4 m and 0.5 m/s, sustained for 0.4 s.
    nearby = (separation <= 0.4) & (relative_speed <= 0.5)
    need = max(1, int(round(0.4 / dt)))
    rendezvous = next((j for j in range(need - 1, len(nearby))
                       if np.all(nearby[j - need + 1:j + 1])), None)
    return dict(t=times, x=states, u=inputs, p_target=p_target, v_target=v_target,
                separation=separation, relative_speed=relative_speed,
                speed=np.linalg.norm(states[3:6], axis=0),
                rendezvous_time=None if rendezvous is None else times[rendezvous],
                planner=planner)
