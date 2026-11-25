"""Two RotorPy multirotors (rigid-body dynamics with rotor aerodynamics).

Each vehicle is a rotorpy.vehicles.multirotor.Multirotor using the
'cmd_ctatt' control abstraction: we command collective thrust
m * (g + a_z) and a level attitude, and RotorPy's built-in attitude loop and
motor dynamics (first-order lag, speed limits) turn that into rotor speeds.

RotorPy's step() holds rotor-speed commands constant over the step, so the
adapter integrates in short substeps to keep the attitude loop closed. Rotor
drag and induced aero effects stay on and act as disturbances for the MPC.
"""
import numpy as np

from interfaces import State
from simulators.mujoco_vertical import LANE_X, START_Z

G = 9.81
LEVEL = np.array([0.0, 0.0, 0.0, 1.0])  # quaternion [i, j, k, w]


def _params(vehicle):
    if vehicle == 'hummingbird':
        from rotorpy.vehicles.hummingbird_params import quad_params
    elif vehicle == 'crazyflie':
        from rotorpy.vehicles.crazyflie_params import quad_params
    else:
        raise ValueError(f'unknown RotorPy vehicle {vehicle!r}')
    return quad_params


class RotorPyPlant:
    dt = 0.1

    def __init__(self, vehicle='hummingbird', substep=0.005, aero=True):
        from rotorpy.vehicles.multirotor import Multirotor

        params = _params(vehicle)
        hover = np.sqrt(params['mass'] * G / (params['num_rotors'] * params['k_eta']))
        self.nsub = round(self.dt / substep)
        self.substep = self.dt / self.nsub
        self.vehicles, self.states = [], []
        for i in range(2):
            state = {'x': np.array([LANE_X[i], 0.0, START_Z[i]]),
                     'v': np.zeros(3), 'q': LEVEL.copy(), 'w': np.zeros(3),
                     'wind': np.zeros(3),
                     'rotor_speeds': np.full(params['num_rotors'], hover)}
            self.vehicles.append(Multirotor(params, initial_state=state,
                                            control_abstraction='cmd_ctatt', aero=aero))
            self.states.append(state)
        self.mass = params['mass']
        self.vehicle = vehicle

    def observe(self):
        return tuple(State(float(s['x'][2]), float(s['v'][2])) for s in self.states)

    def step(self, accelerations):
        for i, (vehicle, a) in enumerate(zip(self.vehicles, accelerations, strict=True)):
            control = {'cmd_thrust': self.mass * (G + a), 'cmd_q': LEVEL}
            state = self.states[i]
            for _ in range(self.nsub):
                state = vehicle.step(state, control, self.substep)
            self.states[i] = state

    def poses(self):
        """(position, quaternion [x, y, z, w]) per vehicle, for visualization."""
        return [(s['x'].copy(), s['q'].copy()) for s in self.states]
