"""Run two independent, known altitude schedules in parallel lanes."""
import argparse
from math import sin, sqrt

from drone_control.fleet import tick
from mpc.altitude import AltitudeMPC
from simulators.vertical import VerticalPlant


def reference(vehicle, t):
    return 1.5 + 0.4 * vehicle + 0.25 * sin(0.4 * t + vehicle)


def run(plant, steps=200):
    planner = AltitudeMPC(dt=plant.dt)
    squared_errors = [0., 0.]
    peak = 0.
    for k in range(steps):
        commands = tick(plant, planner, k * plant.dt, reference)
        peak = max(peak, *map(abs, commands))
        for i, state in enumerate(plant.observe()):
            squared_errors[i] += (state.height - reference(i, (k + 1) * plant.dt))**2
    return [sqrt(e / steps) for e in squared_errors], peak


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['vertical', 'mujoco'], default='vertical')
    args = parser.parse_args()
    if args.backend == 'mujoco':
        from simulators.mujoco_vertical import MujocoVertical
        plant = MujocoVertical()
    else:
        plant = VerticalPlant()
    errors, peak = run(plant)
    print(f'Altitude RMSE (m): {errors[0]:.4f}, {errors[1]:.4f}. Peak input: {peak:.3f} m/s².')
