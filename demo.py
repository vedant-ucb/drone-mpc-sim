"""Run two independent, known altitude schedules in parallel lanes."""
import argparse
from math import sin, sqrt

from drone_control.fleet import tick
from mpc.altitude import AltitudeMPC
from simulators.vertical import VerticalPlant


def reference(vehicle, t):
    return 1.5 + 0.4 * vehicle + 0.25 * sin(0.4 * t + vehicle)


def run(plant, steps=200, on_step=None, history=None):
    """Run the trial. Returns (per-drone RMSE, peak |command|).

    If history is a dict, it is filled with lists t, height[i], ref[i], cmd[i].
    on_step, if given, is called after every control step (used by the viewer).
    """
    planner = AltitudeMPC(dt=plant.dt)
    squared_errors = [0., 0.]
    peak = 0.
    if history is None:
        history = {}
    history.update(t=[], height=[[], []], ref=[[], []], cmd=[[], []])
    for k in range(steps):
        commands = tick(plant, planner, k * plant.dt, reference)
        peak = max(peak, *map(abs, commands))
        t = (k + 1) * plant.dt
        history['t'].append(t)
        for i, state in enumerate(plant.observe()):
            r = reference(i, t)
            squared_errors[i] += (state.height - r)**2
            history['height'][i].append(state.height)
            history['ref'][i].append(r)
            history['cmd'][i].append(commands[i])
        if on_step is not None and on_step() is False:
            break
    n = len(history['t'])
    return [sqrt(e / n) for e in squared_errors], peak


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['vertical', 'mujoco'], default='vertical')
    parser.add_argument('--plot', action='store_true',
                        help='show altitude/error/command plots after the run')
    parser.add_argument('--view', action='store_true',
                        help='open the live MuJoCo 3D viewer (mujoco backend; use mjpython on macOS)')
    parser.add_argument('--snapshot', metavar='PREFIX',
                        help='save PREFIX_plot.png (and PREFIX_scene.png for mujoco) instead of showing windows')
    args = parser.parse_args()
    if args.view and args.backend != 'mujoco':
        parser.error('--view requires --backend mujoco')

    if args.backend == 'mujoco':
        from simulators.mujoco_vertical import MujocoVertical
        plant = MujocoVertical()
    else:
        plant = VerticalPlant()

    history = {}
    if args.view:
        import visualize
        errors, peak = visualize.live_viewer(plant, run, reference, history)
    else:
        errors, peak = run(plant, history=history)

    print(f'Altitude RMSE (m): {errors[0]:.4f}, {errors[1]:.4f}. Peak input: {peak:.3f} m/s².')
    if args.snapshot:
        import matplotlib
        matplotlib.use('Agg')
        import visualize
        visualize.plot(history, args.backend, save=f'{args.snapshot}_plot.png')
        print(f'Saved {args.snapshot}_plot.png')
        if args.backend == 'mujoco':
            plant.set_targets([reference(i, history['t'][-1]) for i in range(2)])
            visualize.snapshot(plant, history, f'{args.snapshot}_scene.png')
            print(f'Saved {args.snapshot}_scene.png')
    elif args.plot:
        import visualize
        visualize.plot(history, args.backend)
