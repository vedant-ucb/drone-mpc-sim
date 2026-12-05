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


BACKENDS = ['vertical', 'mujoco', 'skydio', 'rotorpy', 'pybullet']


def make_plant(args, gui=False):
    if args.backend == 'mujoco':
        from simulators.mujoco_vertical import MujocoVertical
        return MujocoVertical()
    if args.backend == 'skydio':
        from simulators.skydio_x2 import SkydioX2
        return SkydioX2()
    if args.backend == 'rotorpy':
        from simulators.rotorpy_plant import RotorPyPlant
        return RotorPyPlant(vehicle=args.rotorpy_vehicle)
    if args.backend == 'pybullet':
        from simulators.pybullet_drones import PyBulletDrones
        return PyBulletDrones(gui=gui, physics=args.pybullet_physics)
    return VerticalPlant()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Two-drone altitude MPC demo.')
    parser.add_argument('--backend', choices=BACKENDS, default='vertical',
                        help='vertical: ideal 1-D plant; mujoco: slide joints in MuJoCo; '
                             'skydio: Menagerie Skydio X2 (6-DOF, MuJoCo); '
                             'rotorpy: RotorPy multirotors; pybullet: gym-pybullet-drones Crazyflies')
    parser.add_argument('--rotorpy-vehicle', choices=['hummingbird', 'crazyflie'],
                        default='hummingbird')
    parser.add_argument('--pybullet-physics', default='pyb',
                        choices=['pyb', 'dyn', 'pyb_gnd', 'pyb_drag', 'pyb_dw', 'pyb_gnd_drag_dw'],
                        help='gym-pybullet-drones physics/aero model')
    parser.add_argument('--plot', action='store_true',
                        help='show altitude/error/command plots after the run')
    parser.add_argument('--view', action='store_true',
                        help='live 3D view: PyBullet GUI for pybullet, MuJoCo viewer otherwise '
                             '(use mjpython on macOS for the MuJoCo viewer)')
    parser.add_argument('--snapshot', metavar='PREFIX',
                        help='save PREFIX_plot.png and PREFIX_scene.png instead of showing windows')
    args = parser.parse_args()
    if args.view and args.backend == 'vertical':
        parser.error('--view needs a 3D backend (mujoco, skydio, rotorpy, pybullet)')

    plant = make_plant(args, gui=args.view and args.backend == 'pybullet')

    history = {}
    if args.view and args.backend == 'pybullet':
        step = [0]
        def on_step():
            step[0] += 1
            plant.set_targets([reference(i, (step[0] + 1) * plant.dt) for i in range(2)])
        plant.set_targets([reference(i, plant.dt) for i in range(2)])
        errors, peak = run(plant, on_step=on_step, history=history)
        input('Run finished; press Enter to close the PyBullet window.')
    elif args.view:
        import visualize
        errors, peak = visualize.live_viewer(plant, run, reference, history)
    else:
        errors, peak = run(plant, history=history)

    print(f'[{args.backend}] Altitude RMSE (m): {errors[0]:.4f}, {errors[1]:.4f}. '
          f'Peak input: {peak:.3f} m/s².')
    if args.snapshot:
        import matplotlib
        matplotlib.use('Agg')
        import visualize
        visualize.plot(history, args.backend, save=f'{args.snapshot}_plot.png')
        print(f'Saved {args.snapshot}_plot.png')
        if args.backend != 'vertical':
            visualize.snapshot(plant, history, f'{args.snapshot}_scene.png', reference=reference)
            print(f'Saved {args.snapshot}_scene.png')
    elif args.plot:
        import visualize
        visualize.plot(history, args.backend)
    if hasattr(plant, 'close'):
        plant.close()
