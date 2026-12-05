"""Run the Skydio X2 simulator with fixed thrusts or interactive motor inputs."""
import argparse
from math import ceil, isfinite
from queue import Empty, SimpleQueue
from time import monotonic, sleep


KEY_HELP = ('1-4 select a motor; = / - adjust by 0.25 N; H restores hover thrust; '
            'X cuts thrust; R resets pose and commands.')


class ManualThrust:
    def __init__(self, plant, commands):
        self.plant = plant
        self.commands = plant.validate_thrusts(commands).copy()
        self.bounds = plant.thrust_bounds
        self.motor = 0

    def handle_key(self, key):
        """Apply a viewer key code; return whether to print the new settings."""
        if ord('1') <= key <= ord('4'):
            self.motor = key - ord('1')
        elif key in (ord('='), ord('-')):
            delta = 0.25 if key == ord('=') else -0.25
            low, high = self.bounds[self.motor]
            self.commands[self.motor] = min(high, max(low, self.commands[self.motor] + delta))
        elif key == ord('X'):
            self.commands[:] = 0
        elif key in (ord('H'), ord('R')):
            if key == ord('R'):
                self.plant.reset()
            self.commands[:] = self.plant.hover_thrusts
        else:
            return False
        return True


def _vector(values):
    return '[' + ', '.join(f'{value:+.3f}' for value in values) + ']'


def _report(plant, commands):
    pos, quat, vel, omega = plant.observe()
    print(f't={plant.data.time:.2f} s | thrust={_vector(commands)} N | '
          f'position={_vector(pos)} m | velocity={_vector(vel)} m/s | '
          f'attitude(wxyz)={_vector(quat)} | angular velocity={_vector(omega)} rad/s',
          flush=True)


def _view(plant, controls, steps):
    from mujoco import mjtCamera, viewer

    keys = SimpleQueue()
    print(KEY_HELP, flush=True)
    with viewer.launch_passive(plant.model, plant.data, key_callback=keys.put) as window:
        with window.lock():
            window.cam.type = mjtCamera.mjCAMERA_TRACKING
            window.cam.trackbodyid = plant.model.body('x2').id
        ticks = 0
        next_report = monotonic()
        while window.is_running() and (steps is None or ticks < steps):
            started = monotonic()
            changed = False
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                changed |= controls.handle_key(key)
            if changed:
                print(f'Selected motor {controls.motor + 1}; '
                      f'thrust1 through thrust4 = {_vector(controls.commands)} N', flush=True)
            plant.step(controls.commands)
            ticks += 1
            window.sync()
            if started >= next_report:
                _report(plant, controls.commands)
                next_report = started + 1.0
            delay = plant.dt - (monotonic() - started)
            if delay > 0:
                sleep(delay)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=KEY_HELP)
    parser.add_argument('--thrust', nargs=4, type=float, metavar='N',
                        help='initial thrust1 through thrust4 in newtons (default: hover)')
    parser.add_argument('--seconds', type=float,
                        help='simulation duration (default: 2 headless; unlimited with --view)')
    parser.add_argument('--view', action='store_true', help='open the interactive MuJoCo viewer')
    args = parser.parse_args(argv)
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive and finite')
    try:
        from .skydio import SkydioThrustPlant
        plant = SkydioThrustPlant()
        controls = ManualThrust(plant, args.thrust if args.thrust is not None else plant.hover_thrusts)
    except ModuleNotFoundError as exc:
        if exc.name != 'mujoco':
            raise
        parser.error('MuJoCo is required. Run: python -m pip install mujoco')
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    print('Thrust actuator order: thrust1, thrust2, thrust3, thrust4.', flush=True)
    if args.view:
        steps = None if args.seconds is None else ceil(args.seconds / plant.dt)
        _view(plant, controls, steps)
    else:
        plant.step(controls.commands, substeps=ceil((args.seconds or 2.0) / plant.dt))
    _report(plant, controls.commands)


if __name__ == '__main__':
    main()
