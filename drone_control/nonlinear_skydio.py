"""Fly both Skydio X2s with the nonlinear rigid-body MPC.

The vehicles and teleop references are the same as the linear scripts. The
planner integrates the notebook's 6-DOF model, so rotor thrust accelerates
along the current body axis instead of through the hover linearization.
"""
import argparse
from math import isfinite

from mpc.four_thrust_nonlinear import NonlinearFourThrustMPC
from .keyboard_skydio import KEY_HELP, KeyboardLead
from .mpc_skydio import add_lidar_option, add_plot_option, run_formation
from .ps5_skydio import HELP as PS5_HELP, GamepadLead, PygameDualSense

# Shorter than the notebook's 30-step, 10-substep plant so two solves fit in a
# teleop tick. Costs, limits, and the rigid-body derivative are unchanged.
FLIGHT_HORIZON = 12
FLIGHT_SUBSTEPS = 2


def nonlinear_controller(**parameters):
    parameters.setdefault('horizon', FLIGHT_HORIZON)
    parameters.setdefault('substeps', FLIGHT_SUBSTEPS)
    return NonlinearFourThrustMPC(**parameters)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Keyboard: ' + KEY_HELP + ' PS5: ' + PS5_HELP,
    )
    parser.add_argument('--teleop', choices=('keyboard', 'ps5'),
                        help='fly the lead from the keyboard or a PS5 controller')
    parser.add_argument('--seconds', type=float,
                        help='simulated duration (scripted default 22 s; teleop runs until the viewer closes)')
    parser.add_argument('--view', action='store_true', help='show both drones and their live trails')
    add_plot_option(parser)
    add_lidar_option(parser)
    args = parser.parse_args(argv)
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive and finite')

    lead_reference = None
    key_callback = None
    gamepad = None
    view = args.view
    seconds = 22. if args.seconds is None else args.seconds
    if args.teleop == 'keyboard':
        controls = KeyboardLead()
        lead_reference = controls.reference
        key_callback = controls.on_key
        view = True
        seconds = args.seconds
        print(KEY_HELP, flush=True)
    elif args.teleop == 'ps5':
        try:
            gamepad = PygameDualSense()
        except (ModuleNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))
        lead_reference = GamepadLead(gamepad).reference
        view = True
        seconds = args.seconds
        print(f'Using controller: {gamepad.name}', flush=True)
        print(PS5_HELP, flush=True)
    print(f'Nonlinear rigid-body MPC: horizon {FLIGHT_HORIZON} steps, '
          f'{FLIGHT_SUBSTEPS} RK4 substeps per {0.1:.1f} s. MuJoCo flies the Skydio X2s.',
          flush=True)
    try:
        run_formation(seconds=seconds, view=view, plot=args.plot,
                      lead_reference=lead_reference, key_callback=key_callback,
                      controller_factory=nonlinear_controller,
                      lidar=not args.no_lidar, lidar_seed=args.lidar_seed)
    finally:
        if gamepad is not None:
            gamepad.close()


if __name__ == '__main__':
    main()
