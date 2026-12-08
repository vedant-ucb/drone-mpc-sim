"""Pick a controller for each drone and fly pursuit-evasion in MuJoCo.

The orange lead is the evader and the blue follower is the pursuer. At every step
each controller receives its own state and the other drone's present state;
nothing about the other drone's plan or future reaches it.
"""
import argparse
from math import isfinite

import numpy as np

from mpc.beliefs import BELIEFS, make_game_player
from mpc.evader import DIRECT_WEIGHTS, REACTIVE_WEIGHTS, DirectEvader, ReactiveEvader
from mpc.four_thrust import MPCSolveError, reference_for_horizon
from mpc.game_theoretic import EVADER_WEIGHTS, PURSUER_WEIGHTS
from .held_keys import MAX_SPEED, SPEED_CEILING
from .keyboard_skydio import KEY_HELP, keyboard_controls
from .mpc_skydio import (
    FOLLOWER_START, SkydioFormationSimulation, add_depth_option, add_plot_option,
    follower_reference, run_formation, teleop_speed,
)
from .position_control import PositionController
from .ps5_skydio import HELP as PS5_HELP, GamepadLead, PygameDualSense

EVADER_MODES = ('fixed', 'keyboard', 'ps5', 'mpc', 'mpc-reactive', 'game')
PURSUER_MODES = ('position', 'mpc', 'game')
GOAL_MODES = ('mpc', 'mpc-reactive', 'game')  # Evaders that fly to a goal.
DEFAULT_GOAL = (-6., -5., 2.)
CAPTURE_RADIUS = 0.4  # m
GOAL_RADIUS = 0.4  # m


def closest_approach(before, after):
    """Smallest length of a vector moving in a straight line between two samples."""
    step = after - before
    fraction = np.clip(-before @ step / max(step @ step, 1e-12), 0., 1.)
    return float(np.linalg.norm(before + fraction * step))


class PursuitSimulation(SkydioFormationSimulation):
    """The formation world with a selectable controller on each drone."""

    def __init__(self, evader='fixed', pursuer='mpc', *, goal=DEFAULT_GOAL, evader_speed=2.0,
                 pursuer_speed=3.0, teleop_reference=None, depth=True, depth_seed=None,
                 evader_belief='matched', pursuer_belief='matched'):
        if evader not in EVADER_MODES or pursuer not in PURSUER_MODES:
            raise ValueError(f'evader is one of {EVADER_MODES}, pursuer one of {PURSUER_MODES}')
        teleop = evader in ('keyboard', 'ps5')
        if teleop != (teleop_reference is not None):
            raise ValueError('Supply a teleop reference for the keyboard and ps5 evaders only')
        super().__init__(depth=depth, depth_seed=depth_seed)
        self.evader_mode, self.pursuer_mode = evader, pursuer
        self.teleop_reference = teleop_reference
        self.goal = np.array(goal, dtype=float) if evader in GOAL_MODES else None
        lead, follower = (vehicle.hover_model_parameters() for vehicle in self.vehicles)

        self.evader = self.chaser = None
        if evader in ('mpc', 'mpc-reactive'):
            kind = DirectEvader if evader == 'mpc' else ReactiveEvader
            self.evader = kind(lead, goal, v_max=evader_speed, dt=self.dt)
        elif evader == 'game':
            self.evader = make_game_player(
                evader_belief, 'evader', lead, follower, v_max=evader_speed, goal=goal,
                dt=self.dt, true_weights=PURSUER_WEIGHTS, true_v_max=pursuer_speed)
        if pursuer == 'position':
            self.chaser = PositionController(**follower, dt=self.dt)
        elif pursuer == 'game':
            # What "matched" means: the cost and speed limit the evader really flies with.
            weights = {'mpc': DIRECT_WEIGHTS, 'mpc-reactive': REACTIVE_WEIGHTS}.get(evader, EVADER_WEIGHTS)
            speed = teleop_speed(teleop_reference) if teleop else evader_speed
            self.chaser = make_game_player(
                pursuer_belief, 'pursuer', follower, lead, v_max=pursuer_speed,
                dt=self.dt, true_weights=weights, true_v_max=speed)

        self.capture_time = self.goal_time = None
        self.solve_failures = [0, 0]
        first, second = self.observe()
        self.min_separation = float(np.linalg.norm(first[:3] - second[:3]))

    @property
    def done(self):
        """Autonomous games end at capture or goal; other flights keep going."""
        return self.goal is not None and (self.capture_time is not None or self.goal_time is not None)

    def _planned(self, index, controller, own, other):
        try:
            return controller.command(own, other, self.last_thrusts[index])
        except MPCSolveError as exc:
            # Hover for one step; thrust stays within bounds and the next step replans.
            self.solve_failures[index] += 1
            print(f'{("Evader", "Pursuer")[index]} solve failed at t={self.time:.2f} s: {exc}. '
                  'Applying hover thrust.', flush=True)
            return self.vehicles[index].hover_thrusts

    def _evader_thrust(self, own, pursuer_state):
        if self.evader is not None:
            return self._planned(0, self.evader, own, pursuer_state)
        mpc = self.controllers[0]
        if self.teleop_reference is None:
            reference = reference_for_horizon(self.time, self.dt, mpc.horizon)  # Its own path.
        else:
            reference = self.teleop_reference(own, mpc.dt, mpc.horizon)
        return self._command(0, own, reference, allow_recovery=True)

    def _pursuer_thrust(self, own, evader_state):
        if self.pursuer_mode == 'position':
            return self.chaser.command(own, evader_state[:3])
        if self.pursuer_mode == 'game':
            return self._planned(1, self.chaser, own, evader_state)
        mpc = self.controllers[1]
        reference = follower_reference(evader_state[:3], evader_state[3:6], mpc.dt, mpc.horizon,
                                       teleop=self.teleop_reference is not None,
                                       max_speed=teleop_speed(self.teleop_reference))
        return self._command(1, own, reference, allow_recovery=True)

    def step(self, *, lead_reference=None):
        lead_state, follower_state = self.observe()
        seen_evader = lead_state.copy()
        seen_evader[:3], seen_evader[3:6] = self._leader_observation(lead_state, follower_state)
        # Both commands are computed from this instant before either is applied.
        lead_thrust = self._evader_thrust(lead_state, follower_state.copy())
        follower_thrust = self._pursuer_thrust(follower_state, seen_evader)
        self.plant.step(lead_thrust, follower_thrust, substeps=self.substeps)
        self.last_thrusts = lead_thrust, follower_thrust
        self.tick += 1
        after = self.observe()
        self._score(lead_state[:3] - follower_state[:3], after[0], after[1])
        return after

    def _score(self, gap_before, lead, follower):
        gap = closest_approach(gap_before, lead[:3] - follower[:3])
        self.min_separation = min(self.min_separation, gap)
        if self.capture_time is None and gap <= CAPTURE_RADIUS:
            self.capture_time = self.time
        if (self.goal is not None and self.goal_time is None and self.capture_time is None
                and np.linalg.norm(lead[:3] - self.goal) <= GOAL_RADIUS):
            self.goal_time = self.time

    def report(self):
        def when(t):
            return 'no' if t is None else f'yes, at t={t:.2f} s'

        print(f'Evader: {self.evader_mode}; pursuer: {self.pursuer_mode}')
        print(f'Captured (within {CAPTURE_RADIUS} m): {when(self.capture_time)}; '
              f'closest approach {self.min_separation:.2f} m')
        if self.goal is not None:
            distance = np.linalg.norm(self.observe()[0][:3] - self.goal)
            print(f'Evader reached goal: {when(self.goal_time)}; final distance {distance:.2f} m')
        if any(self.solve_failures):
            print(f'Failed solves (evader, pursuer): {tuple(self.solve_failures)}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog=f'Keyboard: {KEY_HELP} PS5: {PS5_HELP}')
    parser.add_argument('--evader', choices=EVADER_MODES, default='fixed')
    parser.add_argument('--pursuer', choices=PURSUER_MODES, default='mpc')
    for side in ('evader', 'pursuer'):
        parser.add_argument(f'--{side}-belief', choices=BELIEFS, default='matched',
                            help=f'what a game {side} knows about the other drone (default %(default)s)')
    parser.add_argument('--goal', nargs=3, type=float, default=DEFAULT_GOAL, metavar=('X', 'Y', 'Z'),
                        help='evader goal for mpc, mpc-reactive and game (default %(default)s)')
    parser.add_argument('--evader-speed', type=float, default=2.0,
                        help='speed limit of an mpc or game evader, m/s (default %(default)s)')
    parser.add_argument('--pursuer-speed', type=float, default=3.0,
                        help='speed limit of a game pursuer, m/s (default %(default)s)')
    parser.add_argument('--teleop-speed', type=float, default=MAX_SPEED,
                        help=f'top speed of a held keyboard key, up to {SPEED_CEILING} m/s '
                             '(default %(default)s)')
    parser.add_argument('--seconds', type=float,
                        help='simulated duration (default 22 s; teleop runs until the viewer closes)')
    parser.add_argument('--view', action='store_true', help='show both drones and their live trails')
    add_plot_option(parser)
    add_depth_option(parser)
    args = parser.parse_args(argv)
    for name in ('seconds', 'evader_speed', 'pursuer_speed'):
        value = getattr(args, name)
        if value is not None and (not isfinite(value) or value <= 0):
            parser.error(f'--{name.replace("_", "-")} must be positive and finite')
    if not 0 < args.teleop_speed <= SPEED_CEILING:
        parser.error(f'--teleop-speed must be in (0, {SPEED_CEILING}]')

    teleop_reference = key_callback = gamepad = None
    view, seconds = args.view, args.seconds
    if args.evader == 'keyboard':
        teleop_reference, key_callback = keyboard_controls(args.teleop_speed)
        view = True
    elif args.evader == 'ps5':
        try:
            gamepad = PygameDualSense()
        except (ModuleNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))
        teleop_reference, view = GamepadLead(gamepad).reference, True
        print(f'Using controller: {gamepad.name}\n{PS5_HELP}', flush=True)
    elif seconds is None:
        seconds = 22.

    try:
        simulation = PursuitSimulation(
            args.evader, args.pursuer, goal=args.goal, evader_speed=args.evader_speed,
            pursuer_speed=args.pursuer_speed, teleop_reference=teleop_reference,
            depth=not args.no_depth, depth_seed=args.depth_seed,
            evader_belief=args.evader_belief, pursuer_belief=args.pursuer_belief)
        print(f'Evader starts where the scripted path does; pursuer at {FOLLOWER_START.tolist()}.',
              flush=True)
        run_formation(seconds=seconds, view=view, plot=args.plot, key_callback=key_callback,
                      simulation=simulation)
        simulation.report()
    finally:
        if gamepad is not None:
            gamepad.close()


if __name__ == '__main__':
    main()
