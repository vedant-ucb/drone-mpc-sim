"""Fly the orange lead Skydio with the keyboard while the follower tracks it."""
import argparse
from math import isfinite
from queue import Empty, SimpleQueue

import numpy as np

from mpc.four_thrust import ALTITUDE_BOUNDS
from .held_keys import HELP as HELD_HELP, MAX_SPEED, HeldKeyboardLead, macos_key_reader
from .mpc_skydio import (
    MAX_REFERENCE_CLIMB_SPEED, MAX_REFERENCE_SPEED_L1,
    add_depth_option, add_plot_option, run_formation,
)


KEY_HELP = ('Tap W/S to move along +/-x, A/D along +/-y, Q/E to descend/climb, '
            'or H to hold the current position. Close the viewer to finish.')
NUDGES = {
    ord('W'): (0.5, 0., 0.),
    ord('S'): (-0.5, 0., 0.),
    ord('A'): (0., 0.5, 0.),
    ord('D'): (0., -0.5, 0.),
    ord('Q'): (0., 0., -0.25),
    ord('E'): (0., 0., 0.25),
}


class KeyboardLead:
    """Turn key presses into position setpoints for the lead's existing MPC."""

    def __init__(self):
        self._keys = SimpleQueue()
        self._waypoint = None

    def on_key(self, key):
        # The viewer calls this from a different thread than the simulation.
        self._keys.put(key)

    def reference(self, lead_state, dt, horizon):
        if self._waypoint is None:
            self._waypoint = lead_state[:3].copy()
        changed = False
        while True:
            try:
                key = self._keys.get_nowait()
            except Empty:
                break
            if key == ord('H'):
                self._waypoint[:] = lead_state[:3]
            elif key in NUDGES:
                self._waypoint += NUDGES[key]
            else:
                continue
            self._waypoint[2] = np.clip(self._waypoint[2], *ALTITUDE_BOUNDS)
            changed = True
        if changed:
            x, y, z = self._waypoint
            print(f'Lead waypoint: x={x:.2f}, y={y:.2f}, z={z:.2f} m', flush=True)

        position = lead_state[:3]
        delta = self._waypoint - position
        travel_time = max(np.linalg.norm(delta[:2], ord=1) / MAX_REFERENCE_SPEED_L1,
                          abs(delta[2]) / MAX_REFERENCE_CLIMB_SPEED)
        reference = np.zeros((12, horizon + 1))
        reference[:3] = self._waypoint[:, None]
        if travel_time > 0.:
            elapsed = dt * np.arange(horizon + 1)
            fraction = np.minimum(elapsed / travel_time, 1.)
            reference[:3] = position[:, None] + delta[:, None] * fraction
            reference[3:6, elapsed < travel_time] = (delta / travel_time)[:, None]
        return reference


def keyboard_controls(max_speed=MAX_SPEED):
    """Return (reference, key_callback): hold-to-accelerate, or taps without permission."""
    read_keys = macos_key_reader()
    if read_keys is not None:
        print(HELD_HELP, flush=True)
        return HeldKeyboardLead(read_keys, max_speed).reference, None
    print('Hold-to-accelerate is off: held keys cannot be read. On macOS, allow this terminal app '
          'under System Settings > Privacy & Security > Input Monitoring, then quit and reopen it.\n'
          'Using tap controls. ' + KEY_HELP, flush=True)
    controls = KeyboardLead()
    return controls.reference, controls.on_key


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=KEY_HELP)
    parser.add_argument('--seconds', type=float, help='simulation duration (default: until viewer closes)')
    add_plot_option(parser)
    add_depth_option(parser)
    args = parser.parse_args(argv)
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive and finite')
    reference, key_callback = keyboard_controls()
    run_formation(seconds=args.seconds, view=True, plot=args.plot,
                  lead_reference=reference, key_callback=key_callback,
                  depth=not args.no_depth, depth_seed=args.depth_seed)


if __name__ == '__main__':
    main()
