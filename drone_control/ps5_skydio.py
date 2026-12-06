"""Fly the orange lead Skydio with a PS5 DualSense while the follower tracks it."""
import argparse
from math import isfinite

import numpy as np

from mpc.four_thrust import ALTITUDE_BOUNDS
from .keyboard_skydio import MAX_REFERENCE_CLIMB_SPEED, MAX_REFERENCE_SPEED_L1
from .mpc_skydio import add_lidar_option, add_plot_option, run_formation


HELP = ('Left stick moves in the horizontal plane: up is +x and left is +y. '
        'L2 descends and R2 climbs. Hold Cross to stay at the current position. '
        'Close the viewer to finish.')
DEADZONE = 0.15


def apply_deadzone(value, deadzone=DEADZONE):
    """Rescale a centered axis so the deadzone ends at zero and full travel stays 1."""
    magnitude = abs(float(value))
    if magnitude < deadzone:
        return 0.0
    return np.sign(value) * (magnitude - deadzone) / (1.0 - deadzone)


def stick_velocity(left_x, left_y, left_trigger, right_trigger, hold):
    """Map SDL stick and trigger values to a world velocity in m/s.

    ``left_x`` and ``left_y`` are in [-1, 1], with stick up reported as negative.
    Triggers are in [0, 1]. The horizontal command's 1-norm stays within the
    keyboard teleop speed, and vertical speed uses the keyboard climb limit.
    """
    if hold:
        return np.zeros(3)
    forward = -apply_deadzone(left_y)
    left = -apply_deadzone(left_x)
    horizontal = np.array([forward, left], dtype=float)
    peak = np.max(np.abs(horizontal))
    if peak > 1.0:
        horizontal /= peak
    total = np.sum(np.abs(horizontal))
    if total > 1.0:
        horizontal /= total
    climb = float(np.clip(right_trigger, 0.0, 1.0) - np.clip(left_trigger, 0.0, 1.0))
    return np.array([horizontal[0] * MAX_REFERENCE_SPEED_L1,
                     horizontal[1] * MAX_REFERENCE_SPEED_L1,
                     climb * MAX_REFERENCE_CLIMB_SPEED])


def moving_reference(position, velocity, dt, horizon):
    """Hold ``velocity`` over the horizon, stopping at an altitude limit."""
    elapsed = dt * np.arange(horizon + 1)
    points = np.asarray(position, dtype=float)[:, None] + np.asarray(velocity)[:, None] * elapsed
    low, high = ALTITUDE_BOUNDS
    points[2] = np.clip(points[2], low, high)
    reference = np.zeros((12, horizon + 1))
    reference[:3] = points
    reference[3:6] = np.asarray(velocity, dtype=float)[:, None]
    on_bound = (points[2] <= low + 1e-9) | (points[2] >= high - 1e-9)
    reference[5, on_bound] = 0.0
    return reference


class GamepadLead:
    """Read one controller sample each planning step and fly at that velocity."""

    def __init__(self, pad):
        self.pad = pad

    def reference(self, lead_state, dt, horizon):
        left_x, left_y, left_trigger, right_trigger, hold = self.pad.read()
        velocity = stick_velocity(left_x, left_y, left_trigger, right_trigger, hold)
        return moving_reference(lead_state[:3], velocity, dt, horizon)


class PygameDualSense:
    """Read a connected SDL game controller. Cross is the hold button."""

    def __init__(self):
        try:
            import pygame
            from pygame._sdl2 import controller as sdl_controller
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                'PS5 control requires pygame. Run: python -m pip install pygame'
            ) from exc
        self._pygame = pygame
        self._sdl = sdl_controller
        pygame.init()
        sdl_controller.init()
        if sdl_controller.get_count() < 1:
            pygame.joystick.init()
            names = [pygame.joystick.Joystick(i).get_name()
                     for i in range(pygame.joystick.get_count())]
            pygame.quit()
            detected = f' Detected joysticks: {", ".join(names)}.' if names else ''
            raise RuntimeError(
                'No game controller with an SDL mapping is connected. '
                'Connect the DualSense by USB or Bluetooth and close Steam if it has captured it.'
                + detected
            )
        self._pad = sdl_controller.Controller(0)
        label = self._pad.name
        self.name = label() if callable(label) else label

    def read(self):
        """Return left stick, both triggers, and whether Cross is held."""
        self._pygame.event.pump()
        pad, pygame = self._pad, self._pygame

        def axis(code):
            return pad.get_axis(code) / 32767.0

        def trigger(code):
            raw = pad.get_axis(code)
            if raw < 0:
                raw += 32768
            return float(np.clip(raw / 32767.0, 0.0, 1.0))

        return (axis(pygame.CONTROLLER_AXIS_LEFTX), axis(pygame.CONTROLLER_AXIS_LEFTY),
                trigger(pygame.CONTROLLER_AXIS_TRIGGERLEFT),
                trigger(pygame.CONTROLLER_AXIS_TRIGGERRIGHT),
                bool(pad.get_button(pygame.CONTROLLER_BUTTON_A)))

    def close(self):
        self._pygame.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=HELP)
    parser.add_argument('--seconds', type=float, help='simulation duration (default: until viewer closes)')
    add_plot_option(parser)
    add_lidar_option(parser)
    args = parser.parse_args(argv)
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive and finite')
    try:
        pad = PygameDualSense()
    except (ModuleNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    controls = GamepadLead(pad)
    print(f'Using controller: {pad.name}', flush=True)
    print(HELP, flush=True)
    try:
        run_formation(seconds=args.seconds, view=True, plot=args.plot,
                      lead_reference=controls.reference,
                      lidar=not args.no_lidar, lidar_seed=args.lidar_seed)
    finally:
        pad.close()


if __name__ == '__main__':
    main()
