"""Hold a key to accelerate, release to brake.

MuJoCo's viewer reports key presses but not releases, so on macOS the held state
of each key is read from the system. That needs Input Monitoring permission for
the application running the script (Terminal, iTerm, VS Code, ...). Keys are
read whichever window has focus.
"""
import ctypes
import sys

import numpy as np

from mpc.four_thrust import ALTITUDE_BOUNDS

MAX_SPEED = 3.0  # m/s, horizontal (|vx| + |vy|)
SPEED_CEILING = 3.25  # With the climb speed, this stays inside the MPC's 4 m/s limit.
CLIMB_SPEED = 0.75  # m/s
ACCELERATION = 3.0  # m/s^2 while a key is held
BRAKING = 5.0  # m/s^2 after release or on reversal
HOLD_SPEED = 0.3  # m/s: below this, with no key held, the current position is held

HELP = ('Hold Up/Down (or W/S) to fly forward/back, Left/Right (or A/D) to strafe, '
        'E or Right Shift to climb, Q or Right Option to descend. Release to brake; '
        'Space brakes at once. Arrows and modifiers avoid the viewer\'s letter shortcuts.')

# macOS virtual key codes.
KEY_CODES = {
    'forward': (126, 13), 'back': (125, 1), 'left': (123, 0), 'right': (124, 2),
    'up': (60, 14), 'down': (61, 12), 'stop': (49,),
}


def macos_key_reader():
    """Return a function giving the set of held actions, or None if unavailable."""
    if sys.platform != 'darwin':
        return None
    quartz = ctypes.CDLL('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices')
    quartz.CGPreflightListenEventAccess.restype = ctypes.c_bool
    quartz.CGRequestListenEventAccess.restype = ctypes.c_bool
    quartz.CGEventSourceKeyState.restype = ctypes.c_bool
    quartz.CGEventSourceKeyState.argtypes = [ctypes.c_int32, ctypes.c_uint16]
    if not (quartz.CGPreflightListenEventAccess() or quartz.CGRequestListenEventAccess()):
        return None

    def read():
        return {action for action, codes in KEY_CODES.items()
                if any(quartz.CGEventSourceKeyState(0, code) for code in codes)}

    return read


def _approach(value, target, dt):
    """Move one velocity component toward its target, braking faster than accelerating."""
    slowing = abs(target) < abs(value) or target * value < 0
    step = (BRAKING if slowing else ACCELERATION) * dt
    return value + np.clip(target - value, -step, step)


class HeldKeyboardLead:
    """Turn held keys into a moving setpoint for the lead's MPC."""

    camera_azimuth = 0.  # Look along +x, so "forward" is away from the viewer.

    def __init__(self, read_keys, max_speed=MAX_SPEED):
        if not 0 < max_speed <= SPEED_CEILING:
            raise ValueError(f'Teleop speed must be in (0, {SPEED_CEILING}] m/s')
        self._read = read_keys
        self.max_speed = max_speed
        self.velocity = np.zeros(3)
        self._setpoint = None

    def reference(self, lead_state, dt, horizon):
        held = self._read()
        if self._setpoint is None:
            self._setpoint = lead_state[:3].copy()
        wanted = np.array([('forward' in held) - ('back' in held),
                           ('left' in held) - ('right' in held),
                           ('up' in held) - ('down' in held)], dtype=float)
        wanted[:2] *= self.max_speed / max(1., np.abs(wanted[:2]).sum())
        wanted[2] *= CLIMB_SPEED
        if 'stop' in held:
            wanted[:] = 0.
            self.velocity[:] = 0.
        else:
            self.velocity = np.array([_approach(v, w, dt) for v, w in zip(self.velocity, wanted)])
            self.velocity[:2] /= max(1., np.abs(self.velocity[:2]).sum() / self.max_speed)
        # While moving, steer by velocity alone. A setpoint that ran ahead of the
        # drone would make it overshoot the speed cap and swing back on release.
        if wanted.any() or self.velocity.any() or np.linalg.norm(lead_state[3:6]) > HOLD_SPEED:
            self._setpoint = lead_state[:3].copy()
        self._setpoint[2] = np.clip(self._setpoint[2], *ALTITUDE_BOUNDS)

        reference = np.zeros((12, horizon + 1))
        reference[:3] = self._setpoint[:, None] + self.velocity[:, None] * (dt * np.arange(horizon + 1))
        reference[2] = np.clip(reference[2], *ALTITUDE_BOUNDS)
        reference[3:6] = self.velocity[:, None]
        return reference
