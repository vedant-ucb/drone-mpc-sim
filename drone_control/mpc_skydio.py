"""Fly two Skydio X2s in formation with four-thrust MPC in MuJoCo."""
import argparse
from contextlib import contextmanager, nullcontext
from itertools import count
from math import ceil, isclose, isfinite
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from .depth_track import AXIAL_C0, AXIAL_C1, AXIAL_C2, LeadDepthTracker
from .skydio import SkydioPair
from mpc.four_thrust import (
    ALTITUDE_BOUNDS, ATTITUDE_RATE_LIMITS, MAX_SPEED_L1,
    FourThrustMPC, MPCSolveError, reference_for_horizon, target_trajectory,
)
from visualize import draw_formation_trails, draw_goal, save_formation_paths

FOLLOW_OFFSET = np.zeros(3)
FOLLOWER_START = np.array([0., -2., 1.])
MAX_REFERENCE_SPEED_L1 = 1.5  # Horizontal teleop reference, in m/s.
MAX_REFERENCE_CLIMB_SPEED = 0.75  # Teleop reference in either vertical direction, in m/s.


def teleop_speed(reference):
    """Horizontal speed cap of a teleop source, shared with the follower's forecast."""
    return getattr(getattr(reference, '__self__', None), 'max_speed', MAX_REFERENCE_SPEED_L1)


def follower_reference(lead_position, lead_velocity, dt, horizon, *, teleop=False,
                       max_speed=MAX_REFERENCE_SPEED_L1):
    """Extrapolate from one current lead observation, assuming constant velocity."""
    if teleop:
        lead_velocity = np.array(lead_velocity, dtype=float, copy=True)
        horizontal_speed = np.linalg.norm(lead_velocity[:2], ord=1)
        lead_velocity[:2] /= max(1., horizontal_speed / max_speed)
        lead_velocity[2] = np.clip(lead_velocity[2], -MAX_REFERENCE_CLIMB_SPEED,
                                   MAX_REFERENCE_CLIMB_SPEED)
    elapsed = dt * np.arange(horizon + 1)
    reference = np.zeros((12, horizon + 1))
    reference[:3] = (lead_position - FOLLOW_OFFSET)[:, None] + lead_velocity[:, None] * elapsed
    reference[3:6] = lead_velocity[:, None]
    return reference


def mpc_state(observation, com_offset):
    """Map the MuJoCo body-origin pose to the MPC's center-of-mass state."""
    position, quaternion_wxyz, velocity, body_rate = observation
    rotation = Rotation.from_quat(quaternion_wxyz[[1, 2, 3, 0]])
    com_position = position + rotation.apply(com_offset)
    com_velocity = velocity + rotation.apply(np.cross(body_rate, com_offset))
    roll_pitch_yaw = rotation.as_euler('xyz')
    return np.concatenate((com_position, com_velocity, roll_pitch_yaw, body_rate))


class SkydioMPCSimulation:
    def __init__(self, plant, controller):
        self.plant, self.controller = plant, controller
        self.substeps = physics_substeps(controller.dt, plant.dt)
        self.com_offset = plant.com_offset
        self.plant.reset(com_position=FOLLOWER_START)
        self.last_thrust = plant.hover_thrusts
        self.tick = 0

    @property
    def time(self):
        return self.tick * self.controller.dt

    def observe(self):
        return mpc_state(self.plant.observe(), self.com_offset)

    def step(self):
        controller = self.controller
        reference = reference_for_horizon(self.time, controller.dt, controller.horizon)
        try:
            thrust = controller.command(self.observe(), reference, self.last_thrust)
        except RuntimeError as exc:
            raise RuntimeError(f'MPC solve failed at tick {self.tick} (t={self.time:.2f} s): {exc}') from exc
        self.plant.step(thrust, substeps=self.substeps)
        self.last_thrust = thrust
        self.tick += 1
        return self.observe()


def physics_substeps(control_dt, physics_dt):
    substeps = round(control_dt / physics_dt)
    if substeps < 1 or not isclose(control_dt, substeps * physics_dt):
        raise ValueError('MPC period must be an integer multiple of the MuJoCo timestep')
    return substeps


class SkydioFormationSimulation:
    """Two independent four-thrust controllers, stepped together in one world."""

    def __init__(self, controller_factory=None, *, depth=True, depth_seed=None):
        lead_start, _ = target_trajectory(0.)
        self.plant = SkydioPair(lead_position=lead_start[:, 0], follower_position=FOLLOWER_START)
        self.vehicles = self.plant.lead, self.plant.follower
        self._controller_factory = FourThrustMPC if controller_factory is None else controller_factory
        self.controllers = tuple(self._controller_factory(**vehicle.hover_model_parameters())
                                 for vehicle in self.vehicles)
        self.dt = self.controllers[0].dt
        self.substeps = physics_substeps(self.dt, self.plant.dt)
        self.com_offsets = tuple(vehicle.com_offset for vehicle in self.vehicles)
        self.last_thrusts = tuple(vehicle.hover_thrusts for vehicle in self.vehicles)
        self._recovery = {}
        self._recovering = set()
        self.tracker = LeadDepthTracker(self.dt, depth_seed) if depth else None
        self.leader_estimate = None
        self.track_errors = []
        self.tick = 0

    @property
    def time(self):
        return self.tick * self.dt

    def observe(self):
        return tuple(mpc_state(vehicle.observe(), offset)
                     for vehicle, offset in zip(self.vehicles, self.com_offsets))

    def _command(self, index, state, reference, *, allow_recovery):
        mpc = self.controllers[index]
        previous = self.last_thrusts[index]
        label = ('Lead', 'Follower')[index]
        try:
            thrust = mpc.command(state, reference, previous)
        except MPCSolveError as exc:
            if not allow_recovery:
                raise RuntimeError(f'{label} MPC solve failed at t={self.time:.2f} s: {exc}') from exc
            if index not in self._recovery:
                self._recovery[index] = self._controller_factory(
                    **self.vehicles[index].hover_model_parameters(),
                    dt=mpc.dt, horizon=mpc.horizon, soft_state_limits=True)
            try:
                thrust = self._recovery[index].command(state, reference, previous)
            except MPCSolveError as recovery_error:
                raise RuntimeError(f'{label} MPC recovery failed at t={self.time:.2f} s: '
                                   f'{exc}; recovery {recovery_error}') from recovery_error
            if index not in self._recovering:
                print(f'{label} MPC at t={self.time:.2f} s: {exc}. '
                      'Recovering with penalized state limits; thrust limits are unchanged.', flush=True)
                self._recovering.add(index)
        else:
            self._recovering.discard(index)
        return thrust

    def _leader_observation(self, lead_state, follower_state):
        """Position and velocity of the lead used to build the follower reference."""
        if self.tracker is None:
            self.leader_estimate = lead_state[:3], lead_state[3:6]
            return self.leader_estimate
        rotation = Rotation.from_euler('xyz', follower_state[6:9])
        position, velocity = self.tracker.update(
            follower_state[:3], rotation, lead_state[:3], lead_state[3:6])
        self.leader_estimate = position, velocity
        self.track_errors.append(np.concatenate((position - lead_state[:3],
                                                 velocity - lead_state[3:6])))
        return position, velocity

    def step(self, *, lead_reference=None):
        lead_mpc, follower_mpc = self.controllers
        lead_state, follower_state = self.observe()
        lead_position, lead_velocity = self._leader_observation(lead_state, follower_state)
        interactive = lead_reference is not None
        follower_ref = follower_reference(lead_position, lead_velocity,
                                          follower_mpc.dt, follower_mpc.horizon,
                                          teleop=interactive,
                                          max_speed=teleop_speed(lead_reference))
        if lead_reference is None:
            lead_ref = reference_for_horizon(self.time, self.dt, lead_mpc.horizon)
        else:
            lead_ref = lead_reference(lead_state, lead_mpc.dt, lead_mpc.horizon)
        lead_thrust = self._command(0, lead_state, lead_ref, allow_recovery=interactive)
        follower_thrust = self._command(1, follower_state, follower_ref, allow_recovery=interactive)

        self.plant.step(lead_thrust, follower_thrust, substeps=self.substeps)
        self.last_thrusts = lead_thrust, follower_thrust
        self.tick += 1
        return self.observe()


@contextmanager
def _viewer(plant, key_callback=None, lead_azimuth=None):
    """Track the follower from the side, or the lead from ``lead_azimuth``."""
    from mujoco import mjtCamera, viewer

    with viewer.launch_passive(plant.model, plant.data, key_callback=key_callback) as window:
        with window.lock():
            window.cam.type = mjtCamera.mjCAMERA_TRACKING
            window.cam.trackbodyid = (plant.follower if lead_azimuth is None else plant.lead).body_id
            window.cam.azimuth = 90. if lead_azimuth is None else lead_azimuth
            window.cam.elevation = -25.
            window.cam.distance = 14.
        window.sync()
        yield window


def _summarize(times, states, thrusts, *, scripted, track_errors=None):
    lead, follower = states[:, 0], states[:, 1]
    spacing = lead[:, :3] - follower[:, :3]
    separation = np.linalg.norm(spacing, axis=1)
    formation_error = np.linalg.norm(spacing - FOLLOW_OFFSET, axis=1)
    relative_speed = np.linalg.norm(lead[:, 3:6] - follower[:, 3:6], axis=1)
    speed = np.linalg.norm(states[:, :, 3:6], axis=2)
    close_since = None
    rendezvous = None
    for t, distance, relative in zip(times, formation_error, relative_speed):
        if distance > 0.4 or relative > 0.5:
            close_since = None
        elif close_since is None:
            close_since = t
        elif t - close_since >= 0.4 - 1e-9:
            rendezvous = t
            break
    if scripted:
        target_p, _ = target_trajectory(times[-1])
        print(f'Lead final path error: {np.linalg.norm(lead[-1, :3] - target_p[:, 0]):.3f} m')
    print(f'Final formation error: {formation_error[-1]:.3f} m; '
          f'minimum / final spacing: {min(separation):.3f} / {separation[-1]:.3f} m')
    print(f'Final relative speed: {relative_speed[-1]:.3f} m/s; peak speed: {np.max(speed):.3f} m/s')
    if track_errors is not None and len(track_errors):
        position_error = np.linalg.norm(track_errors[:, :3], axis=1)
        velocity_error = np.linalg.norm(track_errors[:, 3:], axis=1)
        print(f'Depth-camera lead estimate RMS error: {np.sqrt(np.mean(position_error**2)):.3f} m, '
              f'{np.sqrt(np.mean(velocity_error**2)):.3f} m/s')
    print(f'Formation reached: {"no" if rendezvous is None else f"{rendezvous:.2f} s"}')
    if len(thrusts):
        for i, label in enumerate(('Lead', 'Follower')):
            commands = thrusts[:, i]
            print(f'{label} motor thrust range: {np.min(commands):.3f} to {np.max(commands):.3f} N')
    states = states.reshape(-1, 12)
    z = states[:, 2]
    altitude_excess = max(0., ALTITUDE_BOUNDS[0] - min(z), max(z) - ALTITUDE_BOUNDS[1])
    speed_excess = max(0., np.max(np.sum(np.abs(states[:, 3:6]), axis=1)) - MAX_SPEED_L1)
    angular_excess = np.maximum(0., np.max(np.abs(states[:, 6:12]), axis=0) - ATTITUDE_RATE_LIMITS)
    print(f'Maximum measured constraint excess at control ticks: {altitude_excess:.3f} m altitude, '
          f'{speed_excess:.3f} m/s L1 speed, {np.rad2deg(max(angular_excess[:3])):.3f} deg attitude, '
          f'{np.rad2deg(max(angular_excess[3:])):.3f} deg/s body rate')


def add_plot_option(parser):
    parser.add_argument('--plot', nargs='?', const=Path('skydio_trajectories.png'), type=Path,
                        metavar='FILE', help='save a 3D trajectory plot (default skydio_trajectories.png)')


def add_depth_option(parser):
    parser.add_argument('--no-depth', '--no-lidar', action='store_true', dest='no_depth',
                        help="give the follower the lead's true position and velocity")
    parser.add_argument('--depth-seed', '--lidar-seed', type=int, default=None, dest='depth_seed',
                        help='seed the depth-camera noise (default: nondeterministic)')


def run_formation(*, seconds, view, plot, lead_reference=None, key_callback=None,
                  controller_factory=None, depth=True, depth_seed=None, simulation=None):
    """Run the same plant and follower with either a scripted or supplied lead reference.

    A supplied ``simulation`` brings its own controllers and sensor settings, and
    ends the run early by setting ``done``.
    """
    if seconds is None and not view:
        raise ValueError('A headless run requires a finite duration')
    scripted = lead_reference is None and simulation is None
    if simulation is None:
        simulation = SkydioFormationSimulation(controller_factory, depth=depth, depth_seed=depth_seed)
    if simulation.tracker is not None:
        print('Follower depth camera: RealSense D435, axial sigma '
              f'{AXIAL_C0:g} + {AXIAL_C1:g} z + {AXIAL_C2:g} z^2 m. '
              'Constant-velocity Kalman filter.',
              flush=True)
    states, thrusts = [np.asarray(simulation.observe())], []
    ticks = count() if seconds is None else range(ceil(seconds / simulation.dt))
    teleop = lead_reference or getattr(simulation, 'teleop_reference', None)
    azimuth = getattr(getattr(teleop, '__self__', None), 'camera_azimuth', None)
    with _viewer(simulation.plant, key_callback, azimuth) if view else nullcontext() as window:
        positions = [states[0][:, :3]] if window is not None else None
        for _ in ticks:
            started = monotonic()
            if window is not None and not window.is_running():
                break
            states.append(np.asarray(simulation.step(lead_reference=lead_reference)))
            thrusts.append(simulation.last_thrusts)
            if window is not None:
                positions.append(states[-1][:, :3])
                with window.lock():
                    draw_formation_trails(window.user_scn, positions)
                    if getattr(simulation, 'goal', None) is not None:
                        draw_goal(window.user_scn, simulation.goal)
                window.sync()
                delay = simulation.dt - (monotonic() - started)
                if delay > 0:
                    sleep(delay)
            if getattr(simulation, 'done', False):
                break
    states = np.array(states)
    _summarize(simulation.dt * np.arange(len(states)), states, np.array(thrusts),
               scripted=scripted,
               track_errors=np.array(simulation.track_errors) if simulation.track_errors else None)
    if plot is not None:
        save_formation_paths(states[:, :, :3], plot)
        print(f'Saved flight paths to {plot}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=22., help='simulated duration (default 22 s)')
    parser.add_argument('--view', action='store_true', help='show both drones and their live trails')
    add_plot_option(parser)
    add_depth_option(parser)
    args = parser.parse_args(argv)
    if not isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be positive and finite')
    run_formation(seconds=args.seconds, view=args.view, plot=args.plot,
                  depth=not args.no_depth, depth_seed=args.depth_seed)


if __name__ == '__main__':
    main()
